"""Ролик по записанной телеметрии: MP4 и GIF через ffmpeg.

    python -m kiselbench.renderer.video TELEMETRY.json --out kiselbench/results/demo/easy \
        --title "KiselBench #001 · Rocket Landing" --label "baseline"

Пишет <out>.mp4 (1280x720 по умолчанию) и <out>.gif (уменьшенный, с общей палитрой).
`--preview N` — отрисовать только кадр N в <out>.png для быстрой проверки вида.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from kiselbench.arenas.rocket_landing.telemetry import Telemetry

from .camera import Director, smooth
from .effects import Effects
from .hud import Hud
from .meshes import FIN_MOUNTS
from .replay import Track, timeline
from .scene import Renderer


def fin_vortices(track: Track, t: float, speed_k: float):
    """Срывные следы с кончиков решётчатых рулей: история поз ракеты за последние 0,8 с."""
    if speed_k <= 0.01:
        return []
    ts = np.linspace(max(t - 0.8, 0.0), t, 18)
    states = [track.state(x) for x in ts]
    age = np.linspace(0.0, 1.0, len(ts))
    alpha = 0.32 * speed_k * age ** 1.5
    out = []
    for offset, angle in FIN_MOUNTS:
        radial = np.array([np.cos(angle), np.sin(angle), 0.0])
        tip = offset + radial * 0.16 + np.array([0.0, 0.0, 0.15])
        pts = np.array([s.pos + s.rot @ tip for s in states])
        out.append((pts, (0.95, 0.97, 1.0), alpha, 0.012))
    return out


def render(track: Track, out: Path, width: int, height: int, fps: int, title: str,
           gif_width: int, preview: int | None = None, gif_fps: int = 15, ssaa: float = 1.5) -> None:
    frames = timeline(track, fps=fps)
    director = Director(track, frames)
    rw, rh = int(width * ssaa) // 2 * 2, int(height * ssaa) // 2 * 2   # суперсэмплинг
    renderer = Renderer(rw, rh)
    hud = Hud(rw, rh, title, track.label)
    fx = Effects(seed=int(track.tel.meta.get("seed", 0)) + 11)
    fx.setup_track(track)
    print(f"GL: {renderer.info}; кадров {len(frames)} ({len(frames) / fps:.1f} с), рендер {rw}x{rh}")

    out.parent.mkdir(parents=True, exist_ok=True)
    proc = None
    if preview is None:
        if not shutil.which("ffmpeg"):
            raise SystemExit("нужен ffmpeg")
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{rw}x{rh}", "-r", str(fps), "-i", "-",
             "-vf", f"scale={width}:{height}:flags=lanczos",
             "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(out.with_suffix(".mp4"))],
            stdin=subprocess.PIPE)

    crash_at = track.touch_time if track.crashed else None
    started = time.perf_counter()
    for f in frames:
        st = track.state(f.sim_t)
        crashed_now = crash_at is not None and f.sim_t >= crash_at - 1e-6
        fx.update(st, f.dt_fx if f.phase != "intro" else 0.0, crashed_now)
        speed = float(np.linalg.norm(st.vel))
        fast = f.phase == "flight" and st.height > 25.0
        fx.update_air(st, fast and speed > 12.0 and st.power == 0)   # при работе двигателя — без штрихов
        # камера считается на каждом кадре: внутри сглаживание во времени
        eye, target, fov = director.camera(f, st)
        if preview is not None and f.index < preview:
            continue
        d_eye, d_target = director.shake(f, st, fx.shake)
        eye, target = eye + d_eye, target + d_target
        total = frames[-1].video_t
        fade = smooth(f.video_t / 0.6) * smooth((total - f.video_t) / 0.5)
        speed_k = float(np.clip((speed - 20.0) / 60.0, 0.0, 1.0)) if fast else 0.0
        img = renderer.render(st, fx, track.trail(f.sim_t), eye, target, fov, f.video_t,
                              trail_color=track.color, fade=fade,
                              draw_rocket=not fx.exploded,
                              ribbons=fin_vortices(track, f.sim_t, speed_k),
                              speed_blur=0.05 * speed_k)
        intro_k = f.video_t / max(director.flight_start, 1e-3) if f.phase == "intro" else 1.0
        card_delay = 2.4 if track.crashed else 0.6        # при крушении сначала даём посмотреть на взрыв
        card_k = smooth((f.video_t - director.outro_start - card_delay) / 0.6) if f.phase == "outro" else 0.0
        img = hud.draw(img, f, st, track, intro_k, card_k)
        if fade < 0.999:                      # затемнение в начале и конце — вместе с HUD
            img = (img.astype(np.float32) * fade).astype(np.uint8)
        if preview is not None:
            from PIL import Image
            Image.fromarray(img).resize((width, height), Image.LANCZOS).save(out.with_suffix(".png"))
            print(f"кадр {f.index}: t={f.sim_t:.2f} c, фаза {f.phase} -> {out.with_suffix('.png')}")
            return
        proc.stdin.write(img.tobytes())
        if f.index % 60 == 0:
            el = time.perf_counter() - started
            print(f"  кадр {f.index}/{len(frames)}  {el:.0f} с", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"MP4: {out.with_suffix('.mp4')}  ({time.perf_counter() - started:.0f} с)")
    make_gif(out.with_suffix(".mp4"), out.with_suffix(".gif"), gif_width, gif_fps)


def make_gif(mp4: Path, gif: Path, width: int, fps: int) -> None:
    vf = (f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
          f"[a]palettegen=max_colors=160:stats_mode=diff[p];"
          f"[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf", vf, str(gif)], check=True)
    print(f"GIF: {gif}  ({gif.stat().st_size / 1e6:.1f} МБ)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ролик посадки по телеметрии")
    ap.add_argument("telemetry")
    ap.add_argument("--out", required=True, help="путь без расширения")
    ap.add_argument("--label", default=None, help="подпись: модель или контроллер")
    ap.add_argument("--title", default="KiselBench #001 · Rocket Landing")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--gif-width", type=int, default=480)
    ap.add_argument("--preview", type=int, default=None, help="только кадр N в PNG")
    ap.add_argument("--ssaa", type=float, default=1.5, help="суперсэмплинг: рендер в N раз крупнее")
    args = ap.parse_args()
    tel = Telemetry.load(args.telemetry)
    track = Track(tel, label=args.label or tel.meta.get("label") or "")
    render(track, Path(args.out), args.width, args.height, args.fps, args.title, args.gif_width,
           preview=args.preview, ssaa=args.ssaa)


if __name__ == "__main__":
    main()
