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

from kiselbench.arenas.rocket_landing.telemetry import Telemetry

from .camera import Director, smooth
from .effects import Effects
from .hud import Hud
from .replay import Track, timeline
from .scene import Renderer


def render(track: Track, out: Path, width: int, height: int, fps: int, title: str,
           gif_width: int, preview: int | None = None, gif_fps: int = 15) -> None:
    frames = timeline(track, fps=fps)
    director = Director(track, frames)
    renderer = Renderer(width, height)
    hud = Hud(width, height, title, track.label)
    fx = Effects(seed=int(track.tel.meta.get("seed", 0)) + 11)
    print(f"GL: {renderer.info}; кадров {len(frames)} ({len(frames) / fps:.1f} с)")

    out.parent.mkdir(parents=True, exist_ok=True)
    proc = None
    if preview is None:
        if not shutil.which("ffmpeg"):
            raise SystemExit("нужен ffmpeg")
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
             "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(out.with_suffix(".mp4"))],
            stdin=subprocess.PIPE)

    crash_at = track.touch_time if track.crashed else None
    started = time.perf_counter()
    for f in frames:
        st = track.state(f.sim_t)
        crashed_now = crash_at is not None and f.sim_t >= crash_at - 1e-6
        fx.update(st, f.dt_fx if f.phase != "intro" else 0.0, crashed_now)
        if preview is not None and f.index < preview:
            continue
        eye, target, fov = director.camera(f, st)
        total = frames[-1].video_t
        fade = smooth(f.video_t / 0.6) * smooth((total - f.video_t) / 0.5)
        img = renderer.render(st, fx, track.trail(f.sim_t), eye, target, fov, f.video_t,
                              trail_color=track.color, fade=fade,
                              draw_rocket=not fx.exploded)
        intro_k = f.video_t / max(director.flight_start, 1e-3) if f.phase == "intro" else 1.0
        card_k = smooth((f.video_t - director.outro_start - 0.6) / 0.6) if f.phase == "outro" else 0.0
        img = hud.draw(img, f, st, track, intro_k, card_k)
        if preview is not None:
            from PIL import Image
            Image.fromarray(img).save(out.with_suffix(".png"))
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
    args = ap.parse_args()
    tel = Telemetry.load(args.telemetry)
    track = Track(tel, label=args.label or tel.meta.get("label") or "")
    render(track, Path(args.out), args.width, args.height, args.fps, args.title, args.gif_width,
           preview=args.preview)


if __name__ == "__main__":
    main()
