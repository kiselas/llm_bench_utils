"""HUD поверх кадра: высота, скорости, топливо, тяга, наклон, темп, финальная карточка.

Рисуется Pillow поверх готового кадра. Все числа — из той же телеметрии, что и картинка.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .replay import Frame, State, Track

FONT_DIRS = ["/usr/share/fonts/truetype/ubuntu", "/usr/share/fonts/truetype/dejavu"]
FONT_FILES = {
    "regular": ["Ubuntu-R.ttf", "DejaVuSans.ttf"],
    "bold": ["Ubuntu-B.ttf", "DejaVuSans-Bold.ttf"],
    "mono": ["UbuntuMono-B.ttf", "DejaVuSansMono-Bold.ttf"],
    "light": ["Ubuntu-L.ttf", "DejaVuSans.ttf"],
}

ACCENT = (240, 196, 120)          # золото надписи на ракете
PANEL = (24, 7, 13)               # тёмно-бордовый под цвет корпуса
WHITE = (240, 244, 248)
DIM = (170, 180, 195)
OK = (120, 235, 150)
BAD = (255, 95, 80)


def font(kind: str, size: int):
    for d in FONT_DIRS:
        for name in FONT_FILES[kind]:
            p = Path(d) / name
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


class Hud:
    def __init__(self, width: int, height: int, title: str, subtitle: str):
        self.w, self.h = width, height
        s = height / 720.0
        self.s = s
        self.f_title = font("bold", int(26 * s))
        self.f_sub = font("light", int(19 * s))
        self.f_label = font("regular", int(14 * s))
        self.f_value = font("mono", int(26 * s))
        self.f_big = font("bold", int(64 * s))
        self.f_card = font("regular", int(22 * s))
        self.title, self.subtitle = title, subtitle

    def _panel(self, d: ImageDraw.ImageDraw, box, alpha=110):
        d.rounded_rectangle(box, radius=int(10 * self.s), fill=PANEL + (alpha,))

    def draw(self, img: np.ndarray, f: Frame, st: State, track: Track, intro_k: float,
             card_k: float) -> np.ndarray:
        s = self.s
        base = Image.fromarray(img).convert("RGBA")
        over = Image.new("RGBA", base.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        m = int(24 * s)

        # заголовок: в начале крупно, потом остаётся в углу
        d.text((m, m), self.title, font=self.f_title, fill=WHITE + (235,))
        d.text((m, m + int(32 * s)), self.subtitle, font=self.f_sub, fill=ACCENT + (235,))

        if f.phase != "intro" or intro_k > 0.6:
            a = 255 if f.phase != "intro" else int(255 * (intro_k - 0.6) / 0.4)
            # правый верх: время полёта и темп
            t_txt = f"T+{st.t:05.2f} s"
            tw = d.textlength(t_txt, font=self.f_value)
            d.text((self.w - m - tw, m), t_txt, font=self.f_value, fill=WHITE + (a,))
            if f.phase == "flight" and abs(f.speed - 1.0) > 0.08:
                sp = f"×{f.speed:.2f}" if f.speed < 1 else f"×{f.speed:.1f}"
                sw = d.textlength(sp, font=self.f_sub)
                col = ACCENT if f.speed < 1 else DIM
                d.text((self.w - m - sw, m + int(34 * s)), sp, font=self.f_sub, fill=col + (a,))

            # низ: приборы
            vz = st.vel[2]
            lat = float(np.linalg.norm(st.vel[:2]))
            off = float(np.linalg.norm(st.pos[:2]))
            items = [
                ("ALT", f"{max(st.height, 0):6.1f} m"),
                ("V/S", f"{vz:+6.1f} m/s"),
                ("H/S", f"{lat:5.1f} m/s"),
                ("OFFSET", f"{off:5.1f} m"),
                ("TILT", f"{st.tilt_deg:4.1f}°"),
            ]
            pw = int(150 * s)
            ph = int(66 * s)
            x0 = m
            y0 = self.h - m - ph
            for i, (lab, val) in enumerate(items):
                x = x0 + i * (pw + int(10 * s))
                self._panel(d, (x, y0, x + pw, y0 + ph), alpha=int(115 * a / 255))
                d.text((x + int(12 * s), y0 + int(8 * s)), lab, font=self.f_label, fill=DIM + (a,))
                d.text((x + int(12 * s), y0 + int(28 * s)), val, font=self.f_value, fill=WHITE + (a,))
            # топливо и тяга — полосы справа
            bx = self.w - m - int(230 * s)
            self._panel(d, (bx, y0, self.w - m, y0 + ph), alpha=int(115 * a / 255))
            for j, (lab, val, col) in enumerate((("FUEL", st.fuel / 0.05, (255, 200, 90)),
                                                  ("THRUST", st.power, (255, 140, 60)))):
                yy = y0 + int(10 * s) + j * int(28 * s)
                d.text((bx + int(12 * s), yy), lab, font=self.f_label, fill=DIM + (a,))
                lx, lw = bx + int(80 * s), int(130 * s)
                d.rounded_rectangle((lx, yy + int(3 * s), lx + lw, yy + int(15 * s)),
                                    radius=int(4 * s), fill=(255, 255, 255, int(40 * a / 255)))
                fill_w = int(lw * float(np.clip(val, 0, 1)))
                if fill_w > 0:
                    d.rounded_rectangle((lx, yy + int(3 * s), lx + fill_w, yy + int(15 * s)),
                                        radius=int(4 * s), fill=col + (a,))

        if card_k > 0:
            self._card(d, track, card_k)
        return np.asarray(Image.alpha_composite(base, over).convert("RGB"))

    def _card(self, d: ImageDraw.ImageDraw, track: Track, k: float):
        s = self.s
        a = int(255 * k)
        # справа: ракету режиссура держит в левой половине кадра
        cw, ch = int(470 * s), int(250 * s)
        x0, y0 = self.w - cw - int(60 * s), (self.h - ch) // 2 - int(40 * s)
        self._panel(d, (x0, y0, x0 + cw, y0 + ch), alpha=int(170 * k))
        if track.success:
            head, col = "LANDED", OK
        elif track.crashed:
            head, col = "CRASHED", BAD
        else:
            head, col = "NO LANDING", BAD
        hw = d.textlength(head, font=self.f_big)
        d.text((x0 + (cw - hw) / 2, y0 + int(22 * s)), head, font=self.f_big, fill=col + (a,))
        rows = [
            ("touchdown speed", f"{track.touch_speed:.2f} m/s"),
            ("offset from pad centre", f"{track.touch_offset:.2f} m"),
            ("fuel left", f"{100 * track.fuel[-1] / 0.05:.0f} %"),
            ("flight time", f"{track.duration:.1f} s"),
        ]
        for i, (lab, val) in enumerate(rows):
            y = y0 + int(110 * s) + i * int(32 * s)
            d.text((x0 + int(40 * s), y), lab, font=self.f_card, fill=DIM + (a,))
            vw = d.textlength(val, font=self.f_card)
            d.text((x0 + cw - int(40 * s) - vw, y), val, font=self.f_card, fill=WHITE + (a,))
