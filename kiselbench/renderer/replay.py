"""Проигрывание записанного полёта: интерполяция состояния и монтажный темп.

Рендер ничего не считает заново: положение, ориентация, тяга, рули и сопло берутся из телеметрии,
между шагами агента (40 Гц) — линейная интерполяция. Темп ролика меняется по фазам полёта
(ускоренное падение, замедление у касания), текущий множитель показывается в HUD.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kiselbench.arenas.rocket_landing.telemetry import Telemetry

LEG_BOTTOM = 2.425   # от центра корпуса до низа опор, м (rocket.urdf)
PAD_TOP = 0.15


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


@dataclass
class State:
    t: float
    pos: np.ndarray
    rot: np.ndarray          # 3x3, тело -> мир
    vel: np.ndarray          # мировая
    ignition: float
    throttle: float
    fuel: float
    gimbal: np.ndarray       # 2, нормированные [-1, 1]
    finlets: np.ndarray      # 4, нормированные [-1, 1]
    on_pad: bool
    legs: float = 1.0        # выпуск опор, 0..1 — только картинка, в физике опоры жёсткие

    @property
    def height(self) -> float:
        """Высота низа опор над верхом площадки."""
        return float(self.pos[2] - LEG_BOTTOM - PAD_TOP)

    @property
    def power(self) -> float:
        """Доля максимальной тяги, 0 — двигатель выключен (минимальная тяга 39 %)."""
        if self.ignition < 0.5:
            return 0.0
        return 0.39 + 0.61 * self.throttle

    @property
    def tilt_deg(self) -> float:
        return float(np.degrees(np.arccos(np.clip(self.rot[2, 2], -1.0, 1.0))))


class Track:
    """Одна записанная ракета."""

    def __init__(self, tel: Telemetry, label: str = "", color=(0.35, 0.85, 1.0)):
        self.tel = tel
        self.label = label or tel.meta.get("label", "")
        self.color = color
        self.hz = tel.meta.get("agent_hz", 40)
        self.pos = tel.array("pos")
        self.quat = tel.array("quat")
        self.vel_body = tel.array("vel_body")
        self.ignition = tel.array("ignition")[:, 0]
        self.throttle = tel.array("throttle")[:, 0]
        self.fuel = tel.array("fuel")[:, 0]
        self.gimbal = tel.array("gimbal")
        self.finlets = tel.array("finlets")
        self.pad = tel.array("pad")[:, 0]
        self.rot = np.array([quat_to_matrix(q) for q in self.quat])
        self.vel = np.einsum("nij,nj->ni", self.rot, self.vel_body)
        self.n = len(self.pos)
        self.duration = (self.n - 1) / self.hz
        self.success = bool(tel.outcome.get("success", False))
        self.crashed = bool(tel.outcome.get("flags", {}).get("fatal_collision", False))
        touch = np.nonzero(self.pad > 0.5)[0]
        self.touch_index = int(touch[0]) if len(touch) else self.n - 1
        self.touch_time = self.touch_index / self.hz
        burn = np.nonzero(self.ignition > 0.5)[0]
        self.burn_time = burn[0] / self.hz if len(burn) else self.duration
        # скорость и смещение в момент касания — для финальной карточки
        # опоры выпускаются ниже 75 м за 1 с — к касанию они всегда выпущены
        low = np.nonzero(self.pos[:, 2] - LEG_BOTTOM - PAD_TOP < 75.0)[0]
        self.legs_time = low[0] / self.hz if len(low) else self.duration
        self.legs_time = min(self.legs_time, max(self.touch_time - 1.2, 0.0))
        k = max(self.touch_index - 1, 0)
        self.touch_speed = float(np.linalg.norm(self.vel[k]))
        self.touch_offset = float(np.linalg.norm(self.pos[self.touch_index, :2]))

    def state(self, t: float) -> State:
        x = float(np.clip(t * self.hz, 0, self.n - 1))
        i = min(int(x), self.n - 2)
        a = x - i
        lerp = lambda arr: arr[i] * (1 - a) + arr[i + 1] * a  # noqa: E731
        q = lerp(self.quat)
        if np.dot(self.quat[i], self.quat[i + 1]) < 0:
            q = self.quat[i] * (1 - a) - self.quat[i + 1] * a
        nearest = i if a < 0.5 else i + 1
        return State(
            t=t, pos=lerp(self.pos), rot=quat_to_matrix(q), vel=lerp(self.vel),
            ignition=float(self.ignition[nearest]), throttle=float(self.throttle[nearest]),
            fuel=float(lerp(self.fuel)), gimbal=lerp(self.gimbal), finlets=lerp(self.finlets),
            on_pad=bool(self.pad[nearest] > 0.5),
            legs=float(np.clip((t - self.legs_time) / 1.0, 0.0, 1.0)) ** 2 * (3 - 2 * float(np.clip((t - self.legs_time) / 1.0, 0.0, 1.0))),
        )

    def trail(self, t: float) -> np.ndarray:
        """Пройденная траектория до момента t (точки телеметрии + текущая)."""
        k = int(np.clip(t * self.hz, 0, self.n - 1))
        return np.vstack([self.pos[: k + 1], self.state(t).pos[None]])


@dataclass
class Frame:
    index: int
    video_t: float
    sim_t: float
    speed: float          # множитель темпа для HUD; 0 — стоп-кадр
    phase: str            # intro | flight | outro
    dt_sim: float         # шаг симуляционного времени для частиц
    dt_fx: float          # шаг времени эффектов (в стоп-кадре частицы живут)


def timeline(track: Track, fps: int = 30, intro: float = 4.0, outro: float | None = None,
             fast: float = 2.5, slow: float = 0.35) -> list[Frame]:
    """Монтаж: вступление (облёт), полёт с переменным темпом, финал.

    Темп: свободное падение высоко над землёй — ускоренно; торможение — 1:1; последние ~1,2 с до
    касания и 0,8 с после — замедленно. При крушении финал длиннее, а первые секунды взрыва
    идут в замедлении.
    """
    if outro is None:
        outro = 5.0 if track.crashed else 3.5
    frames: list[Frame] = []
    dt = 1.0 / fps
    vt = 0.0
    for _ in range(int(intro * fps)):
        frames.append(Frame(len(frames), vt, 0.0, 0.0, "intro", 0.0, dt))
        vt += dt

    def target_speed(t: float) -> float:
        st = track.state(t)
        if track.touch_time - 1.2 <= t <= track.touch_time + 0.8:
            return slow
        if t < track.burn_time - 0.6 and st.height > 60:
            return fast
        if st.height < 12 and t < track.touch_time - 1.2:
            return 2.2           # зависание и спуск над площадкой — быстрее, это не самое зрелищное
        return 1.0

    t, speed = 0.0, fast if target_speed(0.0) == fast else 1.0
    end = min(track.duration, track.touch_time + 2.0) if track.success else track.duration
    while t < end:
        speed += (target_speed(t) - speed) * min(1.0, dt * 6.0)   # плавная смена темпа
        frames.append(Frame(len(frames), vt, t, speed, "flight", dt * speed, dt * speed))
        t += dt * speed
        vt += dt
    for i in range(int(outro * fps)):
        k = i * dt
        fx_speed = (0.25 + 0.75 * min(1.0, (k / 2.2) ** 2)) if track.crashed else 1.0
        frames.append(Frame(len(frames), vt, end, 0.0, "outro", 0.0, dt * fx_speed))
        vt += dt
    return frames
