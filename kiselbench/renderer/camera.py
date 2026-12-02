"""Камера и режиссура: одинаковые планы для всех моделей.

Монтаж привязан к событиям полёта из телеметрии, а не ко времени ролика:

1. Вступление (стоп-кадр): камера проходит снизу из-под ракеты к крупному плану надписи на борту.
2. Падение: облёт ракеты, затем «вертиго» — взгляд сверху вдоль корпуса на площадку далеко внизу.
3. Включение двигателя: ракурс снизу-сбоку на факел, тряска от тяги.
4. Посадка: камера у площадки, длинный фокус, наезд в замедлении.
5. Финал: кран с облётом и карточка результата; при крушении — отъезд, чтобы были видны ударная
   волна и столб дыма.

Переходы — плавное смешивание положения, цели и угла зрения: склеек нет, GIF читается как один пролёт.
"""
from __future__ import annotations

import numpy as np

from .replay import Frame, State, Track

TEXT_SIDE = -0.9          # азимут надписи в осях ракеты, рад (как в шейдере корпуса)
PAD = np.array([0.0, 0.0, 1.0])


def look_at(eye: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-6:
        s = np.cross(f, (0.0, 1.0, 0.0))
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / np.tan(np.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def ortho(half: float, near: float, far: float) -> np.ndarray:
    m = np.eye(4)
    m[0, 0] = m[1, 1] = 1.0 / half
    m[2, 2] = -2.0 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


def smooth(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def ease_out(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return 1.0 - (1.0 - x) ** 3


def bump(t: float, t0: float, t1: float, ramp: float) -> float:
    """1 внутри [t0, t1], плавные края шириной ramp."""
    return smooth((t - t0) / ramp) * smooth((t1 - t) / ramp)


def heading(st: State) -> float:
    """Азимут оси X ракеты в мире: чтобы камера находила надпись, даже если ракету развернуло."""
    return float(np.arctan2(st.rot[1, 0], st.rot[0, 0]))


def polar(a: float, r: float, z: float) -> np.ndarray:
    return np.array([np.cos(a) * r, np.sin(a) * r, z])


def _noise(t: float, seed: float) -> float:
    return (np.sin(t * 1.7 + seed) * 0.5 + np.sin(t * 3.1 + seed * 2.3) * 0.3
            + np.sin(t * 7.3 + seed * 4.1) * 0.2)


class Shot:
    def __init__(self, eye, target, fov):
        self.eye, self.target, self.fov = np.asarray(eye, float), np.asarray(target, float), float(fov)

    def mix(self, other: "Shot", w: float) -> "Shot":
        if w <= 0:
            return self
        if w >= 1:
            return other
        return Shot(self.eye + (other.eye - self.eye) * w, self.target + (other.target - self.target) * w,
                    self.fov + (other.fov - self.fov) * w)


class Director:
    INTRO_APPROACH = 2.6     # с, подлёт к надписи
    INTRO_HOLD = 0.8         # с, надпись в кадре

    def __init__(self, track: Track, frames: list[Frame]):
        self.track = track
        self.frames = frames
        self.flight_start = next((f.video_t for f in frames if f.phase == "flight"), 0.0)
        self.outro_start = next((f.video_t for f in frames if f.phase == "outro"), frames[-1].video_t)
        self.t_burn = track.burn_time
        self.t_touch = track.touch_time
        # наземная камера — со стороны надписи, как ракета развернётся к касанию
        a = heading(track.state(self.t_touch)) + TEXT_SIDE + 0.35
        self.ground_eye = polar(a, 23.0, 1.6)
        self.ground_angle = a
        # сглаживание во времени ролика: курс ракеты и веса планов (две ступени — без рывков)
        self._last_vt = None
        self._hd = None
        self._filt: dict[str, list[float]] = {}
        self.hd = 0.0

    def _smooth(self, key: str, value: float, dt: float, tau: float) -> float:
        s = self._filt.setdefault(key, [value, value])
        if dt <= 0:
            return s[1]
        a = 1.0 - np.exp(-dt / tau)
        s[0] += (value - s[0]) * a
        s[1] += (s[0] - s[1]) * a
        return s[1]

    # --- планы -----------------------------------------------------------------------------------
    def _intro(self, f: Frame, st: State) -> Shot:
        a_text = self.hd + TEXT_SIDE
        u = ease_out(f.video_t / self.INTRO_APPROACH)
        drift = max(0.0, f.video_t - self.INTRO_APPROACH)
        a = a_text - np.radians(150.0) * (1.0 - u) + 0.06 * drift
        r = 46.0 + (5.2 - 46.0) * u
        z = -20.0 + (0.9 + 20.0) * u
        eye = st.pos + polar(a, r, z)
        target = st.pos + np.array([0.0, 0.0, -1.2 + 2.1 * u])
        return Shot(eye, target, 30.0 + 8.0 * u)

    def _chase(self, f: Frame, st: State) -> Shot:
        a = self.hd + TEXT_SIDE + 0.3 + 0.16 * (f.video_t - self.flight_start)
        eye = st.pos + polar(a, 9.0, 4.0)
        # чем быстрее падение, тем шире угол: пространство «растягивается», скорость читается
        speed = float(np.linalg.norm(st.vel))
        return Shot(eye, st.pos + np.array([0.0, 0.0, -1.6]), 44.0 + 16.0 * min(speed / 90.0, 1.0))

    def _vertigo(self, f: Frame, st: State) -> Shot:
        # сверху вдоль корпуса: ракета на переднем плане, площадка растёт внизу
        a = self.hd + TEXT_SIDE + 0.6
        eye = st.pos + polar(a, 2.6, 9.5)
        target = st.pos + np.array([0.0, 0.0, -40.0]) + (PAD - st.pos) * np.array([0.08, 0.08, 0.0])
        return Shot(eye, target, 62.0)

    def _burn(self, f: Frame, st: State) -> Shot:
        # снизу-сбоку: факел бьёт мимо камеры, корпус над ним
        a = self.hd + TEXT_SIDE - 0.25
        eye = st.pos + polar(a, 8.5, -6.5)
        return Shot(eye, st.pos + np.array([0.0, 0.0, -2.8]), 52.0)

    def _ground(self, f: Frame, st: State) -> Shot:
        # длинный фокус с площадки; в замедлении у касания — наезд
        slow = smooth((1.0 - f.speed) / 0.6) if f.phase == "flight" else 1.0
        eye = self.ground_eye * (1.0 - 0.28 * slow) + np.array([0.0, 0.0, 0.4 * slow])
        target = 0.8 * st.pos + 0.2 * PAD
        dist = np.linalg.norm(st.pos - eye)
        fov = float(np.clip(np.degrees(2 * np.arctan(6.5 / dist)), 14.0, 50.0))
        return Shot(eye, target, fov)

    def _outro_landed(self, f: Frame, st: State) -> Shot:
        k = f.video_t - self.outro_start
        a = self.ground_angle + 0.18 * k
        center = st.pos + np.array([0.0, 0.0, -0.6])
        eye = center + polar(a, 13.0 - 0.6 * k, 0.8 + 1.3 * k)
        fwd = center - eye
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        # ракета в левой трети кадра, справа — карточка результата
        return Shot(eye, center + right * 3.2 + np.array([0, 0, 0.3 * k]), 38.0)

    def _outro_crash(self, f: Frame, st: State) -> Shot:
        k = f.video_t - self.outro_start
        u = ease_out(k / 4.5)
        a = self.ground_angle + 0.10 * k
        boom = np.array([st.pos[0], st.pos[1], 0.0])
        eye = boom + polar(a, 15.0 + 30.0 * u, 1.6 + 9.0 * u)
        fwd = boom - eye
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        return Shot(eye, boom + np.array([0, 0, 3.0 + 5.0 * u]) + right * 6.0 * u, 42.0 + 8.0 * u)

    # --- монтаж ----------------------------------------------------------------------------------
    def camera(self, f: Frame, st: State) -> tuple[np.ndarray, np.ndarray, float]:
        """Вызывать для каждого кадра по порядку: внутри — сглаживание во времени ролика."""
        dt = 0.0 if self._last_vt is None else f.video_t - self._last_vt
        self._last_vt = f.video_t
        raw = heading(st)
        if self._hd is None:
            self._hd = raw
        self._hd += (raw - self._hd + np.pi) % (2 * np.pi) - np.pi     # без скачка через ±π
        self.hd = self._smooth("hd", self._hd, dt, 0.5)

        t, h = f.sim_t, st.height
        flight = f.phase == "flight"
        w_leave = smooth((f.video_t - (self.flight_start - 1.0)) / 1.0) if f.phase == "intro" else 1.0
        w_vert = bump(t, self.t_burn * 0.35, self.t_burn - 2.2, 1.4) if flight and self.t_burn - 3.0 > 2.5 else 0.0
        w_burn = smooth((t - (self.t_burn - 0.8)) / 0.8) * smooth((h - 45.0) / 25.0) if flight else 0.0
        w_ground = smooth((65.0 - h) / 35.0) if flight else (1.0 if f.phase == "outro" else 0.0)
        w_end = smooth((f.video_t - self.outro_start) / 1.6) if f.phase == "outro" else 0.0
        # веса — через тот же фильтр: смена плана занимает около секунды ролика при любом темпе
        w_vert = self._smooth("vert", w_vert, dt, 0.35)
        w_burn = self._smooth("burn", w_burn, dt, 0.35)
        w_ground = self._smooth("ground", w_ground, dt, 0.35)

        if f.phase == "intro":
            shot = self._intro(f, st).mix(self._chase(f, st), w_leave)
        else:
            shot = self._chase(f, st)
            shot = shot.mix(self._vertigo(f, st), w_vert)
            shot = shot.mix(self._burn(f, st), w_burn)
            shot = shot.mix(self._ground(f, st), w_ground)
            if f.phase == "outro":
                end = self._outro_crash(f, st) if self.track.crashed else self._outro_landed(f, st)
                shot = shot.mix(end, w_end)
        eye = shot.eye.copy()
        eye[2] = max(eye[2], 0.8)                                       # не под землю
        return eye, shot.target, shot.fov

    def shake(self, f: Frame, st: State, boom: float) -> tuple[np.ndarray, np.ndarray]:
        """Смещение камеры и цели: тряска от тяги у земли и от взрыва."""
        engine = st.power * (0.25 + 0.75 * smooth((40.0 - st.height) / 35.0)) * 0.05
        amp = engine + boom * 1.2
        if amp < 1e-4:
            return np.zeros(3), np.zeros(3)
        t = f.video_t * 6.0
        d = np.array([_noise(t, 1.0), _noise(t, 2.7), _noise(t, 4.4)]) * amp
        return d, d * 0.5
