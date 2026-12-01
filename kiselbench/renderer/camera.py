"""Камера и режиссура: одинаковые планы для всех моделей.

Планы: облёт на высоте (вступление) -> сопровождение в падении -> наземная камера у площадки на
посадке -> медленный облёт после касания. Переходы — плавное смешивание положения и цели.
"""
from __future__ import annotations

import numpy as np

from .replay import Frame, State, Track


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


# наземная камера: где стоит относительно площадки
GROUND_EYE = np.array([15.0, -19.0, 1.8])
PAD_CENTER = np.array([0.0, 0.0, 1.2])


class Director:
    def __init__(self, track: Track, frames: list[Frame]):
        self.track = track
        self.frames = frames
        self.flight_start = next((f.video_t for f in frames if f.phase == "flight"), 0.0)
        self.outro_start = next((f.video_t for f in frames if f.phase == "outro"), frames[-1].video_t)

    def _intro(self, f: Frame, st: State):
        a = np.radians(-30.0 + 55.0 * f.video_t / max(self.flight_start, 1e-3))
        target = st.pos + np.array([0.0, 0.0, -0.3])
        eye = target + np.array([np.cos(a) * 10.0, np.sin(a) * 10.0, -2.5])
        return eye, target, 42.0

    def _chase(self, f: Frame, st: State):
        # сбоку и чуть выше: видно и ракету, и землю с площадкой далеко внизу
        sway = 0.4 * np.sin(f.video_t * 0.7)
        eye = st.pos + np.array([7.5 + sway, -9.5, 5.5])
        target = st.pos + np.array([0.0, 0.0, -2.0])
        return eye, target, 46.0

    def _ground(self, f: Frame, st: State):
        # камера у площадки следит за ракетой и плавно приближает её к касанию
        target = 0.75 * st.pos + 0.25 * PAD_CENTER
        dist = np.linalg.norm(st.pos - GROUND_EYE)
        fov = float(np.clip(np.degrees(2 * np.arctan(6.0 / dist)), 16.0, 50.0))
        return GROUND_EYE.copy(), target, fov

    def _outro(self, f: Frame, st: State):
        k = f.video_t - self.outro_start
        a = np.radians(-50.0 + 12.0 * k)
        center = st.pos + np.array([0.0, 0.0, -0.8])
        eye = center + np.array([np.cos(a) * 13.0, np.sin(a) * 13.0, 1.6])
        # цель смещена вправо: ракета в левой трети, справа место для карточки результата
        fwd = center - eye
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        return eye, center + right * 3.2, 38.0

    def camera(self, f: Frame, st: State) -> tuple[np.ndarray, np.ndarray, float]:
        if f.phase == "intro":
            shots = [(1.0, self._intro(f, st))]
            w = smooth((f.video_t - (self.flight_start - 0.8)) / 0.8)
            shots = [(1 - w, self._intro(f, st)), (w, self._chase(f, st))]
        elif f.phase == "flight":
            w_ground = smooth((70.0 - st.height) / 45.0)
            shots = [(1 - w_ground, self._chase(f, st)), (w_ground, self._ground(f, st))]
        else:
            w = smooth((f.video_t - self.outro_start) / 1.2)
            shots = [(1 - w, self._ground(f, st)), (w, self._outro(f, st))]
        eye = sum(w * s[0] for w, s in shots)
        target = sum(w * s[1] for w, s in shots)
        fov = sum(w * s[2] for w, s in shots)
        return eye, target, fov
