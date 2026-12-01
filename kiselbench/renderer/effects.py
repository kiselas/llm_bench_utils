"""Частицы: дым факела, пыль от струи у земли, взрыв при крушении.

Это украшение, а не физика: частицы рождаются из записанного состояния (тяга, сопло, высота) и
живут своей жизнью с фиксированным зерном, поэтому ролик воспроизводим кадр в кадр.
"""
from __future__ import annotations

import numpy as np

from .meshes import GIMBAL_PIVOT, NOZZLE_EXIT
from .replay import State

GIMBAL_RANGE = np.radians(5.0)
FIN_RANGE = np.radians(45.0)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def gimbal_matrix(st: State) -> np.ndarray:
    # оси подвеса — X и Y ракеты (rocket.py: gimbal_unit_1 = X, gimbal_unit_2 = Y)
    return rot_x(st.gimbal[0] * GIMBAL_RANGE) @ rot_y(st.gimbal[1] * GIMBAL_RANGE)


def nozzle_world(st: State) -> tuple[np.ndarray, np.ndarray]:
    """Мировые координаты среза сопла и направление струи (единичный вектор)."""
    g = gimbal_matrix(st)
    exit_local = GIMBAL_PIVOT + g @ np.array([0.0, 0.0, NOZZLE_EXIT])
    jet_local = g @ np.array([0.0, 0.0, -1.0])
    return st.pos + st.rot @ exit_local, st.rot @ jet_local


def plume_length(st: State) -> float:
    return 0.0 if st.power <= 0 else 2.2 + 5.5 * st.power


class Particles:
    def __init__(self, cap: int, seed: int):
        self.cap = cap
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros((0, 3))
        self.vel = np.zeros((0, 3))
        self.age = np.zeros(0)
        self.life = np.zeros(0)
        self.size0 = np.zeros(0)
        self.size1 = np.zeros(0)
        self.color = np.zeros((0, 4))     # rgb + альфа (0 — светящаяся, складывается)
        self.drag = np.zeros(0)
        self.lift = np.zeros(0)
        self.seed = np.zeros(0)
        self._carry = 0.0

    def emit(self, n: int, pos, vel, life, size0, size1, color, drag, lift):
        if n <= 0:
            return
        bc = lambda x, shape: np.broadcast_to(np.asarray(x, float), shape).copy()  # noqa: E731
        self.pos = np.vstack([self.pos, bc(pos, (n, 3))])
        self.vel = np.vstack([self.vel, bc(vel, (n, 3))])
        self.age = np.concatenate([self.age, np.zeros(n)])
        self.life = np.concatenate([self.life, bc(life, (n,))])
        self.size0 = np.concatenate([self.size0, bc(size0, (n,))])
        self.size1 = np.concatenate([self.size1, bc(size1, (n,))])
        self.color = np.vstack([self.color, bc(color, (n, 4))])
        self.drag = np.concatenate([self.drag, bc(drag, (n,))])
        self.lift = np.concatenate([self.lift, bc(lift, (n,))])
        self.seed = np.concatenate([self.seed, self.rng.random(n)])
        if len(self.age) > self.cap:
            k = len(self.age) - self.cap
            for name in ("pos", "vel", "age", "life", "size0", "size1", "color", "drag", "lift", "seed"):
                setattr(self, name, getattr(self, name)[k:])

    def count(self, rate: float, dt: float) -> int:
        """Сколько родить за dt при темпе rate в секунду (дробная часть копится)."""
        self._carry += rate * dt
        n = int(self._carry)
        self._carry -= n
        return n

    def step(self, dt: float):
        if dt <= 0 or len(self.age) == 0:
            return
        self.vel *= np.exp(-self.drag * dt)[:, None]
        self.vel[:, 2] += self.lift * dt
        self.pos += self.vel * dt
        # не проваливаться под землю
        below = self.pos[:, 2] < 0.05
        self.pos[below, 2] = 0.05
        self.vel[below, 2] = np.abs(self.vel[below, 2]) * 0.2
        self.age += dt
        alive = self.age < self.life
        for name in ("pos", "vel", "age", "life", "size0", "size1", "color", "drag", "lift", "seed"):
            setattr(self, name, getattr(self, name)[alive])

    def sprites(self) -> np.ndarray:
        """Массив для инстансинга: pos(3) size(1) color(4) seed(1)."""
        k = np.clip(self.age / self.life, 0, 1)
        size = self.size0 + (self.size1 - self.size0) * np.sqrt(k)
        fade = np.clip(np.minimum(k * 8.0, 1.0) * (1.0 - k) ** 1.5, 0, 1)
        col = self.color.copy()
        glow = col[:, 3] == 0
        col[glow, :3] *= fade[glow, None]
        col[~glow, 3] *= fade[~glow]
        return np.hstack([self.pos, size[:, None], col, self.seed[:, None]]).astype("f4")


class Effects:
    """Все эмиттеры одного полёта."""

    def __init__(self, seed: int = 7):
        self.smoke = Particles(2600, seed)
        self.glow = Particles(1600, seed + 1)
        self.exploded = False
        self.flash = 0.0
        self.flash_pos = np.zeros(3)

    def update(self, st: State, dt: float, crashed_now: bool):
        rng = self.smoke.rng
        if dt > 0 and st.power > 0:
            exit_w, jet = nozzle_world(st)
            L = plume_length(st)
            # дым на хвосте факела: остаётся в воздухе, ракета проходит сквозь него
            n = self.smoke.count(14.0 * st.power, dt)
            tail = exit_w + jet * L * rng.uniform(0.7, 1.1, (n, 1))
            self.smoke.emit(n, tail + rng.normal(0, 0.3, (n, 3)),
                            st.vel * 0.3 + jet * 8.0 + rng.normal(0, 2.0, (n, 3)),
                            rng.uniform(1.5, 2.8, n), rng.uniform(0.6, 1.0, n), rng.uniform(2.5, 4.5, n),
                            [0.20, 0.18, 0.17, 0.16], 2.0, 0.6)
            # искры и языки пламени у среза
            n = self.glow.count(70.0 * st.power, dt)
            self.glow.emit(n, exit_w + jet * rng.uniform(0.2, 1.5, (n, 1)),
                           st.vel + jet * rng.uniform(15, 40, (n, 1)) + rng.normal(0, 2.5, (n, 3)),
                           rng.uniform(0.12, 0.3, n), 0.25, rng.uniform(0.5, 1.0, n),
                           [2.4, 1.0, 0.3, 0.0], 3.0, 0.0)
            # струя у земли: пыль и раскалённое пятно
            if jet[2] < -0.3:
                t_hit = -exit_w[2] / jet[2]
                if 0 < t_hit < L + 14.0:
                    hit = exit_w + jet * t_hit
                    k = float(np.clip(1.0 - t_hit / (L + 14.0), 0, 1)) * st.power
                    n = self.smoke.count(220.0 * k, dt)
                    ang = rng.uniform(0, 2 * np.pi, n)
                    spd = rng.uniform(6.0, 18.0, n) * (0.4 + k)
                    dirs = np.stack([np.cos(ang), np.sin(ang), np.zeros(n)], 1)
                    self.smoke.emit(n, hit + dirs * rng.uniform(0.3, 1.5, (n, 1)) + [0, 0, 0.3],
                                    dirs * spd[:, None] + np.stack([np.zeros(n), np.zeros(n), rng.uniform(0.5, 3.0, n)], 1),
                                    rng.uniform(2.0, 4.0, n), rng.uniform(0.6, 1.2, n), rng.uniform(3.0, 6.0, n),
                                    [0.30, 0.25, 0.20, 0.45], 1.1, 0.5)
                    n = self.glow.count(90.0 * k, dt)
                    ang = rng.uniform(0, 2 * np.pi, n)
                    dirs = np.stack([np.cos(ang), np.sin(ang), rng.uniform(0.05, 0.4, n)], 1)
                    self.glow.emit(n, hit + [0, 0, 0.2], dirs * rng.uniform(8, 22, (n, 1)),
                                   rng.uniform(0.15, 0.35, n), 0.35, rng.uniform(0.8, 1.6, n),
                                   [2.0, 0.75, 0.2, 0.0], 2.5, 0.0)
        if crashed_now and not self.exploded:
            self._explode(st)
        self.flash *= np.exp(-dt * 3.5) if dt > 0 else 1.0
        self.smoke.step(dt)
        self.glow.step(dt)

    def _explode(self, st: State):
        rng = self.glow.rng
        self.exploded = True
        self.flash = 1.0
        self.flash_pos = st.pos.copy()
        p = st.pos + [0, 0, -0.8]
        # огненный шар: немного крупных языков и много искр
        n = 260
        d = rng.normal(0, 1, (n, 3))
        d[:, 2] = np.abs(d[:, 2]) * 0.8 + 0.2
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.glow.emit(n, p + d * rng.uniform(0, 1.5, (n, 1)), d * rng.uniform(3, 14, (n, 1)),
                       rng.uniform(0.5, 1.3, n), rng.uniform(0.5, 1.0, n), rng.uniform(1.2, 2.8, n),
                       [1.6, 0.55, 0.12, 0.0], 2.2, 2.5)
        n = 220
        d = rng.normal(0, 1, (n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.glow.emit(n, p, d * rng.uniform(15, 40, (n, 1)), rng.uniform(0.4, 1.2, n), 0.12, 0.08,
                       [3.0, 1.6, 0.5, 0.0], 0.6, -9.0)
        # чёрный дым поднимается столбом
        n = 320
        d = rng.normal(0, 1, (n, 3))
        d[:, 2] = np.abs(d[:, 2]) + 0.3
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.smoke.emit(n, p + d * rng.uniform(0, 2.0, (n, 1)), d * rng.uniform(2, 9, (n, 1)),
                        rng.uniform(5.0, 9.0, n), rng.uniform(1.5, 2.5, n), rng.uniform(5.0, 10.0, n),
                        [0.07, 0.06, 0.055, 0.8], 1.0, 1.6)
