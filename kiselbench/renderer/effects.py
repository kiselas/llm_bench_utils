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
        self.fire = np.zeros(0)           # 1 — цвет по температуре: белый -> оранжевый -> красный
        self._carry = 0.0

    FIELDS = ("pos", "vel", "age", "life", "size0", "size1", "color", "drag", "lift", "seed", "fire")

    def emit(self, n: int, pos, vel, life, size0, size1, color, drag, lift, fire=0.0, delay=0.0):
        if n <= 0:
            return
        bc = lambda x, shape: np.broadcast_to(np.asarray(x, float), shape).copy()  # noqa: E731
        self.pos = np.vstack([self.pos, bc(pos, (n, 3))])
        self.vel = np.vstack([self.vel, bc(vel, (n, 3))])
        self.age = np.concatenate([self.age, -bc(delay, (n,))])   # отрицательный возраст — ещё не видна
        self.life = np.concatenate([self.life, bc(life, (n,))])
        self.size0 = np.concatenate([self.size0, bc(size0, (n,))])
        self.size1 = np.concatenate([self.size1, bc(size1, (n,))])
        self.color = np.vstack([self.color, bc(color, (n, 4))])
        self.drag = np.concatenate([self.drag, bc(drag, (n,))])
        self.lift = np.concatenate([self.lift, bc(lift, (n,))])
        self.seed = np.concatenate([self.seed, self.rng.random(n)])
        self.fire = np.concatenate([self.fire, bc(fire, (n,))])
        if len(self.age) > self.cap:
            k = len(self.age) - self.cap
            for name in self.FIELDS:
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
        live = self.age >= 0
        self.vel[live] *= np.exp(-self.drag[live] * dt)[:, None]
        self.vel[live, 2] += self.lift[live] * dt
        self.pos[live] += self.vel[live] * dt
        # не проваливаться под землю
        below = self.pos[:, 2] < 0.05
        self.pos[below, 2] = 0.05
        self.vel[below, 2] = np.abs(self.vel[below, 2]) * 0.2
        self.vel[below, :2] *= 0.85
        self.age += dt
        alive = self.age < self.life
        for name in self.FIELDS:
            setattr(self, name, getattr(self, name)[alive])

    def sprites(self) -> np.ndarray:
        """Массив для инстансинга: pos(3) size(1) color(4) seed(1)."""
        visible = self.age >= 0
        k = np.clip(self.age / self.life, 0, 1)
        size = self.size0 + (self.size1 - self.size0) * np.sqrt(k)
        fade = np.clip(np.minimum(k * 8.0, 1.0) * (1.0 - k) ** 1.5, 0, 1)
        col = self.color.copy()
        # огонь остывает: белый -> жёлтый -> оранжевый -> тёмно-красный
        hot = self.fire > 0
        if hot.any():
            kk = k[hot][:, None]
            ramp = np.where(kk < 0.10, np.array([3.2, 1.8, 0.65]) * (1 - kk / 0.10) + np.array([2.4, 0.95, 0.20]) * (kk / 0.10),
                   np.where(kk < 0.45, np.array([2.4, 0.95, 0.20]) * (1 - (kk - 0.10) / 0.35) + np.array([1.1, 0.26, 0.05]) * ((kk - 0.10) / 0.35),
                            np.array([1.1, 0.26, 0.05]) * np.clip(1 - (kk - 0.45) / 0.55, 0, 1)))
            col[hot, :3] = ramp * col[hot, :3]
            fade[hot] = np.clip(np.minimum(k[hot] * 20.0, 1.0), 0, 1)
        glow = col[:, 3] == 0
        col[glow, :3] *= fade[glow, None]
        col[~glow, 3] *= fade[~glow]
        # огонь частично перекрывает то, что за ним (альфа < 0 — метка для шейдера):
        # сотни клубов не складываются в белый купол, шар остаётся плотным и цветным
        if hot.any():
            col[hot, 3] = -0.55 * fade[hot] * (1.0 - k[hot])
        out = np.hstack([self.pos, size[:, None], col, self.seed[:, None]]).astype("f4")
        return out[visible]


class Effects:
    """Все эмиттеры одного полёта."""

    def __init__(self, seed: int = 7):
        self.smoke = Particles(4000, seed)
        self.glow = Particles(3000, seed + 1)
        self.exploded = False
        self.flash = 0.0
        self.flash_pos = np.zeros(3)
        self.shake = 0.0                     # тряска камеры, 0..1
        self.shock = np.zeros(4)             # для шейдера земли
        self.scorch = np.zeros(3)
        self.t_boom = 0.0
        self.boom_at = np.zeros(3)
        self.chunks: list[dict] = []         # обломки ракеты (3D)
        self.pending: list = []              # отложенные вторичные взрывы
        self.puffs = np.zeros((0, 9), dtype="f4")
        self.air = np.zeros((0, 3))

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
                    # пыль стелется кольцом и быстро оседает: посадку не должно затягивать туманом
                    n = self.smoke.count(110.0 * k, dt)
                    ang = rng.uniform(0, 2 * np.pi, n)
                    spd = rng.uniform(8.0, 20.0, n) * (0.4 + k)
                    dirs = np.stack([np.cos(ang), np.sin(ang), np.zeros(n)], 1)
                    self.smoke.emit(n, hit + dirs * rng.uniform(0.3, 1.5, (n, 1)) + [0, 0, 0.2],
                                    dirs * spd[:, None] + np.stack([np.zeros(n), np.zeros(n), rng.uniform(0.2, 1.5, n)], 1),
                                    rng.uniform(1.2, 2.4, n), rng.uniform(0.4, 0.8, n), rng.uniform(1.8, 3.2, n),
                                    [0.34, 0.28, 0.22, 0.35], 1.6, 0.2)
                    n = self.glow.count(90.0 * k, dt)
                    ang = rng.uniform(0, 2 * np.pi, n)
                    dirs = np.stack([np.cos(ang), np.sin(ang), rng.uniform(0.05, 0.4, n)], 1)
                    self.glow.emit(n, hit + [0, 0, 0.2], dirs * rng.uniform(8, 22, (n, 1)),
                                   rng.uniform(0.15, 0.35, n), 0.35, rng.uniform(0.8, 1.6, n),
                                   [2.0, 0.75, 0.2, 0.0], 2.5, 0.0)
        if crashed_now and not self.exploded:
            self._explode(st)
        if self.exploded and dt > 0:
            self._after_boom(dt)
        self.flash *= np.exp(-dt * 2.2) if dt > 0 else 1.0
        self.shake *= np.exp(-dt * 2.0) if dt > 0 else 1.0
        self.smoke.step(dt)
        self.glow.step(dt)

    # --- скорость: облака на высоте и воздушные штрихи ---------------------------------------------
    def setup_track(self, track) -> None:
        """Облака-клочья по пути падения: камера пролетает сквозь них — так видна скорость."""
        rng = np.random.default_rng(int(track.tel.meta.get("seed", 0)) + 101)
        puffs = []
        heights = track.pos[:, 2]
        for _ in range(18):
            z = rng.uniform(130.0, 420.0)
            i = int(np.argmin(np.abs(heights - z)))
            if heights.max() < z + 10:
                continue
            a = rng.uniform(0, 2 * np.pi)
            d = rng.uniform(14.0, 60.0)
            c = track.pos[i] + np.array([np.cos(a) * d, np.sin(a) * d, rng.uniform(-8, 8)])
            for _ in range(rng.integers(3, 6)):            # клочок из нескольких спрайтов
                puffs.append([*(c + rng.normal(0, [6, 6, 2.0])), rng.uniform(8, 16),
                              0.66, 0.50, 0.55, rng.uniform(0.12, 0.22), rng.random()])
        self.puffs = np.asarray(puffs, dtype="f4").reshape(-1, 9)
        self.air = np.zeros((0, 3))

    def update_air(self, st: State, active: bool) -> None:
        """Пылинки в воздухе неподвижны в мире: падающая ракета проносится мимо них."""
        rng = self.glow.rng
        if not active:
            self.air = np.zeros((0, 3))
            return
        n_want = 260
        if len(self.air):
            rel = self.air - st.pos
            far = (np.abs(rel[:, 2]) > 40.0) | (np.linalg.norm(rel[:, :2], axis=1) > 32.0)
            self.air = self.air[~far]
        n = n_want - len(self.air)
        if n > 0:
            v = st.vel / max(np.linalg.norm(st.vel), 1e-3)
            ahead = st.pos + v * rng.uniform(0 if len(self.air) < 10 else 25, 40, (n, 1))
            a = rng.uniform(0, 2 * np.pi, n)
            r = rng.uniform(2.5, 28.0, n)
            self.air = np.vstack([self.air, ahead + np.stack([np.cos(a) * r, np.sin(a) * r,
                                                               rng.uniform(-6, 6, n)], 1)])

    def static_sprites(self, eye) -> np.ndarray:
        """Облака гаснут, когда камера в них входит: пролёт сквозь — мелькание, а не белый экран."""
        if not len(self.puffs):
            return self.puffs
        p = self.puffs.copy()
        dist = np.linalg.norm(p[:, :3] - np.asarray(eye), axis=1)
        p[:, 7] *= np.clip((dist - 0.6 * p[:, 3]) / (1.2 * p[:, 3]), 0.0, 1.0)
        return p[p[:, 7] > 0.005]

    # --- взрыв -----------------------------------------------------------------------------------
    def _explode(self, st: State):
        rng = self.glow.rng
        self.exploded = True
        self.t_boom = 0.0
        self.flash = 1.0
        self.shake = 1.0
        self.flash_pos = st.pos.copy()
        g = np.array([st.pos[0], st.pos[1], 0.3])
        self.boom_at = g
        self.scorch = np.array([g[0], g[1], 0.0])
        self._fireball(g + [0, 0, 1.2], 1.0)
        # вторичные взрывы: баки и магистрали рвутся с задержкой
        self.pending = [(0.28, g + [rng.normal(0, 2.0), rng.normal(0, 2.0), 2.5], 0.6),
                        (0.65, g + [rng.normal(0, 3.0), rng.normal(0, 3.0), 1.5], 0.5),
                        (1.15, g + [rng.normal(0, 2.0), rng.normal(0, 2.0), 4.0], 0.4)]
        # кольцо пыли по земле от ударной волны
        n = 360
        ang = rng.uniform(0, 2 * np.pi, n)
        d = np.stack([np.cos(ang), np.sin(ang), rng.uniform(0.0, 0.15, n)], 1)
        self.smoke.emit(n, g + d * rng.uniform(1.0, 3.0, (n, 1)), d * rng.uniform(20, 40, (n, 1)),
                        rng.uniform(1.8, 3.2, n), rng.uniform(1.0, 1.8, n), rng.uniform(2.5, 5.0, n),
                        [0.34, 0.27, 0.21, 0.35], 1.6, 0.4)
        # искры
        n = 500
        d = self._dirs(rng, n, 0.5)
        self.glow.emit(n, g + [0, 0, 1.0], d * rng.uniform(15, 55, (n, 1)), rng.uniform(0.8, 2.4, n),
                       0.12, 0.07, [4.0, 2.2, 0.8, 0.0], 0.3, -9.8)
        # обломки — настоящие куски ракеты: сегменты корпуса, рули, опоры, сопло
        self.chunks = self._make_chunks(st, rng)

    def _fireball(self, p, scale: float):
        rng = self.glow.rng
        s = scale
        n = int(10 * s) + 3
        d = self._dirs(rng, n, 0.4)
        self.glow.emit(n, p + d * rng.uniform(0, 1.5, (n, 1)), d * rng.uniform(3, 9, (n, 1)) * s,
                       rng.uniform(0.3, 0.5, n), rng.uniform(2.5, 3.5, n) * s, rng.uniform(7.0, 10.0, n) * s,
                       [0.6, 0.6, 0.6, 0.0], 2.6, 3.0, fire=1.0)
        n = int(170 * s) + 20
        d = self._dirs(rng, n, 0.6)
        self.glow.emit(n, p + d * rng.uniform(0, 3.0, (n, 1)) * s, d * rng.uniform(6, 22, (n, 1)) * s,
                       rng.uniform(1.0, 2.6, n), rng.uniform(1.2, 2.0, n) * s, rng.uniform(3.5, 7.5, n) * s,
                       [0.9, 0.9, 0.9, 0.0], 2.2, 5.0, fire=1.0)
        n = int(260 * s) + 20
        d = self._dirs(rng, n, 0.8)
        self.smoke.emit(n, p + d * rng.uniform(0, 3.5, (n, 1)) * s, d * rng.uniform(3, 12, (n, 1)) * s,
                        rng.uniform(7.0, 12.0, n), rng.uniform(2.5, 3.5, n) * s, rng.uniform(9.0, 16.0, n) * s,
                        [0.05, 0.042, 0.038, 0.85], 1.0, 2.6, delay=rng.uniform(0.15, 0.55, n))
        self.flash = max(self.flash, 0.6 * s)
        self.shake = max(self.shake, 0.7 * s)

    def _make_chunks(self, st: State, rng) -> list[dict]:
        from .meshes import FIN_MOUNTS, GIMBAL_PIVOT as PIVOT, HULL_SEGMENTS, LEG_FOOT, LEG_HINGE, rot_z
        parts = []
        for i, (z0, z1) in enumerate(HULL_SEGMENTS):
            parts.append(("seg%d" % i, np.eye(4), np.array([0, 0, (z0 + z1) / 2]), 0.25))
        for k, (offset, angle) in enumerate(FIN_MOUNTS):
            m = np.eye(4)
            m[:3, 3] = offset
            parts.append(("fin", m @ rot_z(angle), offset.copy(), 0.18))
        m = np.eye(4)
        m[:3, 3] = PIVOT
        parts.append(("bell", m, PIVOT.copy(), 0.2))
        for k in range(4):
            rz = rot_z(np.pi / 4 + k * np.pi / 2)
            p0, p1 = rz[:3, :3] @ LEG_HINGE, rz[:3, :3] @ LEG_FOOT
            from .meshes import strut_matrix
            parts.append(("leg", strut_matrix(p0, p1, 0.06), (p0 + p1) / 2, 0.08))
        chunks = []
        for name, m_part, c, rb in parts:
            base = np.eye(4)
            base[:3, 3] = -c
            base = base @ m_part                      # меш -> система обломка (центр в нуле)
            out = st.rot @ np.array([c[0], c[1], 0.0])
            out = out / max(np.linalg.norm(out), 1e-3)
            vel = (st.vel * 0.1 + out * rng.uniform(4, 12) + rng.normal(0, 3, 3)
                   + np.array([0, 0, rng.uniform(7, 17)]))
            chunks.append(dict(name=name, base=base, pos=st.pos + st.rot @ c, rot=st.rot.copy(), vel=vel,
                               omega=rng.normal(0, 5, 3), rb=rb, burn=rng.uniform(2.5, 7.0), rest=False))
        return chunks

    @staticmethod
    def _dirs(rng, n, up):
        d = rng.normal(0, 1, (n, 3))
        d[:, 2] = np.abs(d[:, 2]) + up
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    @staticmethod
    def _rodrigues(w: np.ndarray) -> np.ndarray:
        th = np.linalg.norm(w)
        if th < 1e-8:
            return np.eye(3)
        k = w / th
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

    def _after_boom(self, dt: float):
        rng = self.glow.rng
        self.t_boom += dt
        t = self.t_boom
        for item in [p for p in self.pending if p[0] <= t]:
            self._fireball(item[1], item[2])
            self.pending.remove(item)
        # ударная волна по земле и выжженное пятно
        radius = 95.0 * (t ** 0.55)
        self.shock = np.array([self.boom_at[0], self.boom_at[1], radius, max(0.0, 1.0 - t / 1.8) ** 1.4])
        self.scorch[2] = min(9.0, 9.0 * t / 0.4)
        # обломки: баллистика, кувырок, отскок от земли, горение
        for c in self.chunks:
            if not c["rest"]:
                c["vel"][2] -= 9.8 * dt
                c["vel"] *= np.exp(-0.12 * dt)
                c["pos"] = c["pos"] + c["vel"] * dt
                c["rot"] = self._rodrigues(c["omega"] * dt) @ c["rot"]
                if c["pos"][2] < c["rb"]:
                    c["pos"][2] = c["rb"]
                    if c["vel"][2] < 0:
                        c["vel"][2] = -c["vel"][2] * 0.3
                    c["vel"][:2] *= 0.55
                    c["omega"] *= 0.5
                    self.smoke.emit(6, c["pos"], self._dirs(rng, 6, 0.3) * 3.0, rng.uniform(1.2, 2.2, 6),
                                    0.6, 2.4, [0.34, 0.28, 0.22, 0.5], 1.5, 0.4)
                    if np.linalg.norm(c["vel"]) < 0.8:
                        c["rest"] = True
            c["burn"] -= dt
            if c["burn"] > 0:
                k = min(1.0, c["burn"] / 2.0)
                n = self.smoke.count(26.0 * k, dt)
                self.smoke.emit(n, c["pos"] + rng.normal(0, 0.15, (n, 3)), rng.normal(0, 0.5, (n, 3)) + [0, 0, 1.0],
                                rng.uniform(1.8, 3.2, n), 0.45, rng.uniform(1.8, 3.4, n),
                                [0.055, 0.047, 0.042, 0.7], 2.0, 1.2)
                n = self.glow.count(30.0 * k, dt)
                self.glow.emit(n, c["pos"] + rng.normal(0, 0.12, (n, 3)), rng.normal(0, 0.6, (n, 3)) + [0, 0, 1.5],
                               rng.uniform(0.25, 0.6, n), rng.uniform(0.4, 0.7, n), rng.uniform(0.6, 1.1, n),
                               [1.0, 1.0, 1.0, 0.0], 1.5, 1.0, fire=1.0)
        # центр догорает: языки пламени и столб чёрного дыма
        burn = float(np.clip(1.0 - (t - 1.0) / 8.0, 0.0, 1.0))
        if burn > 0:
            n = self.glow.count(70.0 * burn, dt)
            self.glow.emit(n, self.boom_at + np.c_[rng.normal(0, 2.0, (n, 2)), rng.uniform(0, 0.6, n)],
                           np.c_[rng.normal(0, 0.8, (n, 2)), rng.uniform(2.0, 5.0, n)],
                           rng.uniform(0.6, 1.2, n), rng.uniform(0.7, 1.2, n), rng.uniform(1.5, 2.6, n),
                           [1.0, 1.0, 1.0, 0.0], 1.0, 2.0, fire=1.0)
            n = self.smoke.count(30.0 * burn, dt)
            self.smoke.emit(n, self.boom_at + np.c_[rng.normal(0, 1.5, (n, 2)), rng.uniform(1.5, 3.0, n)],
                            np.c_[rng.normal(0, 0.8, (n, 2)), rng.uniform(3.0, 6.0, n)],
                            rng.uniform(6.0, 9.0, n), rng.uniform(2.0, 3.0, n), rng.uniform(8.0, 14.0, n),
                            [0.045, 0.04, 0.036, 0.85], 0.5, 0.8)
