"""Процедурная геометрия: ракета по размерам из rocket.urdf, площадка, конус факела.

Размеры корпуса, двигателя, решётчатых рулей и опор взяты из URDF PyFlyt, чтобы картинка
совпадала с тем, что считает физика. Формат вершин: позиция (3) + нормаль (3), float32.
"""
from __future__ import annotations

import numpy as np

SEG = 32


def cylinder(r0: float, r1: float, z0: float, z1: float, seg: int = SEG, caps: bool = True) -> np.ndarray:
    """Усечённый конус вдоль Z от z0 (радиус r0) до z1 (радиус r1)."""
    tris = []
    a = np.linspace(0, 2 * np.pi, seg + 1)
    slope = (r0 - r1) / (z1 - z0) if z1 != z0 else 0.0
    for i in range(seg):
        c0, s0, c1, s1 = np.cos(a[i]), np.sin(a[i]), np.cos(a[i + 1]), np.sin(a[i + 1])
        n0 = np.array([c0, s0, slope]); n0 /= np.linalg.norm(n0)
        n1 = np.array([c1, s1, slope]); n1 /= np.linalg.norm(n1)
        p00, p01 = [r0 * c0, r0 * s0, z0], [r1 * c0, r1 * s0, z1]
        p10, p11 = [r0 * c1, r0 * s1, z0], [r1 * c1, r1 * s1, z1]
        tris += [(p00, n0), (p10, n1), (p11, n1), (p00, n0), (p11, n1), (p01, n0)]
        if caps:
            tris += [([0, 0, z1], [0, 0, 1]), (p01, [0, 0, 1]), (p11, [0, 0, 1])]
            tris += [([0, 0, z0], [0, 0, -1]), (p10, [0, 0, -1]), (p00, [0, 0, -1])]
    return np.array([[*p, *n] for p, n in tris], dtype="f4")


def box(size, center=(0, 0, 0)) -> np.ndarray:
    sx, sy, sz = np.asarray(size) / 2
    cx, cy, cz = center
    faces = [
        ([1, 0, 0], [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]]),
        ([-1, 0, 0], [[-1, 1, -1], [-1, -1, -1], [-1, -1, 1], [-1, 1, 1]]),
        ([0, 1, 0], [[1, 1, -1], [-1, 1, -1], [-1, 1, 1], [1, 1, 1]]),
        ([0, -1, 0], [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]]),
        ([0, 0, 1], [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]),
        ([0, 0, -1], [[-1, 1, -1], [1, 1, -1], [1, -1, -1], [-1, -1, -1]]),
    ]
    out = []
    for n, q in faces:
        q = [[cx + x * sx, cy + y * sy, cz + z * sz] for x, y, z in q]
        for idx in (0, 1, 2, 0, 2, 3):
            out.append([*q[idx], *n])
    return np.array(out, dtype="f4")


def transform(mesh: np.ndarray, m: np.ndarray) -> np.ndarray:
    out = mesh.copy()
    out[:, :3] = mesh[:, :3] @ m[:3, :3].T + m[:3, 3]
    n = mesh[:, 3:6] @ m[:3, :3].T
    out[:, 3:6] = n / np.linalg.norm(n, axis=1, keepdims=True)
    return out


def rot_z(a: float) -> np.ndarray:
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return m


def strut(p0, p1, w: float) -> np.ndarray:
    """Брусок квадратного сечения от p0 до p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    length = np.linalg.norm(d)
    z = d / length
    x = np.cross(z, [0, 0, 1.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, (p0 + p1) / 2
    return transform(box((w, w, length)), m)


def rocket_body() -> np.ndarray:
    """Корпус, юбка двигателя и опоры — неподвижные части (в осях ракеты, центр корпуса)."""
    parts = [
        cylinder(0.185, 0.185, -2.25, 2.385),                 # корпус 4,77 м
        cylinder(0.25, 0.20, -2.25, -1.85),                   # юбка двигательного отсека
    ]
    for k in range(4):
        a = np.pi / 4 + k * np.pi / 2
        c, s = np.cos(a), np.sin(a)
        hip = [0.17 * c, 0.17 * s, -1.35]
        knee = [0.17 * c, 0.17 * s, -2.05]
        foot = [0.62 * c, 0.62 * s, -2.40]
        parts.append(strut(hip, foot, 0.055))
        parts.append(strut(knee, foot, 0.04))
        parts.append(transform(cylinder(0.08, 0.08, -0.025, 0.025, seg=12),
                               _translate(foot)))
    return np.vstack(parts)


def _translate(p) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = p
    return m


def grid_fin() -> np.ndarray:
    """Решётчатый руль 0,3 x 0,3 м в своей системе: ось вращения — радиальная X."""
    parts = [box((0.30, 0.03, 0.30), (0.0, 0, 0))]
    # решётка: рамка + перемычки, чтобы на крупном плане читалось как grid fin
    frame = []
    for z in (-0.14, -0.05, 0.05, 0.14):
        frame.append(box((0.30, 0.05, 0.012), (0, 0, z)))
    for x in (-0.14, -0.05, 0.05, 0.14):
        frame.append(box((0.012, 0.05, 0.30), (x, 0, 0)))
    return np.vstack(parts + frame)


def engine_bell() -> np.ndarray:
    """Сопло в своей системе: точка подвеса в начале координат, срез на z = -0.42."""
    return np.vstack([
        cylinder(0.09, 0.11, -0.12, 0.0, caps=False),
        cylinder(0.11, 0.20, -0.42, -0.12, caps=False),
    ])


def pad() -> np.ndarray:
    """Площадка PyFlyt: цилиндр радиусом 2 м, верх на 0,15 м."""
    return cylinder(2.0, 2.0, 0.05, 0.15, seg=64)


def plume_cone(seg: int = 40, rings: int = 16) -> np.ndarray:
    """Конус факела: z от 0 до -1, радиус от 0,35 до 1, плюс параметр u вдоль длины (7-й столбец)."""
    out = []
    a = np.linspace(0, 2 * np.pi, seg + 1)
    us = np.linspace(0, 1, rings + 1)
    radius = lambda u: 0.35 + 0.65 * u ** 0.7  # noqa: E731
    for j in range(rings):
        for i in range(seg):
            quad = []
            for (uu, aa) in ((us[j], a[i]), (us[j], a[i + 1]), (us[j + 1], a[i + 1]), (us[j + 1], a[i])):
                r = radius(uu)
                quad.append([r * np.cos(aa), r * np.sin(aa), -uu, np.cos(aa), np.sin(aa), 0.3, uu])
            for idx in (0, 1, 2, 0, 2, 3):
                out.append(quad[idx])
    return np.array(out, dtype="f4")


FIN_MOUNTS = [  # (смещение в осях ракеты, угол поворота вокруг Z) — как в rocket.urdf
    (np.array([0.35 + 0.0, 0.0, 2.051]), 0.0),          # fin_pos_x
    (np.array([-0.35, 0.0, 2.051]), np.pi),             # fin_neg_x
    (np.array([0.0, 0.35, 2.051]), np.pi / 2),          # fin_pos_y
    (np.array([0.0, -0.35, 2.051]), -np.pi / 2),        # fin_neg_y
]
GIMBAL_PIVOT = np.array([0.0, 0.0, -2.2])
NOZZLE_EXIT = -0.42          # относительно точки подвеса
