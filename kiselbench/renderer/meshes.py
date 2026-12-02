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
    """Корпус и юбка двигателя (в осях ракеты, центр корпуса). Опоры — отдельно, они выпускаются."""
    return np.vstack([
        cylinder(0.185, 0.185, -2.25, 2.385),                 # корпус 4,77 м
        cylinder(0.25, 0.20, -2.25, -1.85),                   # юбка двигательного отсека
        # продольный кабель-канал и кольца-стыки: мелкие детали, которые видны на крупном плане
        # канал — между двумя надписями (они на азимутах около -52° и 128°)
        box((0.055, 0.055, 3.9), (0.195 * np.cos(np.radians(38)), 0.195 * np.sin(np.radians(38)), 0.1)),
        cylinder(0.192, 0.192, 1.76, 1.80, caps=False),
        cylinder(0.192, 0.192, -0.62, -0.58, caps=False),
    ])


# куски корпуса для обломков: (z0, z1) в осях ракеты — шейдер корпуса красит их как целую ракету
HULL_SEGMENTS = [(-2.25, -0.95), (-0.95, 0.55), (0.55, 2.385)]


def hull_segment(z0: float, z1: float) -> np.ndarray:
    parts = [cylinder(0.185, 0.185, z0, z1)]
    if z0 <= -2.2:
        parts.append(cylinder(0.25, 0.20, -2.25, -1.85))
    return np.vstack(parts)


def unit_box() -> np.ndarray:
    """Куб 1x1x1 с центром в нуле: стойки опор растягиваются матрицей модели."""
    return box((1.0, 1.0, 1.0))


def foot_pad() -> np.ndarray:
    return cylinder(0.08, 0.08, -0.025, 0.025, seg=12)


# опора в осях ракеты при азимуте 0: шарнир у юбки, бедро штока на корпусе, пятка в выпущенном виде
LEG_HINGE = np.array([0.19, 0.0, -2.05])
LEG_HIP = np.array([0.19, 0.0, -1.35])
LEG_FOOT = np.array([0.62, 0.0, -2.40])
LEG_FOLD = np.radians(127.0)     # сложенная опора прижата к корпусу пяткой вверх


def leg_points(k: int, deploy: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Шарнир, бедро и пятка опоры k при доле выпуска deploy (0 — сложена, 1 — выпущена)."""
    a = np.pi / 4 + k * np.pi / 2
    th = LEG_FOLD * (1.0 - deploy)
    rel = LEG_FOOT - LEG_HINGE
    x, z = rel[0], rel[2]
    foot = LEG_HINGE + np.array([x * np.cos(th) - z * np.sin(th), 0.0, x * np.sin(th) + z * np.cos(th)])
    rz = rot_z(a)[:3, :3]
    return rz @ LEG_HINGE, rz @ LEG_HIP, rz @ foot


def strut_matrix(p0, p1, w: float) -> np.ndarray:
    """Матрица, которая растягивает единичный куб в брусок от p0 до p1 толщиной w."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    length = max(np.linalg.norm(d), 1e-4)
    z = d / length
    x = np.cross(z, [0, 0, 1.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x * w, y * w, z * length, (p0 + p1) / 2
    return m


def terrain_grid(radius: float = 3000.0, rings: int = 220, sectors: int = 400) -> np.ndarray:
    """Полярная сетка рельефа вокруг площадки: густо у центра, редко у края. Только xy, высоту
    считает вершинный шейдер — та же функция, что и для освещения."""
    r = radius * (np.linspace(0, 1, rings + 1) ** 2.4)
    a = np.linspace(0, 2 * np.pi, sectors + 1)
    R, A = np.meshgrid(r, a, indexing="ij")
    xy = np.stack([R * np.cos(A), R * np.sin(A)], -1)          # (rings+1, sectors+1, 2)
    p00, p10 = xy[:-1, :-1], xy[1:, :-1]
    p11, p01 = xy[1:, 1:], xy[:-1, 1:]
    quads = np.stack([p00, p10, p11, p00, p11, p01], 2)        # (rings, sectors, 6, 2)
    return quads.reshape(-1, 2).astype("f4")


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
