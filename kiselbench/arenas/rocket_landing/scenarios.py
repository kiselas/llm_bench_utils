"""Сценарии KiselBench #001: шесть уровней сложности (раздел 3 плана).

Уровень — распределение параметров, сценарий — пара (уровень, зерно). Распределения публичны,
открытые зёрна лежат здесь, скрытые — в приватном файле вне репозитория (`KISELBENCH_HIDDEN` или
`kiselbench/private/hidden_v1.json`). Любое зерно из публичного диапазона можно сгенерировать
самому: так модель отлаживает контроллер на сколько угодно сценариях, не видя скрытых.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

VERSION = "v1"
REPO = Path(__file__).resolve().parents[3]
HIDDEN_DEFAULT = REPO / "kiselbench" / "private" / f"hidden_{VERSION}.json"
PUBLIC_SEEDS = range(0, 1_000_000)          # открытый генератор; скрытые зёрна берутся вне этого диапазона

# базовый шум датчиков (множитель obs_noise = 1)
OBS_SIGMA = dict(ang_vel=0.01, quat=0.002, vel=0.05, pos=0.10)


@dataclass
class Scenario:
    level: int = 1
    seed: int = 0                # зерно уровня (то, что публикуется)
    pos: tuple = (0.0, 0.0, 450.0)
    orn: tuple = (0.0, 0.0, 0.0)
    lin_vel: tuple = (0.0, 0.0, 0.0)
    ang_vel: tuple = (0.0, 0.0, 0.0)
    wind: float = 0.0            # м/с, средний ветер на высоте
    wind_dir: float = 0.0        # рад
    gust: float = 0.0            # м/с, амплитуда порывов
    thrust_k: float = 1.0        # множитель тяги двигателя
    thrust_noise: float = 0.01   # noise_ratio PyFlyt (штатно 0.01)
    fuel: float = 0.05           # доля бака
    obs_noise: float = 0.0       # множитель шума датчиков
    obs_delay: int = 0           # шагов агента (25 мс)
    act_delay: int = 0
    ignition_delay: float = 0.0  # с: первое зажигание срабатывает с задержкой
    meta: dict = field(default_factory=dict)

    @property
    def sim_seed(self) -> int:
        """Зерно симуляции: своё у каждой пары (уровень, зерно), без пересечений между уровнями."""
        return int(np.random.SeedSequence([self.level, self.seed]).generate_state(1)[0])

    @property
    def key(self) -> str:
        return f"L{self.level}-{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        d = dict(d)
        for k in ("pos", "orn", "lin_vel", "ang_vel"):
            d[k] = tuple(d[k])
        return cls(**d)


@dataclass(frozen=True)
class Level:
    number: int
    name: str
    tests: str
    weight: float
    verified: bool               # засчитываются только доказанно решаемые сценарии


LEVELS = {
    1: Level(1, "Посадка", "сам hoverslam", 5, True),
    2: Level(2, "Сброс", "трудный старт", 10, True),
    3: Level(3, "Ветер", "компенсация возмущений", 20, True),
    4: Level(4, "Чужая ракета", "оценка параметров на лету", 20, True),
    5: Level(5, "Запаздывание и сбой", "устойчивость контура", 20, True),
    6: Level(6, "Предел", "всё вместе", 25, False),
}

# открытые сценарии: по два на уровень, в репозитории
OPEN_SEEDS = {L: [11 * L, 11 * L + 1] for L in LEVELS}


def sample(level: int, seed: int) -> Scenario:
    """Сценарий уровня по зерну. Диапазоны откалиброваны 2026-12-02 (раздел 3 плана)."""
    r = np.random.default_rng([level, seed])
    u = lambda a, b: float(r.uniform(a, b))  # noqa: E731

    def start(off, tilt, v, vz, w):
        a = u(0, 2 * np.pi)
        d = off * np.sqrt(u(0, 1))
        return dict(pos=(d * np.cos(a), d * np.sin(a), u(400, 450)),
                    orn=(u(-tilt, tilt), u(-tilt, tilt), u(-np.pi, np.pi)),
                    lin_vel=(u(-v, v), u(-v, v), u(vz, 0)),
                    ang_vel=(u(-w, w), u(-w, w), u(-w / 2, w / 2)))

    S = lambda **kw: Scenario(level=level, seed=seed, **kw)  # noqa: E731
    if level == 1:
        return S(**start(15, 0.2, 2, 0, 0))
    if level == 2:
        return S(**start(30, 0.5, 4, -110, 0.3))
    if level == 3:
        # ветер 4–10 м/с: от 10,6 м/с даже сильный эталон не держит висение
        wv = u(4, 10)
        return S(wind=wv, gust=wv * u(0.3, 0.5), wind_dir=u(0, 2 * np.pi), **start(20, 0.3, 3, -50, 0.2))
    if level == 4:
        return S(thrust_k=u(0.85, 1.15), thrust_noise=u(0.01, 0.05), fuel=u(0.025, 0.04), obs_noise=u(1, 2),
                 wind=u(0, 5), gust=u(0, 2), wind_dir=u(0, 2 * np.pi), **start(20, 0.3, 3, -50, 0.2))
    if level == 5:
        # задержка первого зажигания вместо отказа в случайный момент: тот попадал на последние
        # метры, где его не спасти никаким управлением
        return S(obs_delay=int(r.integers(1, 3)), act_delay=int(r.integers(0, 2)), obs_noise=u(2, 4),
                 ignition_delay=u(0.3, 0.8), **start(20, 0.3, 3, -50, 0.2))
    if level == 6:
        # ветер решает: при 6–11 м/с сильный эталон сажает 4/20, при 4–8 — 10/20
        wv = u(4, 8)
        return S(wind=wv, gust=wv * 0.5, wind_dir=u(0, 2 * np.pi), thrust_k=u(0.85, 1.15), fuel=u(0.03, 0.035),
                 obs_delay=2, obs_noise=u(2, 3), **start(35, 0.5, 6, -110, 0.4))
    raise ValueError(f"нет уровня {level}")


def open_suite() -> list[Scenario]:
    return [sample(L, s) for L in LEVELS for s in OPEN_SEEDS[L]]


def hidden_path() -> Path:
    return Path(os.environ.get("KISELBENCH_HIDDEN", HIDDEN_DEFAULT))


def hidden_suite() -> tuple[list[Scenario], dict]:
    """Скрытый набор и опорные данные (остаток топлива лучшего эталона на каждом сценарии)."""
    p = hidden_path()
    if not p.exists():
        raise SystemExit(f"скрытого набора нет: {p} (создаётся make_hidden.py на машине организатора)")
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("version") != VERSION:
        raise SystemExit(f"скрытый набор версии {data.get('version')}, а бенч — {VERSION}")
    scen = [sample(int(it["level"]), int(it["seed"])) for it in data["items"]]
    ref = {f"L{it['level']}-{it['seed']}": it.get("ref") or {} for it in data["items"]}
    return scen, ref
