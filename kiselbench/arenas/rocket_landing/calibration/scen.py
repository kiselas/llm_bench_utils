"""Прототип адаптера сценариев: возмущения без правки законов физики PyFlyt.

Рычаги: старт (положение, ориентация, скорости), ветер с порывами (штатное поле ветра Aviary),
тяга двигателя (max_thrust), шум тяги (noise_ratio), запас топлива, шум и задержка датчиков,
задержка команд, отказ двигателя на интервал.
"""
from __future__ import annotations

import importlib.util
import sys
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import gymnasium as gym
import PyFlyt.gym_envs  # noqa: F401

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))


@dataclass
class Scenario:
    seed: int = 0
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
    obs_noise: float = 0.0       # множитель шума датчиков (1.0 = базовый уровень)
    obs_delay: int = 0           # шагов агента
    act_delay: int = 0
    engine_out: tuple = ()       # (t0, длительность) — двигатель не зажигается
    ignition_delay: float = 0.0  # с: первое зажигание срабатывает с задержкой
    meta: dict = field(default_factory=dict)


def make_wind(s: Scenario):
    rng = np.random.default_rng(s.seed + 7777)
    d = np.array([np.cos(s.wind_dir), np.sin(s.wind_dir), 0.0])
    perp = np.array([-d[1], d[0], 0.0])
    k = 6
    amp = rng.uniform(0.5, 1.0, k)
    amp = amp / amp.sum() * s.gust
    w = rng.uniform(0.15, 1.2, k)          # рад/с
    ph = rng.uniform(0, 2 * np.pi, k)
    axis = rng.integers(0, 3, k)            # вдоль, поперёк, вертикально
    kz = rng.uniform(0.005, 0.03, k)        # пространственная частота по высоте

    def field_fn(t, pos):
        pos = np.atleast_2d(pos)
        h = np.clip(pos[:, 2], 1.0, None)
        mean = s.wind * np.clip(h / 200.0, 0.05, 1.0) ** 0.25      # пограничный слой
        out = mean[:, None] * d[None, :]
        for i in range(k):
            g = amp[i] * np.sin(w[i] * t + ph[i] + kz[i] * pos[:, 2])
            vec = (d, perp, np.array([0, 0, 0.4]))[axis[i]]
            out = out + g[:, None] * vec[None, :]
        return out
    return field_fn


OBS_SIGMA = dict(ang_vel=0.01, quat=0.002, vel=0.05, pos=0.10)   # базовый уровень шума датчиков


def noisy(obs, s: Scenario, rng):
    if s.obs_noise <= 0:
        return obs
    o = obs.copy()
    k = s.obs_noise
    o[0:3] += rng.normal(0, OBS_SIGMA["ang_vel"] * k, 3)
    q = o[3:7] + rng.normal(0, OBS_SIGMA["quat"] * k, 4)
    o[3:7] = q / np.linalg.norm(q)
    o[7:10] += rng.normal(0, OBS_SIGMA["vel"] * k, 3)
    o[10:13] += rng.normal(0, OBS_SIGMA["pos"] * k, 3)
    return o


def load_module(path):
    spec = importlib.util.spec_from_file_location("ctrl_%d" % np.random.randint(1e9), path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(s: Scenario, ctrl_path: str, oracle: bool = False) -> dict:
    env = gym.make("PyFlyt/Rocket-Landing-v4")
    u = env.unwrapped
    u.start_pos = np.array([s.pos])
    u.start_orn = np.array([s.orn])
    obs, info = env.reset(seed=s.seed, options={})
    av = u.env
    drone = av.drones[0]
    av.resetBaseVelocity(drone.Id, list(s.lin_vel), list(s.ang_vel))
    if s.wind or s.gust:
        av.register_wind_field_function(make_wind(s))
    drone.boosters.max_thrust = drone.boosters.max_thrust * s.thrust_k
    drone.boosters.noise_ratio = np.array([s.thrust_noise])
    drone.boosters.ratio_fuel_remaining[:] = s.fuel
    # наблюдение после правок состояния
    obs = u.state if hasattr(u, "state") else obs
    mod = load_module(ctrl_path)
    if oracle and hasattr(mod, "MAX_THRUST"):
        mod.MAX_THRUST *= s.thrust_k
        mod.MIN_THRUST *= s.thrust_k
    ctrl = mod.Controller()
    ctrl.reset()
    rng = np.random.default_rng(s.seed + 31337)
    obs_q = deque([noisy(obs, s, rng)] * (s.obs_delay + 1), maxlen=s.obs_delay + 1)
    act_q = deque([np.zeros(7)] * (s.act_delay + 1), maxlen=s.act_delay + 1)
    term = trunc = False
    step = 0
    true_vel_hist = []
    first_ign = None
    while not (term or trunc):
        a = np.asarray(ctrl.act(obs_q[0].copy()), dtype=np.float64)
        act_q.append(a)
        a = act_q[0].copy()
        t = step / 40.0
        if s.ignition_delay and a[3] > 0.5 and first_ign is None:
            first_ign = t
        if first_ign is not None and t < first_ign + s.ignition_delay:
            a[3] = 0.0
        if s.engine_out and s.engine_out[0] <= t < s.engine_out[0] + s.engine_out[1]:
            a[3] = 0.0
        obs, r, term, trunc, info = env.step(a)
        obs_q.append(noisy(obs, s, rng))
        true_vel_hist.append(np.linalg.norm(obs[7:10]))
        step += 1
    env.close()
    pos = obs[10:13]
    return dict(success=bool(info.get("env_complete", False)),
                crash=bool(info.get("fatal_collision", False)),
                out=bool(info.get("out_of_bounds", False)),
                steps=step, fuel=float(obs[25]), offset=float(np.linalg.norm(pos[:2])),
                touch_speed=float(max(true_vel_hist[-3:]) if true_vel_hist else 0))
