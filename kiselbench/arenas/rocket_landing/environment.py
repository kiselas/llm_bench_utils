"""Адаптер среды: сценарий уровня -> эпизод PyFlyt с возмущениями, без правки законов физики.

Штатные рычаги PyFlyt: начальное состояние, поле ветра Aviary (учитывается в сопротивлении корпуса
и рулей), тяга и шум двигателя, запас топлива. Прослойка между средой и контроллером: шум и
задержка наблюдений, задержка команд, задержка первого зажигания. Телеметрия пишет истинное
состояние, контроллер видит искажённое.
"""
from __future__ import annotations

import time
from collections import deque

import gymnasium as gym
import numpy as np
import PyFlyt.gym_envs  # noqa: F401  регистрирует среды PyFlyt

from .scenarios import OBS_SIGMA, Scenario
from .telemetry import AGENT_HZ, Telemetry

ENV_ID = "PyFlyt/Rocket-Landing-v4"
EPISODE_STEPS = 1200          # 30 с


class ControllerFailure(Exception):
    """Контроллер упал, вернул мусор или превысил лимит времени — провал испытания."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


def make_wind(s: Scenario):
    """Средний ветер с пограничным слоем и шесть синусоидальных порывов (вдоль, поперёк, вертикально)."""
    rng = np.random.default_rng([s.sim_seed, 1])
    d = np.array([np.cos(s.wind_dir), np.sin(s.wind_dir), 0.0])
    perp = np.array([-d[1], d[0], 0.0])
    k = 6
    amp = rng.uniform(0.5, 1.0, k)
    amp = amp / amp.sum() * s.gust
    w = rng.uniform(0.15, 1.2, k)
    ph = rng.uniform(0, 2 * np.pi, k)
    axis = rng.integers(0, 3, k)
    kz = rng.uniform(0.005, 0.03, k)
    axes = (d, perp, np.array([0.0, 0.0, 0.4]))

    def field(t, pos):
        pos = np.atleast_2d(pos)
        h = np.clip(pos[:, 2], 1.0, None)
        mean = s.wind * np.clip(h / 200.0, 0.05, 1.0) ** 0.25
        out = mean[:, None] * d[None, :]
        for i in range(k):
            g = amp[i] * np.sin(w[i] * t + ph[i] + kz[i] * pos[:, 2])
            out = out + g[:, None] * axes[axis[i]][None, :]
        return out
    return field


def _noisy(obs: np.ndarray, s: Scenario, rng) -> np.ndarray:
    if s.obs_noise <= 0:
        return obs.copy()
    o = obs.copy()
    k = s.obs_noise
    o[0:3] += rng.normal(0, OBS_SIGMA["ang_vel"] * k, 3)
    q = o[3:7] + rng.normal(0, OBS_SIGMA["quat"] * k, 4)
    o[3:7] = q / np.linalg.norm(q)
    o[7:10] += rng.normal(0, OBS_SIGMA["vel"] * k, 3)
    o[10:13] += rng.normal(0, OBS_SIGMA["pos"] * k, 3)
    return o


def make_env(s: Scenario):
    """Среда, сброшенная в начальное состояние сценария, и первое (истинное) наблюдение."""
    env = gym.make(ENV_ID)
    u = env.unwrapped
    u.start_pos = np.array([s.pos])
    u.start_orn = np.array([s.orn])
    obs, _ = env.reset(seed=s.sim_seed, options={})
    av = u.env
    drone = av.drones[0]
    av.resetBaseVelocity(drone.Id, list(s.lin_vel), list(s.ang_vel))
    if s.wind or s.gust:
        av.register_wind_field_function(make_wind(s))
    drone.boosters.max_thrust = drone.boosters.max_thrust * s.thrust_k
    drone.boosters.noise_ratio = np.array([s.thrust_noise])
    drone.boosters.ratio_fuel_remaining[:] = s.fuel
    # первое наблюдение пересчитываем после правок: начальная скорость и топливо уже в нём
    drone.update_state()
    u.compute_state()
    return env, np.array(u.state, dtype=np.float64)


def run_episode(s: Scenario, policy, record: bool = True) -> tuple[Telemetry, dict]:  # noqa: ARG001
    """Эпизод сценария. `policy` — объект с `reset()` и `act(obs)`; исключение `ControllerFailure`
    из него завершает эпизод провалом."""
    env, obs = make_env(s)
    rng = np.random.default_rng([s.sim_seed, 2])
    tel = Telemetry(meta={"env": ENV_ID, "scenario": s.to_dict(), "label": s.key, "agent_hz": AGENT_HZ})
    tel.record(obs, None)
    obs_q = deque([_noisy(obs, s, rng)] * (s.obs_delay + 1), maxlen=s.obs_delay + 1)
    act_q = deque([np.zeros(7)] * (s.act_delay + 1), maxlen=s.act_delay + 1)
    first_ign = None
    failure = None
    ctrl_time = 0.0
    info: dict = {}
    term = trunc = False
    step = 0
    try:
        policy.reset()
        while not (term or trunc):
            t0 = time.perf_counter()
            a = policy.act(obs_q[0].copy())
            ctrl_time += time.perf_counter() - t0
            a = np.asarray(a, dtype=np.float64).reshape(-1)
            if a.shape != (7,) or not np.all(np.isfinite(a)):
                raise ControllerFailure("bad_action", f"форма {a.shape}, конечные: {bool(np.all(np.isfinite(a)))}")
            a = np.clip(a, [-1, -1, -1, 0, 0, -1, -1], [1, 1, 1, 1, 1, 1, 1])
            act_q.append(a)
            a = act_q[0].copy()
            t = step / AGENT_HZ
            if s.ignition_delay and a[3] > 0.5 and first_ign is None:
                first_ign = t
            if first_ign is not None and t < first_ign + s.ignition_delay:
                a[3] = 0.0
            obs, _, term, trunc, info = env.step(a)
            obs_q.append(_noisy(obs, s, rng))
            tel.record(obs, a)           # нужна всегда: по ней считаются метрики касания
            step += 1
    except ControllerFailure as e:
        failure = e
    finally:
        env.close()
    tel.outcome = outcome(tel, info, failure, ctrl_time, step)
    return tel, tel.outcome


def outcome(tel: Telemetry, info: dict, failure: ControllerFailure | None, ctrl_time: float, steps: int) -> dict:
    """Исход и метрики касания по истинной телеметрии."""
    pad = tel.array("pad")[:, 0]
    vel = tel.array("vel_body")
    ang = tel.array("ang_vel")
    pos = tel.array("pos")
    touch = np.nonzero(pad > 0.5)[0]
    k = int(touch[0]) if len(touch) else None
    out = {
        "success": failure is None and bool(info.get("env_complete", False)),
        "crash": failure is None and bool(info.get("fatal_collision", False)),
        "out_of_bounds": failure is None and bool(info.get("out_of_bounds", False)),
        "controller_failure": failure.reason if failure else None,
        "failure_detail": failure.detail if failure else None,
        "steps": steps,
        "seconds": steps / AGENT_HZ,
        "fuel_start": float(tel.columns["fuel"][0][0]),
        "fuel_left": float(tel.columns["fuel"][-1][0]),
        "offset": float(np.linalg.norm(pos[-1, :2])),
        # скорости «перед касанием» — как их проверяет PyFlyt: состояние на шаге до контакта
        "touch_speed": float(np.linalg.norm(vel[k - 1])) if k else None,
        "touch_ang_speed": float(np.linalg.norm(ang[k - 1])) if k else None,
        "ctrl_ms_mean": 1000.0 * ctrl_time / max(steps, 1),
    }
    out["timeout"] = not (out["success"] or out["crash"] or out["out_of_bounds"] or failure)
    return out
