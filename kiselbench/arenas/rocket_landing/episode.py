"""Один эпизод посадки с записью телеметрии.

Пока без песочницы: контроллер работает в том же процессе. Песочница с ограничением времени на шаг —
отдельный слой харнеса (`runner/sandbox.py`), сюда она подключится вместо прямого вызова `act`.

    python -m kiselbench.arenas.rocket_landing.episode --controller kiselbench/baseline/controller.py \
        --seed 0 --out kiselbench/results/demo/easy.json
"""
from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import gymnasium as gym
import PyFlyt.gym_envs  # noqa: F401  регистрирует среды PyFlyt

from .telemetry import AGENT_HZ, Telemetry

ENV_ID = "PyFlyt/Rocket-Landing-v4"


def load_controller(path: str | Path):
    spec = importlib.util.spec_from_file_location("kiselbench_controller", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Controller()


def run_episode(controller, seed: int, options: dict | None = None, label: str = "") -> Telemetry:
    env = gym.make(ENV_ID)
    obs, info = env.reset(seed=seed, options={} if options is None else options)
    controller.reset()
    tel = Telemetry(meta={"env": ENV_ID, "seed": seed, "options": options or {}, "label": label,
                          "agent_hz": AGENT_HZ})
    tel.record(obs, None)
    started = time.perf_counter()
    term = trunc = False
    while not (term or trunc):
        action = np.asarray(controller.act(obs.copy()), dtype=np.float64)
        obs, reward, term, trunc, info = env.step(action)
        tel.record(obs, action)
    env.close()
    flags = {k: bool(v) for k, v in info.items() if isinstance(v, (bool, np.bool_)) and v}
    tel.outcome = {
        "success": bool(info.get("env_complete", False)),
        "flags": flags,
        "steps": tel.steps,
        "seconds": tel.steps / AGENT_HZ,
        "final_pos": tel.columns["pos"][-1],
        "fuel_left": tel.columns["fuel"][-1][0],
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    return tel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--controller", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    tel = run_episode(load_controller(args.controller), seed=args.seed)
    print(tel.outcome)
    if args.out:
        tel.save(args.out)


if __name__ == "__main__":
    main()
