"""Черновые уровни: эталон и наивный якорь на 20 зёрнах каждого уровня."""
import sys
from multiprocessing import Pool

import numpy as np

from pathlib import Path
SP = str(Path(__file__).resolve().parent)
sys.path.insert(0, SP)
from scen import Scenario, run  # noqa: E402

CTRLS = {"baseline": str(Path(SP).parents[2] / "baseline" / "controller.py"),
         "naive": SP + "/naive.py"}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20


def level(L, seed):
    r = np.random.default_rng(1000 * L + seed)
    u = lambda a, b: float(r.uniform(a, b))  # noqa: E731

    def start(off, tilt, v, vz, w):
        a = u(0, 2 * np.pi)
        d = off * np.sqrt(u(0, 1))
        return dict(pos=(d * np.cos(a), d * np.sin(a), u(400, 450)),
                    orn=(u(-tilt, tilt), u(-tilt, tilt), u(-np.pi, np.pi)),
                    lin_vel=(u(-v, v), u(-v, v), u(vz, 0)),
                    ang_vel=(u(-w, w), u(-w, w), u(-w / 2, w / 2)))
    if L == 1:
        return Scenario(seed=seed, **start(15, 0.2, 2, 0, 0))
    if L == 2:
        return Scenario(seed=seed, **start(30, 0.5, 4, -110, 0.3))
    if L == 3:
        wv = u(4, 10)        # от 10,6 м/с даже сильный эталон не держит висение (калибровка 2026-12-02)
        return Scenario(seed=seed, wind=wv, gust=wv * u(0.3, 0.5), wind_dir=u(0, 2 * np.pi), **start(20, 0.3, 3, -50, 0.2))
    if L == 4:
        return Scenario(seed=seed, thrust_k=u(0.85, 1.15), thrust_noise=u(0.01, 0.05), fuel=u(0.025, 0.04),
                        obs_noise=u(1, 2), wind=u(0, 5), gust=u(0, 2), wind_dir=u(0, 6.28), **start(20, 0.3, 3, -50, 0.2))
    if L == 5:
        return Scenario(seed=seed, obs_delay=int(r.integers(1, 3)), act_delay=int(r.integers(0, 2)),
                        obs_noise=u(2, 4), ignition_delay=u(0.3, 0.8), **start(20, 0.3, 3, -50, 0.2))
        # прежний отказ в случайный момент 6–12 с попадал на последние метры — заведомо нерешаемо
    if L == 6:
        wv = u(4, 8)         # ветер решает: 6–11 м/с — 4/20 у сильного эталона, 4–8 — 10/20
        return Scenario(seed=seed, wind=wv, gust=wv * 0.5, wind_dir=u(0, 6.28), thrust_k=u(0.85, 1.15),
                        fuel=u(0.03, 0.035), obs_delay=2, obs_noise=u(2, 3), **start(35, 0.5, 6, -110, 0.4))
        # сужено 2026-12-02: смещение 60 м, бок 10 м/с, ветер до 15 и топливо 2–3 % не сходились по Δv



def job(a):
    name, path, L, s = a
    try:
        return name, L, s, run(level(L, s), path)
    except Exception as e:  # noqa: BLE001
        return name, L, s, dict(success=False, crash=False, out=False, error=repr(e)[:100])


def parse_args(argv):
    """levels.py N [имя=путь ...] [--levels 1,3,6] [--seed0 K]
    Без контроллеров — эталон и наивный якорь. Зёрна калибровки: seed0..seed0+N-1."""
    n = int(argv[0]) if argv and argv[0].isdigit() else 20
    ctrls, levels, seed0 = {}, list(range(1, 7)), 0
    rest = argv[1:] if argv and argv[0].isdigit() else argv
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == "--levels":
            levels = [int(x) for x in rest[i + 1].split(",")]
            i += 2
            continue
        if a == "--seed0":
            seed0 = int(rest[i + 1])
            i += 2
            continue
        name, path = a.split("=", 1)
        ctrls[name] = path
        i += 1
    return n, (ctrls or CTRLS), levels, seed0


if __name__ == "__main__":
    N, ctrls, levels, seed0 = parse_args(sys.argv[1:])
    jobs = [(n, p, L, s) for n, p in ctrls.items() for L in levels for s in range(seed0, seed0 + N)]
    with Pool(14) as pool:
        res = pool.map(job, jobs, chunksize=1)
    for n in ctrls:
        for L in levels:
            rs = [r for nn, LL, s, r in res if nn == n and LL == L]
            ok = [r for r in rs if r["success"]]
            cr = sum(r.get("crash", False) for r in rs)
            out = sum(r.get("out", False) for r in rs)
            err = next((r["error"] for r in rs if "error" in r), "")
            fails = [s for nn, LL, s, r in res if nn == n and LL == L and not r["success"]]
            extra = ""
            if ok:
                extra = (f"  t {np.mean([r['steps'] for r in ok]) / 40:4.1f}  fuel {np.mean([r['fuel'] for r in ok]):.4f}"
                         f"  off {np.mean([r['offset'] for r in ok]):.2f}  vtouch {np.mean([r['touch_speed'] for r in ok]):.2f}")
            print(f"{n:9s} L{L}: {len(ok):2d}/{len(rs)}  crash {cr:2d}  out {out:2d}  timeout {len(rs)-len(ok)-cr-out:2d}"
                  f"{extra}  fail seeds {fails} {err}")
