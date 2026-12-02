"""Калибровка сложности: эталон по каждому фактору на нескольких уровнях."""
import json
import sys
from multiprocessing import Pool

import numpy as np

from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scen import Scenario, run  # noqa: E402

CTRL = str(HERE.parents[2] / "baseline" / "controller.py")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12


def start(seed, off=15.0, tilt=0.2, v=3.0, vz=0.0, w=0.0, z=(400, 450)):
    r = np.random.default_rng(seed)
    a = r.uniform(0, 2 * np.pi)
    d = off * np.sqrt(r.uniform(0, 1))
    return dict(pos=(d * np.cos(a), d * np.sin(a), r.uniform(*z)),
                orn=tuple(r.uniform(-tilt, tilt, 2)) + (r.uniform(-np.pi, np.pi),),
                lin_vel=tuple(r.uniform(-v, v, 2)) + (vz + r.uniform(-v, v),),
                ang_vel=tuple(r.uniform(-w, w, 3)))


def S(seed, base=None, **kw):
    b = start(seed, **(base or {}))
    b.update(kw)
    return Scenario(seed=seed, **b)


CASES = {
    # старт
    "easy": lambda s: Scenario(seed=s),
    "off30": lambda s: S(s, dict(off=30, tilt=0.0, v=0)),
    "off50": lambda s: S(s, dict(off=50, tilt=0.0, v=0)),
    "off70": lambda s: S(s, dict(off=70, tilt=0.0, v=0)),
    "tilt0.4": lambda s: S(s, dict(off=0, tilt=0.4, v=0)),
    "tilt0.7": lambda s: S(s, dict(off=0, tilt=0.7, v=0)),
    "vlat8": lambda s: S(s, dict(off=10, tilt=0.1, v=8)),
    "vlat15": lambda s: S(s, dict(off=10, tilt=0.1, v=15)),
    "vz-100": lambda s: S(s, dict(off=10, tilt=0.1, v=3, vz=-100)),
    "vz-130": lambda s: S(s, dict(off=10, tilt=0.1, v=3, vz=-130)),
    "spin0.5": lambda s: S(s, dict(off=10, tilt=0.1, v=3, w=0.5)),
    "spin1.0": lambda s: S(s, dict(off=10, tilt=0.1, v=3, w=1.0)),
    # ветер (средний + порывы половиной)
    "wind5": lambda s: S(s, wind=5, gust=2.5, wind_dir=s * 1.3),
    "wind10": lambda s: S(s, wind=10, gust=5, wind_dir=s * 1.3),
    "wind15": lambda s: S(s, wind=15, gust=7.5, wind_dir=s * 1.3),
    "wind20": lambda s: S(s, wind=20, gust=10, wind_dir=s * 1.3),
    # тяга
    "thr0.85": lambda s: S(s, thrust_k=0.85),
    "thr0.92": lambda s: S(s, thrust_k=0.92),
    "thr1.10": lambda s: S(s, thrust_k=1.10),
    "thr1.20": lambda s: S(s, thrust_k=1.20),
    "tnoise0.04": lambda s: S(s, thrust_noise=0.04),
    "tnoise0.08": lambda s: S(s, thrust_noise=0.08),
    # топливо
    "fuel0.035": lambda s: S(s, fuel=0.035),
    "fuel0.025": lambda s: S(s, fuel=0.025),
    "fuel0.018": lambda s: S(s, fuel=0.018),
    # датчики и запаздывание
    "obsn1": lambda s: S(s, obs_noise=1),
    "obsn3": lambda s: S(s, obs_noise=3),
    "obsn6": lambda s: S(s, obs_noise=6),
    "odelay2": lambda s: S(s, obs_delay=2),
    "odelay4": lambda s: S(s, obs_delay=4),
    "adelay2": lambda s: S(s, act_delay=2),
    "adelay4": lambda s: S(s, act_delay=4),
    # отказ двигателя на 0,5 и 1,0 с где-то в торможении
    "eout0.5": lambda s: S(s, engine_out=(8.0 + (s % 5) * 0.3, 0.5)),
    "eout1.0": lambda s: S(s, engine_out=(8.0 + (s % 5) * 0.3, 1.0)),
}
ORACLE = {"thr0.85", "thr0.92", "thr1.10", "thr1.20"}


def job(args):
    name, seed, oracle = args
    try:
        r = run(CASES[name](seed), CTRL, oracle=oracle)
    except Exception as e:  # noqa: BLE001
        r = dict(success=False, crash=False, out=False, error=repr(e)[:120])
    return name, oracle, seed, r


if __name__ == "__main__":
    sel = sys.argv[2].split(",") if len(sys.argv) > 2 else list(CASES)
    jobs = [(n, s, False) for n in sel for s in range(N)]
    jobs += [(n, s, True) for n in sel if n in ORACLE for s in range(N)]
    with Pool(14) as p:
        res = p.map(job, jobs, chunksize=1)
    table = {}
    for name, oracle, seed, r in res:
        key = name + (" [оракул]" if oracle else "")
        table.setdefault(key, []).append(r)
    out = {}
    for key, rs in table.items():
        ok = [r for r in rs if r.get("success")]
        out[key] = dict(
            ok=len(ok), n=len(rs),
            crash=sum(r.get("crash", False) for r in rs), out=sum(r.get("out", False) for r in rs),
            timeout=sum(not r.get("success") and not r.get("crash") and not r.get("out") for r in rs),
            fuel=round(float(np.mean([r["fuel"] for r in ok])), 4) if ok else None,
            t=round(float(np.mean([r["steps"] for r in ok])) / 40, 1) if ok else None,
            off=round(float(np.mean([r["offset"] for r in ok])), 2) if ok else None,
            err=next((r["error"] for r in rs if "error" in r), None))
        e = out[key]
        print(f"{key:22s} {e['ok']:2d}/{e['n']}  crash {e['crash']:2d} out {e['out']:2d} timeout {e['timeout']:2d}"
              f"  fuel {e['fuel']}  t {e['t']}  off {e['off']}" + (f"  ERR {e['err']}" if e["err"] else ""))
    json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else str(HERE / "sweep.json"), "w"), ensure_ascii=False, indent=1)
