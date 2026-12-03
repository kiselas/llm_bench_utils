"""Прогон контроллера на наборе сценариев KiselBench #001 и сводка баллов.

    # открытые сценарии (по 2 на уровень, есть в репозитории)
    python -m kiselbench.arenas.rocket_landing.benchmark run --controller path/controller.py --suite open
    # генератор: сколько угодно сценариев уровня на открытых зёрнах
    python -m kiselbench.arenas.rocket_landing.benchmark gen --controller path/controller.py --level 3 --seeds 50
    # скрытый набор (только на машине организатора)
    python -m kiselbench.arenas.rocket_landing.benchmark run --controller path/controller.py --suite hidden \
        --out kiselbench/results/<модель>/attempt1
    # парное сравнение двух прогонов
    python -m kiselbench.arenas.rocket_landing.benchmark compare A/results.json B/results.json

Каждое испытание — свежий процесс контроллера в песочнице (`sandbox.py`).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

from .environment import run_episode
from .sandbox import SandboxController, isolation_available
from .scenarios import LEVELS, PUBLIC_SEEDS, VERSION, Scenario, hidden_suite, open_suite, sample
from .scoring import bootstrap_ci, kisel_score, level_table, paired_compare, reliability_level, trial_score


def _job(args) -> dict:
    sdict, controller, isolate, record_dir, ref = args
    s = Scenario.from_dict(sdict)
    ctrl = None
    try:
        ctrl = SandboxController(controller, isolate=isolate)
        tel, out = run_episode(s, ctrl, record=bool(record_dir))
    except Exception as e:  # noqa: BLE001  запуск контроллера не удался вовсе
        out = {"success": False, "crash": False, "out_of_bounds": False, "timeout": False,
               "controller_failure": getattr(e, "reason", "start_failed"), "failure_detail": str(e)[-500:],
               "fuel_start": s.fuel, "fuel_left": s.fuel}
        tel = None
    finally:
        if ctrl:
            ctrl.close()
    if record_dir and tel is not None:
        tel.save(Path(record_dir) / f"{s.key}.json")
    sc = trial_score(out, ref)
    return {"level": s.level, "seed": s.seed, "key": s.key, "success": bool(out.get("success")), **sc,
            "outcome": out,
            "isolation": "full" if (isolate and isolation_available()) else "weak"}


def evaluate(controller: str, scenarios: list[Scenario], refs: dict | None = None, workers: int | None = None,
             isolate: bool = True, record_dir: str | None = None) -> list[dict]:
    refs = refs or {}
    jobs = [(s.to_dict(), str(controller), isolate, record_dir, refs.get(s.key)) for s in scenarios]
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 2) - 2))
    with Pool(workers) as pool:
        return pool.map(_job, jobs, chunksize=1)


def summary(rows: list[dict], title: str = "") -> dict:
    t = level_table(rows)
    ks = kisel_score(rows)
    lo, hi = bootstrap_ci(rows) if len(rows) >= 6 else (ks, ks)
    out = {"title": title, "version": VERSION, "kisel_score": ks, "ci95": [lo, hi],
           "reliability_level": reliability_level(rows),
           "levels": {f"L{L}": v for L, v in t.items()},
           "failures": {}, "ctrl_ms_mean": None}
    for r in rows:
        o = r["outcome"]
        kind = ("success" if o.get("success") else o.get("controller_failure") or
                ("crash" if o.get("crash") else "out_of_bounds" if o.get("out_of_bounds") else "timeout"))
        out["failures"][kind] = out["failures"].get(kind, 0) + 1
    ms = [r["outcome"].get("ctrl_ms_mean") for r in rows if r["outcome"].get("ctrl_ms_mean")]
    out["ctrl_ms_mean"] = sum(ms) / len(ms) if ms else None
    return out


def print_summary(s: dict) -> None:
    print(f"\n{s['title']}  (бенч {s['version']})")
    print(f"KiselScore {s['kisel_score']:5.1f}   95 % [{s['ci95'][0]:.1f}; {s['ci95'][1]:.1f}]"
          f"   уровень надёжности L{s['reliability_level']}")
    for name, v in s["levels"].items():
        L = int(name[1:])
        print(f"  {name} {LEVELS[L].name:20s} вес {LEVELS[L].weight:4.0f}  посадок {v['success']:2d}/{v['n']:<2d}"
              f"  балл {v['score']:.3f}")
    print("  исходы:", ", ".join(f"{k} {v}" for k, v in sorted(s["failures"].items())))
    if s["ctrl_ms_mean"]:
        print(f"  время act: {s['ctrl_ms_mean']:.2f} мс в среднем (вместе с обменом с песочницей)")


def _save(out_dir: str | None, rows: list[dict], s: dict) -> None:
    if not out_dir:
        return
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    (p / "results.json").write_text(json.dumps({"summary": s, "rows": rows}, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    print(f"  результаты: {p / 'results.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="KiselBench #001: прогон контроллера")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "gen"):
        p = sub.add_parser(name)
        p.add_argument("--controller", required=True)
        p.add_argument("--workers", type=int)
        p.add_argument("--out")
        p.add_argument("--record", action="store_true", help="сохранить телеметрию для роликов")
        p.add_argument("--no-isolation", action="store_true", help="без пространств имён (отладка)")
        if name == "run":
            p.add_argument("--suite", choices=["open", "hidden"], default="open")
            p.add_argument("--levels", help="например 3,6")
        else:
            p.add_argument("--level", type=int, required=True)
            p.add_argument("--seeds", type=int, default=20)
            p.add_argument("--seed0", type=int, default=1000)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    args = ap.parse_args()

    if args.cmd == "compare":
        ra = json.loads(Path(args.a).read_text(encoding="utf-8"))["rows"]
        rb = json.loads(Path(args.b).read_text(encoding="utf-8"))["rows"]
        c = paired_compare(ra, rb)
        print(f"A − B = {c['diff']:+.1f} KiselScore на {c['n']} общих сценариях, 95 % [{c['ci'][0]:+.1f}; "
              f"{c['ci'][1]:+.1f}] — {c['verdict']}")
        return

    refs = {}
    if args.cmd == "run":
        if args.suite == "open":
            scen = open_suite()
        else:
            scen, refs = hidden_suite()
        if args.levels:
            keep = {int(x) for x in args.levels.split(",")}
            scen = [s for s in scen if s.level in keep]
        title = f"{args.controller} — набор {args.suite}"
    else:
        seeds = range(args.seed0, args.seed0 + args.seeds)
        if seeds.stop > PUBLIC_SEEDS.stop:
            raise SystemExit(f"открытые зёрна — до {PUBLIC_SEEDS.stop}")
        scen = [sample(args.level, s) for s in seeds]
        title = f"{args.controller} — генератор L{args.level}, зёрна {seeds.start}–{seeds.stop - 1}"
    isolate = not args.no_isolation
    if isolate and not isolation_available():
        print("внимание: пространства имён недоступны, песочница ослаблена (isolation: weak)")
    t0 = time.perf_counter()
    rows = evaluate(args.controller, scen, refs, args.workers, isolate,
                    str(Path(args.out) / "telemetry") if (args.record and args.out) else None)
    s = summary(rows, title)
    s["wall_seconds"] = round(time.perf_counter() - t0, 1)
    print_summary(s)
    print(f"  {len(rows)} испытаний за {s['wall_seconds']} с")
    _save(args.out, rows, s)


if __name__ == "__main__":
    main()
