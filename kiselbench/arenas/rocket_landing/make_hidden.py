"""Скрытый набор версии бенча (запускает организатор; результат — вне репозитория).

Для каждого уровня берутся случайные зёрна вне открытого диапазона. Для уровней с отбором
(L1–L5) сценарий остаётся, только если его сажает хотя бы один опорный контроллер — каждый
засчитываемый сценарий доказанно решаем. L6 — передний край, без отбора. Для экономии топлива
сохраняется остаток лучшего эталона на сценарии (для L6 без посадки — медиана эталона по уровню).

    python -m kiselbench.arenas.rocket_landing.make_hidden --per-level 10 \
        --ref baseline=kiselbench/baseline/controller.py --ref strong=kiselbench/private/strong/controller.py
"""
from __future__ import annotations

import argparse
import json
import secrets
from datetime import datetime, timezone

import numpy as np

from .benchmark import evaluate
from .scenarios import LEVELS, PUBLIC_SEEDS, VERSION, hidden_path, sample


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-level", type=int, default=10)
    ap.add_argument("--ref", action="append", required=True, help="имя=путь опорного контроллера")
    ap.add_argument("--oversample", type=float, default=2.0, help="кандидатов на уровень, во сколько раз больше")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    refs = dict(r.split("=", 1) for r in args.ref)
    items, stats = [], {}
    for L in LEVELS:
        want = args.per_level
        n_cand = int(want * args.oversample) + 4
        seeds = [PUBLIC_SEEDS.stop + secrets.randbelow(2**31 - PUBLIC_SEEDS.stop) for _ in range(n_cand)]
        scen = [sample(L, s) for s in seeds]
        res = {name: {r["key"]: r for r in evaluate(path, scen, workers=args.workers)} for name, path in refs.items()}
        kept = []
        for s in scen:
            ok = {n: res[n][s.key]["outcome"] for n in refs if res[n][s.key]["success"]}
            if LEVELS[L].verified and not ok:
                continue
            ref = {"fuel_left": max(o["fuel_left"] for o in ok.values()), "by": sorted(ok)} if ok else {}
            kept.append({"level": L, "seed": s.seed, "ref": ref})
            if len(kept) == want:
                break
        if not LEVELS[L].verified:
            fuels = [it["ref"]["fuel_left"] for it in kept if it["ref"]]
            med = float(np.median(fuels)) if fuels else None
            for it in kept:
                if not it["ref"] and med:
                    it["ref"] = {"fuel_left": med, "by": ["median"]}
        solved = {n: sum(res[n][s.key]["success"] for s in scen) for n in refs}
        stats[f"L{L}"] = {"candidates": len(scen), "kept": len(kept), "solved_by": solved}
        print(f"L{L}: кандидатов {len(scen)}, решают {solved}, в наборе {len(kept)}")
        if len(kept) < want:
            print(f"  внимание: L{L} — только {len(kept)} доказанно решаемых, увеличьте --oversample")
        items += kept
    out = {"version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "references": sorted(refs), "stats": stats, "items": items}
    p = hidden_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"скрытый набор: {p} ({len(items)} сценариев)")


if __name__ == "__main__":
    main()
