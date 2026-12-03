"""Баллы KiselBench #001 (раздел 4 плана).

Балл испытания: провал — 0; успех — 0,7 + 0,1·мягкость + 0,1·точность + 0,1·экономия.
Балл уровня — среднее по его сценариям; KiselScore — 100 × Σ вес × балл уровня (веса в сумме 100,
поэтому делим на 100). Плюс уровень надёжности, бутстреп-интервал и парное сравнение решений.
"""
from __future__ import annotations

import numpy as np

from .scenarios import LEVELS

# шкалы качества
SOFT_SPEED = (0.3, 1.0)       # м/с: 1 при ≤0,3, 0 при 1,0 (порог крушения PyFlyt)
SOFT_ANG = (0.05, 0.35)       # рад/с: 1 при ≤0,05, 0 при 0,35
PREC = (0.25, 2.0)            # м: 1 при ≤0,25, 0 на краю площадки
ECO_FALLBACK = 0.65           # без опорного прогона: «как у эталона» — 65 % стартового топлива
RELIABLE = 0.8                # уровень надёжности: доля успехов на уровне и всех младших


def _lin(x: float | None, good: float, bad: float) -> float:
    if x is None:
        return 0.0
    return float(np.clip((bad - x) / (bad - good), 0.0, 1.0))


def trial_score(out: dict, ref: dict | None = None) -> dict:
    """Балл одного испытания. `ref` — опорные данные сценария: `fuel_left` лучшего эталона."""
    if not out.get("success"):
        return {"score": 0.0, "soft": 0.0, "prec": 0.0, "eco": 0.0}
    soft = 0.5 * (_lin(out.get("touch_speed"), *SOFT_SPEED) + _lin(out.get("touch_ang_speed"), *SOFT_ANG))
    prec = _lin(out.get("offset"), *PREC)
    ref_fuel = (ref or {}).get("fuel_left") or ECO_FALLBACK * out["fuel_start"]
    eco = float(min(1.0, out["fuel_left"] / ref_fuel)) if ref_fuel > 0 else 1.0
    return {"score": 0.7 + 0.1 * (soft + prec + eco), "soft": soft, "prec": prec, "eco": eco}


def level_table(rows: list[dict]) -> dict[int, dict]:
    """rows: {'level', 'key', 'score', 'success'} -> по уровням: n, успехов, средний балл."""
    out = {}
    for L in LEVELS:
        rs = [r for r in rows if r["level"] == L]
        if rs:
            out[L] = {"n": len(rs), "success": sum(bool(r["success"]) for r in rs),
                      "score": float(np.mean([r["score"] for r in rs]))}
    return out


def kisel_score(rows: list[dict]) -> float:
    """100 × Σ вес × балл уровня по присутствующим уровням (веса нормируются на них)."""
    t = level_table(rows)
    w = sum(LEVELS[L].weight for L in t)
    return 100.0 * sum(LEVELS[L].weight * t[L]["score"] for L in t) / w if w else 0.0


def reliability_level(rows: list[dict]) -> int:
    """Старший уровень, на котором и все младшие пройдены не меньше чем на 80 %."""
    t = level_table(rows)
    best = 0
    for L in sorted(LEVELS):
        if L not in t or t[L]["success"] / t[L]["n"] < RELIABLE:
            break
        best = L
    return best


def _resample(rows: list[dict], rng) -> list[dict]:
    """Бутстреп по сценариям с сохранением состава уровней (стратифицированно)."""
    out = []
    for L in LEVELS:
        rs = [r for r in rows if r["level"] == L]
        if rs:
            idx = rng.integers(0, len(rs), len(rs))
            out += [rs[i] for i in idx]
    return out


def bootstrap_ci(rows: list[dict], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = [kisel_score(_resample(rows, rng)) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_compare(a: list[dict], b: list[dict], n: int = 2000, seed: int = 0) -> dict:
    """Разница KiselScore A − B на общих сценариях и её 95 % интервал (парный бутстреп).
    «A лучше B» — только если интервал не накрывает ноль."""
    kb = {r["key"]: r for r in b}
    pairs = [(r, kb[r["key"]]) for r in a if r["key"] in kb]
    ra, rb = [p[0] for p in pairs], [p[1] for p in pairs]
    diff = kisel_score(ra) - kisel_score(rb)
    rng = np.random.default_rng(seed)
    by_level = {L: [i for i, p in enumerate(pairs) if p[0]["level"] == L] for L in LEVELS}
    vals = []
    for _ in range(n):
        idx = []
        for ids in by_level.values():
            if ids:
                idx += list(rng.choice(ids, len(ids)))
        vals.append(kisel_score([ra[i] for i in idx]) - kisel_score([rb[i] for i in idx]))
    lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
    verdict = "A лучше" if lo > 0 else "B лучше" if hi < 0 else "в пределах шума"
    return {"n": len(pairs), "diff": diff, "ci": (lo, hi), "verdict": verdict}
