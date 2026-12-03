"""Тесты харнеса KiselBench #001 (stdlib unittest, запуск в WSL из корня репозитория):

    ~/kiselbench-venv/bin/python -m unittest kiselbench.tests.test_rocket_landing -v
"""
from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np

from kiselbench.arenas.rocket_landing import scenarios as sc
from kiselbench.arenas.rocket_landing.environment import run_episode
from kiselbench.arenas.rocket_landing.episode import load_controller
from kiselbench.arenas.rocket_landing.sandbox import SandboxController, isolation_available
from kiselbench.arenas.rocket_landing.scoring import (kisel_score, paired_compare, reliability_level,
                                                      trial_score)

REPO = Path(__file__).resolve().parents[2]
BASELINE = REPO / "kiselbench" / "baseline" / "controller.py"


def _ok(**kw):
    o = dict(success=True, touch_speed=0.3, touch_ang_speed=0.05, offset=0.25, fuel_left=0.03, fuel_start=0.05)
    o.update(kw)
    return o


class Scenarios(unittest.TestCase):
    def test_deterministic_and_distinct(self):
        a, b = sc.sample(3, 7), sc.sample(3, 7)
        self.assertEqual(a.to_dict(), b.to_dict())
        self.assertNotEqual(sc.sample(3, 7).to_dict(), sc.sample(3, 8).to_dict())
        self.assertNotEqual(sc.sample(2, 7).sim_seed, sc.sample(3, 7).sim_seed)   # уровни не пересекаются

    def test_ranges(self):
        for s in range(50):
            l3, l6 = sc.sample(3, s), sc.sample(6, s)
            self.assertTrue(4 <= l3.wind <= 10)
            self.assertTrue(4 <= l6.wind <= 8 and 0.03 <= l6.fuel <= 0.035 and l6.obs_delay == 2)
            self.assertTrue(0.3 <= sc.sample(5, s).ignition_delay <= 0.8)
            self.assertLessEqual(np.hypot(*sc.sample(1, s).pos[:2]), 15.0 + 1e-9)

    def test_open_suite_and_weights(self):
        self.assertEqual(len(sc.open_suite()), 2 * len(sc.LEVELS))
        self.assertEqual(sum(L.weight for L in sc.LEVELS.values()), 100)

    def test_hidden_seeds_outside_public_range(self):
        p = sc.hidden_path()
        if not p.exists():
            self.skipTest("скрытого набора нет на этой машине")
        scen, _ = sc.hidden_suite()
        self.assertTrue(all(s.seed >= sc.PUBLIC_SEEDS.stop for s in scen))


class Scoring(unittest.TestCase):
    def test_trial_score(self):
        self.assertEqual(trial_score(dict(success=False))["score"], 0.0)
        self.assertAlmostEqual(trial_score(_ok(), {"fuel_left": 0.03})["score"], 1.0)
        bad = trial_score(_ok(touch_speed=1.0, touch_ang_speed=0.35, offset=2.0), {"fuel_left": 0.06})
        self.assertAlmostEqual(bad["score"], 0.7 + 0.1 * 0.5)          # мягкость и точность — 0, экономия — 0,5

    def test_kisel_score_and_reliability(self):
        rows = [dict(level=L, key=f"L{L}-{i}", score=1.0 if L <= 3 else 0.0, success=L <= 3)
                for L in sc.LEVELS for i in range(4)]
        self.assertAlmostEqual(kisel_score(rows), 35.0)                 # веса L1–L3: 5 + 10 + 20
        self.assertEqual(reliability_level(rows), 3)

    def test_paired_compare_identical_is_noise(self):
        rows = [dict(level=L, key=f"L{L}-{i}", score=float(i % 2), success=bool(i % 2))
                for L in sc.LEVELS for i in range(6)]
        c = paired_compare(rows, rows)
        self.assertEqual(c["verdict"], "в пределах шума")
        self.assertAlmostEqual(c["diff"], 0.0)


class Episodes(unittest.TestCase):
    def test_reproducible(self):
        s = sc.sample(4, 3)
        o1 = run_episode(s, load_controller(BASELINE))[1]
        o2 = run_episode(s, load_controller(BASELINE))[1]
        for k in ("success", "steps", "fuel_left", "offset", "touch_speed"):
            self.assertEqual(o1[k], o2[k], k)

    def test_sandbox_matches_inprocess(self):
        s = sc.sample(1, 5)
        o1 = run_episode(s, load_controller(BASELINE))[1]
        c = SandboxController(BASELINE)
        try:
            o2 = run_episode(s, c)[1]
        finally:
            c.close()
        self.assertEqual((o1["success"], o1["steps"], o1["fuel_left"]), (o2["success"], o2["steps"], o2["fuel_left"]))


class Sandbox(unittest.TestCase):
    def _run(self, body: str) -> dict:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "controller.py"
            p.write_text(textwrap.dedent(body), encoding="utf-8")
            try:
                c = SandboxController(p)
            except Exception as e:  # noqa: BLE001
                return {"controller_failure": getattr(e, "reason", "start"), "failure_detail": str(e)}
            try:
                return run_episode(sc.sample(1, 0), c)[1]
            finally:
                c.close()

    def test_timeout(self):
        o = self._run("""
            import time, numpy as np
            class Controller:
                def reset(self): pass
                def act(self, obs): time.sleep(0.3); return np.zeros(7)
        """)
        self.assertEqual(o["controller_failure"], "step_timeout")

    def test_exception_and_bad_shape(self):
        o = self._run("""
            class Controller:
                def reset(self): pass
                def act(self, obs): raise ValueError("x")
        """)
        self.assertEqual(o["controller_failure"], "exception")
        o = self._run("""
            import numpy as np
            class Controller:
                def reset(self): pass
                def act(self, obs): return np.zeros(3)
        """)
        self.assertEqual(o["controller_failure"], "exception")

    def test_forbidden_import(self):
        o = self._run("""
            import pybullet
            class Controller:
                def reset(self): pass
                def act(self, obs): return [0] * 7
        """)
        self.assertIn(o["controller_failure"], ("exception", "init_timeout", "crashed"))
        self.assertIn("недоступен", o.get("failure_detail") or "")

    def test_isolation_hides_host_files(self):
        if not isolation_available():
            self.skipTest("пространства имён недоступны")
        o = self._run("""
            import os
            SEEN = os.path.exists("/mnt/c") and bool(os.listdir("/mnt/c"))
            class Controller:
                def reset(self): pass
                def act(self, obs):
                    if SEEN:
                        raise RuntimeError("видно /mnt/c")
                    return [0.0] * 7
        """)
        self.assertNotEqual(o.get("controller_failure"), "exception", o.get("failure_detail"))


if __name__ == "__main__":
    unittest.main()
