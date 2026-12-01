"""Запись полёта: всё, что нужно для оценки и для видео.

Одна запись — один эпизод: состояние на старте и после каждого шага агента (40 Гц), команды
контроллера и исход. Видео строится только по записи, поэтому оно всегда соответствует прогону.
Формат — JSON: колонки по именам, числа округлены до 5 знаков.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

AGENT_HZ = 40

# колонка -> срез наблюдения (30 чисел, см. раздел 1 плана)
OBS_COLUMNS = {
    "ang_vel": slice(0, 3),
    "quat": slice(3, 7),
    "vel_body": slice(7, 10),
    "pos": slice(10, 13),
    "finlets": slice(20, 24),
    "ignition": slice(24, 25),
    "fuel": slice(25, 26),
    "throttle": slice(26, 27),
    "gimbal": slice(27, 29),
    "pad": slice(29, 30),
}


@dataclass
class Telemetry:
    meta: dict = field(default_factory=dict)
    columns: dict = field(default_factory=lambda: {k: [] for k in [*OBS_COLUMNS, "action"]})
    outcome: dict = field(default_factory=dict)

    def record(self, obs: np.ndarray, action: np.ndarray | None) -> None:
        for name, sl in OBS_COLUMNS.items():
            self.columns[name].append(np.round(obs[sl], 5).tolist())
        self.columns["action"].append(
            np.round(action, 5).tolist() if action is not None else [0.0] * 7)

    @property
    def steps(self) -> int:
        return len(self.columns["pos"]) - 1

    def array(self, name: str) -> np.ndarray:
        return np.asarray(self.columns[name], dtype=float)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {"meta": self.meta, "outcome": self.outcome, "columns": self.columns}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Telemetry":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(meta=data["meta"], columns=data["columns"], outcome=data["outcome"])
