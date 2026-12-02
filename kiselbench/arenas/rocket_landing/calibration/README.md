# Калибровка сложности KiselBench #001

Прототипы адаптера сценариев и прогоны эталона, по которым составлены уровни раздела 3 плана
([`../../../001-rocket-landing.md`](../../../001-rocket-landing.md)). Перейдут в `scenarios.py` и
`environment.py` харнеса.

- `scen.py` — сценарий и адаптер: старт, ветер с порывами (штатное поле ветра PyFlyt), тяга и шум
  двигателя, топливо, шум и задержка датчиков, задержка команд, отказ включения двигателя.
- `sweep.py` — эталон по каждому фактору на нескольких уровнях (`python sweep.py 12`).
- `levels.py` — черновые уровни L1–L6 для эталона и наивного якоря (`python levels.py 20`).
- `naive.py` — наивный якорь: торможение и вертикаль без наведения на площадку.

Контроллеры для сравнения передаются как `имя=путь`: `levels.py 20 strong=kiselbench/private/strong/controller.py --levels 3,6 --seed0 100`.

Запуск в WSL из любой папки: `~/kiselbench-venv/bin/python kiselbench/arenas/rocket_landing/calibration/levels.py 20`.
