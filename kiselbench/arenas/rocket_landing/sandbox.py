"""Песочница для контроллера: отдельный процесс, только наблюдение на входе и команды на выходе.

Изоляция (Linux, без root): своё пространство имён пользователя, файловой системы и сети —
сети нет, диски Windows (`/mnt`) и домашние папки закрыты пустыми tmpfs, контроллер видит только
копию своих `.py` и окружение Python. Внутри запрещён импорт симулятора (PyFlyt, PyBullet,
Gymnasium) и сетевых модулей. Лимиты: память, время инициализации, время одного шага и суммарное
время на эпизод. Нарушение — `ControllerFailure`: провал испытания, а не ошибка харнеса.

Если пространства имён недоступны, контроллер запускается без них (только запрет импортов и
лимиты) и в результатах это помечается `isolation: weak`.
"""
from __future__ import annotations

import os
import select
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .environment import ControllerFailure

INIT_TIMEOUT = 10.0          # с: запуск процесса и импорт контроллера
STEP_TIMEOUT = 0.05          # с: один вызов act (жёсткий предел)
EPISODE_BUDGET = 6.0         # с: суммарно на act за эпизод (1200 шагов × 5 мс)
MEMORY_LIMIT = 2 << 30       # байт

CHILD = r'''
import importlib.abc, importlib.util, os, resource, struct, sys, traceback
resource.setrlimit(resource.RLIMIT_AS, (int(sys.argv[2]), int(sys.argv[2])))
FORBIDDEN = {"pybullet", "pybullet_data", "PyFlyt", "gymnasium", "gym", "mujoco",
             "socket", "ssl", "urllib", "http", "requests", "ftplib", "smtplib"}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in FORBIDDEN:
            raise ImportError(f"модуль {name} недоступен контроллеру")
        return None
sys.meta_path.insert(0, Block())
import numpy as np
out = sys.stdout.buffer
inp = sys.stdin.buffer
def reply(tag, payload=b""):
    out.write(tag + struct.pack("<I", len(payload)) + payload); out.flush()
def read(n):
    b = b""
    while len(b) < n:
        c = inp.read(n - len(b))
        if not c:
            sys.exit(0)
        b += c
    return b
sys.path.insert(0, os.getcwd())
try:
    spec = importlib.util.spec_from_file_location("controller", sys.argv[1])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctrl = mod.Controller()
    reply(b"K")
except BaseException:
    reply(b"E", traceback.format_exc()[-2000:].encode()); sys.exit(1)
while True:
    cmd = read(1)
    try:
        if cmd == b"R":
            ctrl.reset(); reply(b"K")
        elif cmd == b"A":
            obs = np.frombuffer(read(240), dtype="<f8").copy()
            a = np.asarray(ctrl.act(obs), dtype="<f8").reshape(-1)
            if a.shape != (7,):
                reply(b"E", f"act вернул форму {a.shape}, нужна (7,)".encode()); continue
            reply(b"A", a.tobytes())
        else:
            sys.exit(0)
    except BaseException:
        reply(b"E", traceback.format_exc()[-2000:].encode())
'''

_ISOLATION: bool | None = None


def isolation_available() -> bool:
    """Работают ли пространства имён (проверяется один раз на процесс)."""
    global _ISOLATION
    if _ISOLATION is None:
        try:
            r = subprocess.run(["unshare", "--user", "--map-root-user", "--mount", "--net", "true"],
                               capture_output=True, timeout=10)
            _ISOLATION = r.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _ISOLATION = False
    return _ISOLATION


class SandboxController:
    """Обёртка с интерфейсом контроллера (`reset`, `act`) над процессом в песочнице."""

    def __init__(self, controller_path: str | Path, isolate: bool = True,
                 step_timeout: float = STEP_TIMEOUT, episode_budget: float = EPISODE_BUDGET):
        self.src = Path(controller_path).resolve()
        self.step_timeout = step_timeout
        self.episode_budget = episode_budget
        self.isolated = isolate and isolation_available()
        self.proc = None
        self.tmp = None
        self.spent = 0.0
        self._start()

    # --- процесс -------------------------------------------------------------------------------
    def _start(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="kb-sandbox-"))
        work = self.tmp / "work"
        work.mkdir()
        for f in self.src.parent.glob("*.py"):              # контроллер может быть в нескольких файлах
            shutil.copy2(f, work / f.name)
        (self.tmp / "child.py").write_text(CHILD, encoding="utf-8")
        py = Path(sys.executable)
        venv = Path(sys.prefix)
        if self.isolated:
            sb_venv = self.tmp / "venv"
            sb_venv.mkdir()
            script = (
                "set -e; mount -t tmpfs none /mnt; "
                f"mount --bind '{venv}' '{sb_venv}'; mount -t tmpfs none /home; "
                f"cd '{work}'; exec '{sb_venv}/bin/{py.name}' -I -B '{self.tmp}/child.py' "
                f"'{work}/{self.src.name}' {MEMORY_LIMIT}"
            )
            cmd = ["unshare", "--user", "--map-root-user", "--mount", "--net", "sh", "-c", script]
        else:
            cmd = [str(py), "-I", "-B", str(self.tmp / "child.py"), str(work / self.src.name), str(MEMORY_LIMIT)]
        env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, cwd=str(work), env=env)
        self._expect(b"K", INIT_TIMEOUT, "init")

    def _read(self, n: int, deadline: float) -> bytes:
        fd = self.proc.stdout.fileno()
        buf = b""
        import time
        while len(buf) < n:
            left = deadline - time.perf_counter()
            if left <= 0:
                raise TimeoutError
            r, _, _ = select.select([fd], [], [], left)
            if not r:
                raise TimeoutError
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                raise EOFError
            buf += chunk
        return buf

    def _expect(self, tag: bytes, timeout: float, what: str) -> bytes:
        import time
        deadline = time.perf_counter() + timeout
        try:
            head = self._read(5, deadline)
            body = self._read(struct.unpack("<I", head[1:5])[0], deadline)
        except TimeoutError:
            self.close()
            raise ControllerFailure("step_timeout" if what == "act" else f"{what}_timeout",
                                    f"нет ответа за {timeout:.3f} с")
        except EOFError:
            self.close()
            raise ControllerFailure("crashed", f"процесс контроллера завершился ({what})")
        if head[:1] == b"E":
            raise ControllerFailure("exception", body.decode(errors="replace"))
        if head[:1] != tag:
            raise ControllerFailure("protocol", f"ответ {head[:1]!r} вместо {tag!r}")
        return body

    def _send(self, data: bytes):
        try:
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            raise ControllerFailure("crashed", "процесс контроллера недоступен")

    # --- интерфейс контроллера -----------------------------------------------------------------
    def reset(self):
        self.spent = 0.0
        self._send(b"R")
        self._expect(b"K", INIT_TIMEOUT, "reset")

    def act(self, obs: np.ndarray) -> np.ndarray:
        import time
        t0 = time.perf_counter()
        self._send(b"A" + np.asarray(obs, dtype="<f8").tobytes())
        body = self._expect(b"A", self.step_timeout, "act")
        self.spent += time.perf_counter() - t0
        if self.spent > self.episode_budget:
            raise ControllerFailure("budget", f"суммарное время act {self.spent:.1f} с > {self.episode_budget} с")
        return np.frombuffer(body, dtype="<f8").copy()

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"Q")
                self.proc.stdin.flush()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.tmp:
            shutil.rmtree(self.tmp, ignore_errors=True)
            self.tmp = None

    def __del__(self):
        self.close()
