#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""llm_speed.py - замер скорости генерации агентских CLI (Claude Code, Codex, OpenCode, любой другой).

Python 3.8+, только стандартная библиотека. Примеры:
    python llm_speed.py claude   --model opus --label "офис, wi-fi"
    python llm_speed.py opencode --model anthropic/claude-opus-5-5
    python llm_speed.py codex    --model gpt-5
    python llm_speed.py custom   --model my-model -- mytool run --model {model} {prompt}
Всё после "--" для claude/codex/opencode дописывается к команде (например: -- --effort low).
Методика - README.md рядом.
"""
import argparse
import csv
import datetime
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

PROMPT_S = "Ответь одним словом: готово. Инструменты не вызывай."
PROMPT_L = (
    "Напиши связный текст на русском языке объёмом примерно 1500 слов о том, как устроена работа "
    "городской библиотеки: фонды, каталог, выдача книг, читальный зал, работа с читателями, оцифровка. "
    "Только обычная проза абзацами, без списков, таблиц и кода. Инструменты не вызывай, файлы не читай "
    "и не создавай, уточняющих вопросов не задавай."
)
MIN_GEN_S = 10  # если длинный ответ шёл меньше стольких секунд, точность замера ниже
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LOG = os.path.join(HERE, "results", "speed_log.csv")
FIELDS = ["ts_local", "device", "os", "tool", "tool_version", "model", "label", "pairs_ok",
          "tok_s_2pt", "tok_s_2pt_min", "tok_s_2pt_max", "tok_s_stream", "ttft_s", "chars_s_2pt",
          "tokens_L", "reasoning_L", "wall_S", "wall_L"]
AUTH_HINTS = {
    "claude": "войди в CLI: claude auth login (проверка: claude auth status)",
    "codex": "войди в CLI: codex login",
    "opencode": "проверь провайдера: opencode auth list",
}


# ---------- общее для всех замеров ----------

def fmt(value, digits=1):
    # type: (Optional[float], int) -> str
    return "-" if value is None else ("%." + str(digits) + "f") % value


def median(values):
    # type: (List[Optional[float]]) -> Optional[float]
    clean = [v for v in values if v is not None]
    return statistics.median(clean) if clean else None


def append_log(path, row):
    # type: (str, Dict[str, Any]) -> None
    """Дописывает строку в CSV-журнал; новый файл получает заголовок и BOM, чтобы Excel понял UTF-8."""
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        os.makedirs(folder)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8-sig" if new_file else "utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def base_row(device, tool, version, model, label):
    # type: (str, str, str, str, str) -> Dict[str, Any]
    return dict(ts_local=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), device=device or platform.node(),
                os="%s %s" % (platform.system(), platform.release()), tool=tool, tool_version=version,
                model=model, label=label)


def utf8_stdout():
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure:
        reconfigure(encoding="utf-8", errors="replace")


# ---------- запуск инструмента ----------

def command(tool, model, prompt, extra):
    # type: (str, str, str, List[str]) -> List[str]
    if tool == "claude":
        cmd = ["claude", "-p", prompt, "--output-format", "stream-json", "--verbose",
               "--include-partial-messages"]
        return cmd + (["--model", model] if model else []) + extra
    if tool == "codex":
        cmd = ["codex", "exec", "--json", "--skip-git-repo-check"]
        return cmd + (["-m", model] if model else []) + extra + [prompt]
    if tool == "opencode":
        cmd = ["opencode", "run", "--format", "json"]
        return cmd + (["-m", model] if model else []) + extra + [prompt]
    return [a.replace("{prompt}", prompt).replace("{model}", model or "") for a in extra]


def new_result(model):
    # type: (str) -> Dict[str, Any]
    return dict(tokens=None, reasoning=None, chars=0, init=None, first=None, last=None, ttft=None, gen=None,
                wall=None, model=model, session=None, turns=None, error=None)


def parse_claude(ev, now, r):
    # type: (Dict[str, Any], float, Dict[str, Any]) -> None
    kind = ev.get("type")
    if kind == "system" and ev.get("subtype") == "init":
        r["init"] = now
    elif kind == "stream_event":
        inner = ev.get("event") or {}
        if inner.get("type") == "content_block_delta":
            if r["first"] is None:
                r["first"] = now
            r["last"] = now
            r["chars"] += len((inner.get("delta") or {}).get("text", ""))
    elif kind == "result":
        usage = ev.get("usage") or {}
        r["tokens"] = usage.get("output_tokens")  # уже включает размышления
        r["reasoning"] = (usage.get("output_tokens_details") or {}).get("thinking_tokens")
        r["turns"] = ev.get("num_turns")
        if ev.get("is_error"):
            r["error"] = str(ev.get("result"))[:200]
        per_model = ev.get("modelUsage") or {}
        if per_model:
            r["model"] = max(per_model, key=lambda m: per_model[m].get("outputTokens", 0))


def parse_codex(ev, now, r):
    # type: (Dict[str, Any], float, Dict[str, Any]) -> None
    kind = ev.get("type", "")
    item = ev.get("item") or {}
    if kind == "item.completed" and item.get("type") == "agent_message":
        r["chars"] += len(item.get("text", ""))
    elif kind == "turn.completed":
        usage = ev.get("usage") or {}
        r["tokens"] = (r["tokens"] or 0) + usage.get("output_tokens", 0)  # включает размышления
        if "reasoning_output_tokens" in usage:
            r["reasoning"] = (r["reasoning"] or 0) + usage["reasoning_output_tokens"]
        r["turns"] = (r["turns"] or 0) + 1
    elif kind in ("turn.failed", "error"):
        r["error"] = json.dumps(ev, ensure_ascii=False)[:200]


def parse_opencode(ev, now, r):
    # type: (Dict[str, Any], float, Dict[str, Any]) -> None
    r["session"] = ev.get("sessionID") or r["session"]
    if ev.get("type") == "text":
        r["chars"] += len((ev.get("part") or {}).get("text", ""))
    elif ev.get("type") == "error":
        r["error"] = json.dumps(ev, ensure_ascii=False)[:200]


def apply_opencode_export(r, data):
    # type: (Dict[str, Any], Dict[str, Any]) -> None
    """Токены и времена из `opencode session export`: в поток run --format json они не попадают."""
    tokens = reasoning = turns = 0
    gen = 0.0
    for msg in data.get("messages", []):
        if msg.get("type") != "assistant":
            continue
        turns += 1
        tk, tm, model = msg.get("tokens") or {}, msg.get("time") or {}, msg.get("model") or {}
        tokens += tk.get("output", 0)
        reasoning += tk.get("reasoning", 0)  # у OpenCode размышления считаются отдельно от output
        if tm.get("firstToken") and tm.get("completed"):
            gen += (tm["completed"] - tm["firstToken"]) / 1000.0
            if r["ttft"] is None and tm.get("created"):
                r["ttft"] = (tm["firstToken"] - tm["created"]) / 1000.0
        if model.get("id"):
            r["model"] = "%s/%s" % (model.get("providerID", "?"), model["id"])
    r["tokens"], r["reasoning"], r["turns"], r["gen"] = tokens + reasoning, reasoning, turns, gen or None


def opencode_usage(r, cwd):
    # type: (Dict[str, Any], str) -> None
    if not r["session"]:
        r["error"] = r["error"] or "нет sessionID в выводе opencode"
        return
    out = subprocess.run([shutil.which("opencode") or "opencode", "session", "export", r["session"]], cwd=cwd,
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         timeout=120).stdout
    apply_opencode_export(r, json.loads(out.decode("utf-8", "replace")))


PARSERS = {"claude": parse_claude, "codex": parse_codex, "opencode": parse_opencode}


def run_once(tool, model, prompt, extra, cwd, timeout):
    # type: (str, str, str, List[str], str, int) -> Dict[str, Any]
    cmd = command(tool, model, prompt, extra)
    exe = shutil.which(cmd[0])
    if not exe:
        sys.exit("Не найдена команда: %s" % cmd[0])
    cmd[0] = exe
    r = new_result(model)
    with tempfile.TemporaryFile() as err:
        start = time.perf_counter()
        proc = subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
        killer = threading.Timer(timeout, proc.kill)
        killer.start()
        try:
            for raw in proc.stdout or []:
                now = time.perf_counter() - start
                line = raw.decode("utf-8", "replace")
                if tool == "custom":
                    r["chars"] += len(line)
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    PARSERS[tool](event, now, r)
            proc.wait()
        finally:
            killer.cancel()
        r["wall"] = time.perf_counter() - start
        if proc.returncode != 0 and not r["error"]:
            err.seek(0)
            r["error"] = "код %s: %s" % (proc.returncode, err.read().decode("utf-8", "replace").strip()[-200:])
    if tool == "claude" and r["first"] is not None:
        r["gen"] = (r["last"] - r["first"]) or None
        r["ttft"] = r["first"] - (r["init"] or 0.0)
    if tool == "opencode" and not r["error"]:
        opencode_usage(r, cwd)
    return r


def explain(error, tool):
    # type: (str, str) -> str
    low = error.lower()
    if any(word in low for word in ("authenticat", "login", "unauthorized", "401", "api key")):
        return "%s\nПохоже на проблему входа: %s" % (error, AUTH_HINTS.get(tool, "войди в инструмент"))
    return error


def pair_stats(s, l):
    # type: (Dict[str, Any], Dict[str, Any]) -> Dict[str, Any]
    """Пара короткий+длинный: скорость по двум точкам, по потоку и пометка о надёжности."""
    note = ""
    if s["error"] or l["error"]:
        note = "ОШИБКА: %s" % (s["error"] or l["error"])
    elif l["wall"] - s["wall"] < 5:
        note = "ПРОПУСК: длинный ответ почти не длиннее короткого"
    else:
        if l["wall"] - s["wall"] < MIN_GEN_S:
            note = "длинный ответ шёл меньше %d с, точность ниже" % MIN_GEN_S
        if (l["turns"] or 1) > 1:
            note = (note + "; " if note else "") + "больше одного хода (вызывались инструменты?)"
    ok = not note.startswith(("ОШИБКА", "ПРОПУСК"))
    dt = l["wall"] - s["wall"]
    has_tokens = l["tokens"] is not None and s["tokens"] is not None
    return dict(
        ok=ok, note=note, s=s, l=l,
        tok2=(l["tokens"] - s["tokens"]) / dt if ok and has_tokens else None,
        stream=l["tokens"] / l["gen"] if ok and l["tokens"] and l["gen"] else None,
        chars2=(l["chars"] - s["chars"]) / dt if ok else None,
    )


def summary_row(pairs):
    # type: (List[Dict[str, Any]]) -> Dict[str, Any]
    good = [p for p in pairs if p["ok"]]
    tok2 = [p["tok2"] for p in good if p["tok2"] is not None]
    return dict(
        pairs_ok=len(good), tok_s_2pt=fmt(median(tok2)), tok_s_2pt_min=fmt(min(tok2) if tok2 else None),
        tok_s_2pt_max=fmt(max(tok2) if tok2 else None), tok_s_stream=fmt(median([p["stream"] for p in good])),
        ttft_s=fmt(median([p["l"]["ttft"] for p in good]), 2), chars_s_2pt=fmt(median([p["chars2"] for p in good])),
        tokens_L=fmt(median([p["l"]["tokens"] for p in good]), 0),
        reasoning_L=fmt(median([p["l"]["reasoning"] for p in good]), 0),
        wall_S=fmt(median([p["s"]["wall"] for p in good])), wall_L=fmt(median([p["l"]["wall"] for p in good])),
    )


def tool_version(tool, extra):
    # type: (str, List[str]) -> str
    exe = shutil.which(extra[0] if tool == "custom" and extra else tool)
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, "--version"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=60).stdout
        return out.decode("utf-8", "replace").strip().splitlines()[0][:60]
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser(description="Замер скорости генерации агентских CLI")
    ap.add_argument("tool", choices=["claude", "codex", "opencode", "custom"])
    ap.add_argument("--model", default="", help="модель в записи самого инструмента")
    ap.add_argument("--pairs", type=int, default=3, help="число пар короткий+длинный (по умолчанию 3)")
    ap.add_argument("--label", default="", help="условия: сеть, VPN, режим, через что идёт запрос")
    ap.add_argument("--device", default="", help="имя устройства в журнале (по умолчанию имя компьютера)")
    ap.add_argument("--log", default=DEFAULT_LOG, help="CSV-журнал (по умолчанию results/speed_log.csv)")
    ap.add_argument("--timeout", type=int, default=600, help="предел на один запуск, секунд")
    argv = sys.argv[1:]  # всё после "--" - доп. аргументы инструмента или команда custom
    cut = argv.index("--") if "--" in argv else len(argv)
    args, extra = ap.parse_args(argv[:cut]), argv[cut + 1:]
    if args.tool == "custom" and not any("{prompt}" in a for a in extra):
        sys.exit("Для custom нужна команда после -- с меткой {prompt}")
    utf8_stdout()

    cwd = tempfile.mkdtemp(prefix="llm_speed_")  # пустая папка: одинаковый контекст на любом устройстве
    version = tool_version(args.tool, extra)
    print("Инструмент: %s %s | модель: %s | пар: %d" % (args.tool, version, args.model or "по умолчанию",
                                                         args.pairs))
    print("Прогрев (не учитывается)...", flush=True)
    warm = run_once(args.tool, args.model, PROMPT_S, extra, cwd, args.timeout)
    if warm["error"]:
        sys.exit("Прогрев не прошёл: %s" % explain(warm["error"], args.tool))

    pairs, model_seen = [], warm["model"]
    for i in range(1, args.pairs + 1):
        s = run_once(args.tool, args.model, PROMPT_S, extra, cwd, args.timeout)
        l = run_once(args.tool, args.model, PROMPT_L, extra, cwd, args.timeout)
        model_seen = l["model"] or model_seen
        p = pair_stats(s, l)
        pairs.append(p)
        print("Пара %d: короткий %s c / %s ток | длинный %s c / %s ток / %s симв | 2 точки %s ток/с | "
              "поток %s ток/с | до первого токена %s c %s"
              % (i, fmt(s["wall"]), s["tokens"], fmt(l["wall"]), l["tokens"], l["chars"], fmt(p["tok2"]),
                 fmt(p["stream"]), fmt(l["ttft"], 2), ("| " + p["note"]) if p["note"] else ""), flush=True)

    row = summary_row(pairs)
    if not row["pairs_ok"]:
        sys.exit("Ни одной годной пары - в журнал ничего не записано.")
    row.update(base_row(args.device, args.tool, version, model_seen or "", args.label))
    append_log(args.log, row)
    print("\nИТОГ (медиана по %d парам): %s ток/с по двум точкам (от %s до %s) | %s ток/с в потоке | "
          "%s c до первого токена | %s симв/с\nМодель: %s\nЖурнал: %s"
          % (row["pairs_ok"], row["tok_s_2pt"], row["tok_s_2pt_min"], row["tok_s_2pt_max"], row["tok_s_stream"],
             row["ttft_s"], row["chars_s_2pt"], row["model"], args.log))


if __name__ == "__main__":
    main()
