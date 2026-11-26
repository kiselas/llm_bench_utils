#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""session_speed.py - скорость генерации по транскрипту сессии Claude Code, без запуска CLI.

Нужен, когда меряешь изнутри открытой сессии: субагентом по шаблону prompts/subagent.md или руками.
Читает JSONL транскрипта, находит короткие и длинные ходы и считает скорость по двум точкам.

    python session_speed.py ~/.claude/projects/<проект>/<сессия>/subagents/agent-<id>.jsonl
    python session_speed.py ~/.claude/projects/<проект>      # самый свежий транскрипт субагента внутри
"""
import argparse
import datetime
import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional

from llm_speed import DEFAULT_LOG, append_log, base_row, fmt, median, utf8_stdout


def parse_ts(value):
    # type: (str) -> float
    """ISO-время транскрипта ('2026-11-26T12:41:15.848Z') в секунды."""
    stamp = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    return stamp.timestamp()


def is_tool_result(entry):
    # type: (Dict[str, Any]) -> bool
    content = (entry.get("message") or {}).get("content")
    return isinstance(content, list) and any(c.get("type") == "tool_result" for c in content
                                             if isinstance(c, dict))


def visible_chars(block):
    # type: (Dict[str, Any]) -> int
    """Символы, которые модель выдала текстом: ответ или содержимое записываемого файла."""
    if block.get("type") == "text":
        return len(block.get("text", ""))
    if block.get("type") == "tool_use":
        payload = block.get("input") or {}
        return sum(len(payload.get(k, "")) for k in ("content", "new_string") if isinstance(payload.get(k), str))
    return 0


def read_turns(lines):
    # type: (List[str]) -> List[Dict[str, Any]]
    """Ходы ассистента: время от предыдущего ввода (промпт или результат инструмента) до последнего блока.

    Claude Code пишет каждый блок ответа отдельной записью с общим message.id, поэтому записи склеиваются.
    """
    turns = []  # type: List[Dict[str, Any]]
    by_id = {}  # type: Dict[str, Dict[str, Any]]
    last_input = None  # type: Optional[float]
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict) or "timestamp" not in entry:
            continue
        ts = parse_ts(entry["timestamp"])
        if entry.get("type") == "user":
            last_input = ts
            continue
        if entry.get("type") != "assistant":
            continue
        msg = entry.get("message") or {}
        msg_id = str(msg.get("id") or entry.get("uuid"))
        turn = by_id.get(msg_id)  # type: Optional[Dict[str, Any]]
        if turn is None:
            turn = dict(start=last_input, end=ts, tokens=0, chars=0, model=msg.get("model", ""), tools=[])
            by_id[msg_id] = turn
            turns.append(turn)
        turn["end"] = max(turn["end"], ts)
        turn["tokens"] = max(turn["tokens"], (msg.get("usage") or {}).get("output_tokens") or 0)
        for block in msg.get("content") or []:
            if isinstance(block, dict):
                turn["chars"] += visible_chars(block)
                if block.get("type") == "tool_use":
                    turn["tools"].append(block.get("name", "?"))
    return [t for t in turns if t["start"] is not None]


def make_pairs(turns, max_short, min_long):
    # type: (List[Dict[str, Any]], int, int) -> List[Dict[str, Any]]
    """Каждый длинный ход в паре с ближайшим коротким перед ним."""
    pairs = []
    short = None
    for turn in turns:
        turn["round"] = turn["end"] - turn["start"]
        if turn["tokens"] <= max_short:
            short = turn
        elif turn["tokens"] >= min_long and short is not None and short["model"] == turn["model"]:
            dt = turn["round"] - short["round"]
            if dt <= 0:
                continue
            tok2 = (turn["tokens"] - short["tokens"]) / dt
            # Символы осмысленны, только если длинный ход - текст, а не размышления или вызовы инструментов.
            text_turn = turn["chars"] * 2 >= turn["tokens"]
            pairs.append(dict(s=short, l=turn, tok2=tok2,
                              chars2=(turn["chars"] - short["chars"]) / dt if text_turn else None,
                              ttft=short["round"] - short["tokens"] / tok2))
            short = None
    return pairs


def resolve(path):
    # type: (str) -> str
    """Файл как есть; в папке - самый свежий транскрипт субагента, а если их нет - самый свежий *.jsonl.

    Субагент в приоритете: главная сессия дописывает свой транскрипт и после него, поэтому она почти всегда свежее.
    """
    path = os.path.expanduser(path)
    if not os.path.isdir(path):
        return path
    for pattern in (os.path.join("**", "subagents", "agent-*.jsonl"), os.path.join("**", "*.jsonl")):
        found = glob.glob(os.path.join(path, pattern), recursive=True)
        if found:
            return max(found, key=os.path.getmtime)
    sys.exit("В папке нет *.jsonl: %s" % path)


def main():
    ap = argparse.ArgumentParser(description="Скорость генерации по транскрипту Claude Code")
    ap.add_argument("transcript", help="JSONL транскрипта или папка (берётся самый свежий транскрипт субагента)")
    ap.add_argument("--max-short", type=int, default=300, help="ход не длиннее стольких токенов - короткий")
    ap.add_argument("--min-long", type=int, default=1000, help="ход не короче стольких токенов - длинный")
    ap.add_argument("--model", default="", help="брать только ходы этой модели (часть имени, например opus)")
    ap.add_argument("--label", default="", help="условия замера для журнала")
    ap.add_argument("--device", default="", help="имя устройства в журнале (по умолчанию имя компьютера)")
    ap.add_argument("--log", default=DEFAULT_LOG, help="CSV-журнал (по умолчанию results/speed_log.csv)")
    ap.add_argument("--no-log", action="store_true", help="только показать, в журнал не писать")
    args = ap.parse_args()
    utf8_stdout()

    path = resolve(args.transcript)
    with open(path, encoding="utf-8") as f:
        turns = read_turns(f.readlines())
    if args.model:
        turns = [t for t in turns if args.model in t["model"]]
    pairs = make_pairs(turns, args.max_short, args.min_long)
    print("Транскрипт: %s | ходов: %d | пар: %d" % (path, len(turns), len(pairs)))
    for i, p in enumerate(pairs, 1):
        print("Пара %d: короткий %s c / %d ток | длинный %s c / %d ток / %d симв | %s ток/с | %s симв/с | %s"
              % (i, fmt(p["s"]["round"], 2), p["s"]["tokens"], fmt(p["l"]["round"], 2), p["l"]["tokens"],
                 p["l"]["chars"], fmt(p["tok2"]), fmt(p["chars2"]), p["l"]["model"]))
    if not pairs:
        sys.exit("Пар короткий+длинный не найдено: нужен ход до %d токенов, а за ним ход от %d той же модели."
                 % (args.max_short, args.min_long))
    models = sorted(set(p["l"]["model"] for p in pairs))
    if len(models) > 1:
        sys.exit("\nВ транскрипте несколько моделей (%s) - выбери одну: --model <часть имени>" % ", ".join(models))

    tok2 = [p["tok2"] for p in pairs]
    row = base_row(args.device, "claude-session", "", models[0], args.label)
    row.update(pairs_ok=len(pairs), tok_s_2pt=fmt(median(tok2)), tok_s_2pt_min=fmt(min(tok2)),
               tok_s_2pt_max=fmt(max(tok2)), tok_s_stream="-", ttft_s=fmt(median([p["ttft"] for p in pairs]), 2),
               chars_s_2pt=fmt(median([p["chars2"] for p in pairs])),
               tokens_L=fmt(median([p["l"]["tokens"] for p in pairs]), 0), reasoning_L="-",
               wall_S=fmt(median([p["s"]["round"] for p in pairs])),
               wall_L=fmt(median([p["l"]["round"] for p in pairs])))
    print("\nИТОГ (медиана по %d парам): %s ток/с (от %s до %s) | ~%s c до первого токена | %s симв/с\nМодель: %s"
          % (len(pairs), row["tok_s_2pt"], row["tok_s_2pt_min"], row["tok_s_2pt_max"], row["ttft_s"],
             row["chars_s_2pt"], row["model"]))
    if not args.no_log:
        append_log(args.log, row)
        print("Журнал: %s" % args.log)


if __name__ == "__main__":
    main()
