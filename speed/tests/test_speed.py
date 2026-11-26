# -*- coding: utf-8 -*-
"""Тесты разбора вывода инструментов и транскриптов. Запуск из корня репо:
    python -m unittest discover -s speed/tests -v
"""
import csv
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llm_speed as ls  # noqa: E402
import session_speed as ss  # noqa: E402


def feed(parser, events):
    r = ls.new_result("by-flag")
    for now, event in events:
        parser(event, now, r)
    return r


def delta(text, kind="text_delta", field="text"):
    return {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": kind, field: text}}}


class ClaudeStreamTest(unittest.TestCase):
    def test_tokens_time_and_model_from_stream(self):
        r = feed(ls.parse_claude, [
            (0.9, {"type": "system", "subtype": "init"}),
            (2.5, delta("думаю", "thinking_delta", "thinking")),
            (3.0, delta("привет")),
            (22.5, delta(" мир")),
            (22.6, {"type": "result", "is_error": False, "num_turns": 1,
                    "usage": {"output_tokens": 2000, "output_tokens_details": {"thinking_tokens": 40}},
                    "modelUsage": {"claude-haiku-5-5": {"outputTokens": 12},
                                   "claude-opus-5-5": {"outputTokens": 2000}}}),
        ])
        self.assertEqual((r["tokens"], r["reasoning"], r["turns"]), (2000, 40, 1))
        self.assertEqual((r["init"], r["first"], r["last"]), (0.9, 2.5, 22.5))
        self.assertEqual(r["chars"], len("привет мир"))  # размышления в символы не входят
        self.assertEqual(r["model"], "claude-opus-5-5")  # основная модель, а не служебная

    def test_auth_error_is_reported_with_hint(self):
        r = feed(ls.parse_claude, [(0.1, {"type": "result", "is_error": True, "usage": {"output_tokens": 0},
                                          "result": "Failed to authenticate: OAuth session expired"})])
        self.assertIn("Failed to authenticate", r["error"])
        self.assertIn("claude auth login", ls.explain(r["error"], "claude"))
        self.assertEqual(ls.explain("timeout", "claude"), "timeout")


class CodexTest(unittest.TestCase):
    def test_usage_summed_over_turns(self):
        r = feed(ls.parse_codex, [
            (0.1, {"type": "thread.started", "thread_id": "t"}),
            (5.0, {"type": "item.completed", "item": {"type": "agent_message", "text": "готово"}}),
            (5.1, {"type": "turn.completed", "usage": {"output_tokens": 7, "reasoning_output_tokens": 3}}),
            (9.0, {"type": "turn.completed", "usage": {"output_tokens": 5}}),
        ])
        self.assertEqual((r["tokens"], r["reasoning"], r["turns"], r["chars"]), (12, 3, 2, 6))


class OpencodeTest(unittest.TestCase):
    def test_session_id_and_text_from_stream(self):
        r = feed(ls.parse_opencode, [
            (0.1, {"type": "step_start", "sessionID": "ses_1"}),
            (0.2, {"type": "text", "sessionID": "ses_1", "part": {"text": "\n\nготово"}}),
        ])
        self.assertEqual((r["session"], r["chars"]), ("ses_1", 8))

    def test_export_reasoning_added_to_output(self):
        r = ls.new_result("")
        ls.apply_opencode_export(r, {"messages": [
            {"type": "user"},
            {"type": "assistant", "tokens": {"output": 1500, "reasoning": 100},
             "time": {"created": 1000, "firstToken": 1650, "completed": 11650},
             "model": {"providerID": "anthropic", "id": "claude-opus-5-5"}},
            {"type": "idle"},
        ]})
        self.assertEqual((r["tokens"], r["reasoning"], r["turns"]), (1600, 100, 1))
        self.assertAlmostEqual(r["gen"], 10.0)
        self.assertAlmostEqual(r["ttft"], 0.65)
        self.assertEqual(r["model"], "anthropic/claude-opus-5-5")


def run(wall, tokens, chars=0, gen=None, turns=1, error=None):
    r = ls.new_result("m")
    r.update(wall=wall, tokens=tokens, chars=chars, gen=gen, turns=turns, error=error)
    return r


class PairTest(unittest.TestCase):
    def test_two_point_cancels_overhead(self):
        p = ls.pair_stats(run(3.0, 50, 10), run(23.0, 2050, 5010, gen=19.0))
        self.assertTrue(p["ok"])
        self.assertAlmostEqual(p["tok2"], 100.0)  # (2050 - 50) / (23 - 3)
        self.assertAlmostEqual(p["chars2"], 250.0)
        self.assertAlmostEqual(p["stream"], 2050 / 19.0)
        self.assertEqual(p["note"], "")

    def test_too_short_long_answer_is_skipped(self):
        p = ls.pair_stats(run(3.0, 50), run(6.0, 300))
        self.assertFalse(p["ok"])
        self.assertIsNone(p["tok2"])

    def test_error_and_tool_calls_are_flagged(self):
        self.assertFalse(ls.pair_stats(run(3.0, 50, error="boom"), run(23.0, 2000))["ok"])
        p = ls.pair_stats(run(3.0, 50), run(23.0, 2000, turns=2))
        self.assertTrue(p["ok"])
        self.assertIn("больше одного хода", p["note"])

    def test_summary_takes_median_of_good_pairs(self):
        pairs = [ls.pair_stats(run(2.0, 0), run(12.0 + i, 1000 + 100 * i)) for i in range(3)]
        pairs.append(ls.pair_stats(run(2.0, 0, error="x"), run(30.0, 5000)))
        row = ls.summary_row(pairs)
        self.assertEqual(row["pairs_ok"], 3)
        self.assertEqual(row["tok_s_2pt"], "100.0")  # 100, 100, 100 - ошибочная пара не вошла


class LogTest(unittest.TestCase):
    def test_header_written_once(self):
        folder = tempfile.mkdtemp()
        try:
            path = os.path.join(folder, "sub", "log.csv")
            for value in ("1.0", "2.0"):
                ls.append_log(path, dict(ls.base_row("dev", "claude", "", "m", "l"), tok_s_2pt=value))
            with open(path, encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["tok_s_2pt"] for r in rows], ["1.0", "2.0"])
            self.assertEqual(rows[0]["device"], "dev")
        finally:
            shutil.rmtree(folder)


def entry(kind, ts, **message):
    return json.dumps({"type": kind, "timestamp": "2026-11-26T12:00:%06.3fZ" % ts, "message": message})


def tool_result(ts):
    return entry("user", ts, content=[{"type": "tool_result", "content": "1795702196454"}])


def block(ts, msg_id, tokens, content, model="claude-opus-5-5"):
    return entry("assistant", ts, id=msg_id, model=model, usage={"output_tokens": tokens}, content=[content])


BASH = {"type": "tool_use", "name": "Bash", "input": {"command": "date +%s%3N"}}


def write(n):
    return {"type": "tool_use", "name": "Write", "input": {"file_path": "x.md", "content": "я" * n}}


class SessionTest(unittest.TestCase):
    def test_blocks_of_one_message_are_merged_and_paired(self):
        lines = [
            entry("user", 0.0, content="задание"),
            block(1.5, "m1", 70, BASH), tool_result(2.0),
            block(3.5, "m2", 80, BASH), tool_result(4.0),          # короткий: 1.5 с
            block(5.0, "m3", 2080, {"type": "thinking", "thinking": ""}),
            block(23.0, "m3", 2080, write(5000)),
            block(25.5, "m3", 2080, BASH), tool_result(26.0),     # длинный: 21.5 с
        ]
        turns = ss.read_turns(lines)
        self.assertEqual([t["tokens"] for t in turns], [70, 80, 2080])
        pairs = ss.make_pairs(turns, 300, 1000)
        self.assertEqual(len(pairs), 1)
        self.assertAlmostEqual(pairs[0]["tok2"], 100.0)  # (2080 - 80) / (21.5 - 1.5)
        self.assertAlmostEqual(pairs[0]["chars2"], 250.0)
        self.assertAlmostEqual(pairs[0]["ttft"], 0.7)  # 1.5 - 80 / 100

    def test_turns_of_other_model_are_not_paired(self):
        lines = [
            entry("user", 0.0, content="задание"),
            block(1.5, "m1", 80, BASH, model="claude-fable-5-2"), tool_result(2.0),
            block(22.0, "m2", 2080, write(5000)), tool_result(22.5),
        ]
        self.assertEqual(ss.make_pairs(ss.read_turns(lines), 300, 1000), [])

    def test_chars_skipped_when_long_turn_is_not_text(self):
        lines = [
            entry("user", 0.0, content="задание"),
            block(1.5, "m1", 80, BASH), tool_result(2.0),
            block(22.0, "m2", 2080, {"type": "thinking", "thinking": ""}), tool_result(22.5),
        ]
        pairs = ss.make_pairs(ss.read_turns(lines), 300, 1000)
        self.assertIsNone(pairs[0]["chars2"])


if __name__ == "__main__":
    unittest.main()
