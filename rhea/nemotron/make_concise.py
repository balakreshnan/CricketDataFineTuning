#!/usr/bin/env python
"""Concise-prompt control (paper, editorial comment 9): copy a dataset in the cricket layout and add one sentence asking
for brief reasoning to the system prompt of every evaluation question. Nothing else changes (questions, gold answers,
answer format, question ids).

usage: make_concise.py <src_data_dir> <dst_data_dir>
reads <src>/data/eval-00000.jsonl, writes <dst>/data/eval-00000.jsonl and <dst>/CONCISE_PROMPT.txt
Standard library only.
"""
import json
import sys
from pathlib import Path

# fixed by the editorial plan (2026-11-30); not tuned on test results
CONCISE = (" Keep your reasoning concise and avoid repeating calculations or verification; "
           "end with exactly one line in the form Final answer: <number>.")

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
(dst / "data").mkdir(parents=True, exist_ok=True)
n = 0
with open(src / "data" / "eval-00000.jsonl", encoding="utf-8") as fi, \
        open(dst / "data" / "eval-00000.jsonl", "w", encoding="utf-8") as fo:
    for line in fi:
        q = json.loads(line)
        sys_msgs = [m for m in q["messages"] if m["role"] == "system"]
        assert len(sys_msgs) == 1, q["id"]
        sys_msgs[0]["content"] = sys_msgs[0]["content"].rstrip() + CONCISE
        fo.write(json.dumps(q, ensure_ascii=False) + "\n")
        n += 1
(dst / "CONCISE_PROMPT.txt").write_text(f"appended to the system prompt:{CONCISE}\nexample system prompt: "
                                         f"{sys_msgs[0]['content']}\n", encoding="utf-8")
print(f"{n} questions written to {dst / 'data' / 'eval-00000.jsonl'}; system prompt now: {sys_msgs[0]['content']!r}")
