#!/usr/bin/env python
"""Summarise the parser replay (plan 4A/4B): identical raw generations scored through the serving parser
(nemotron_v3, vLLM 0.31) and the training parser (nano_v3, vLLM 0.33).

usage: replay_summary.py <ctrl-1130 dir> [out.tsv]
Standard library only.
"""
import glob
import json
import os
import sys

R = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
DIRS = ["raw-sweep-c0.4-s2", "raw-gated-c0.4-s3", "raw-gsm8k-c0.1-s3", "raw-gsm8k-c0.4-s3", "raw-gsm8k-c0-s3",
        "fmtcheck-gsm8k-train"]
cols = ["run", "ckpt", "answers", "serve_acc", "train_acc", "agree", "serve_only_correct", "train_only_correct",
        "serve_doubled", "serve_wrong", "residual_wrong", "multi_final_lines", "multi_think_close", "truncated",
        "serve_vllm", "train_vllm"]
rows = []
for d in DIRS:
    for f in sorted(glob.glob(f"{R}/{d}/*.serve.json")):
        b = f[: -len(".serve.json")]
        s = json.load(open(f))
        sv = [json.loads(l) for l in open(b + ".serve.jsonl")]
        t = json.load(open(b + ".train.json")) if os.path.exists(b + ".train.json") else None
        tr = [json.loads(l) for l in open(b + ".train.jsonl")] if t else []
        pairs = list(zip(sv, tr))
        rows.append({
            "run": d.replace("raw-", ""), "ckpt": os.path.basename(b).split("-")[0], "answers": s["answers"],
            "serve_acc": round(100 * s["accuracy"], 2), "train_acc": round(100 * t["accuracy"], 2) if t else None,
            "agree": sum(a["correct"] == c["correct"] for a, c in pairs) if t else None,
            "serve_only_correct": sum(a["correct"] and not c["correct"] for a, c in pairs) if t else None,
            "train_only_correct": sum(c["correct"] and not a["correct"] for a, c in pairs) if t else None,
            "serve_doubled": s["doubled"], "serve_wrong": s["wrong"], "residual_wrong": s["wrong"] - s["doubled"],
            "multi_final_lines": s["multi_final_raw"], "multi_think_close": s["multi_think_close_raw"],
            "truncated": sum(x["truncated"] for x in sv), "serve_vllm": s["vllm"], "train_vllm": t["vllm"] if t else None})
w = [max(len(c), *(len(str(r[c])) for r in rows)) for c in cols] if rows else []
print("  ".join(c.ljust(x) for c, x in zip(cols, w)))
for r in rows:
    print("  ".join(str(r[c]).ljust(x) for c, x in zip(cols, w)))
if out:
    with open(out, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")
