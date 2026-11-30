#!/usr/bin/env python
"""Paper, editorial comment 3: collect the RAW text of a model served by vLLM WITHOUT a reasoning parser, so the same
generations can be rescored offline through both reasoning parsers (parser_rescore.py).

usage: raw_dump.py <code_dir> <data_dir> <base_url> <model_name> <out.jsonl> [repeats=4] [max_tokens=4096] [concurrency=64]
Every evaluation question is sent <repeats> times (temperature 1.0, top-p 0.95, as in the harness) to
/v1/chat/completions with skip_special_tokens=False, and the full raw text, finish reason and token count are kept.
Sampling seed per answer = fixed schedule: crc32("<question id>/<sample>") (recorded), the same for every adapter.
Standard library only.
"""
import concurrent.futures as cf
import json
import sys
import urllib.request
import zlib

code, data, url, model, out = sys.argv[1:6]
repeats = int(sys.argv[6]) if len(sys.argv) > 6 else 4
max_tokens = int(sys.argv[7]) if len(sys.argv) > 7 else 4096
conc = int(sys.argv[8]) if len(sys.argv) > 8 else 64

rows = [json.loads(l) for l in open(f"{data}/data/eval-00000.jsonl", encoding="utf-8")]
jobs = [(r, k) for r in rows for k in range(repeats)]


def ask(job):
    r, k = job
    seed = zlib.crc32(f"{r['id']}/{k}".encode())
    body = {"model": model, "messages": r["messages"], "temperature": 1.0, "top_p": 0.95, "max_tokens": max_tokens,
            "skip_special_tokens": False, "seed": seed}
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"})
    err = ""
    for _ in range(3):
        try:
            res = json.load(urllib.request.urlopen(req, timeout=1800))
            c = res["choices"][0]
            return {"id": r["id"], "sample": k, "seed": seed, "qtype": r.get("qtype"), "answer_kind": r["answer_kind"], "gold": r["gold"],
                    "text": c["message"].get("content") or "", "finish": c.get("finish_reason"),
                    "completion_tokens": (res.get("usage") or {}).get("completion_tokens")}
        except Exception as e:  # noqa: BLE001
            err = str(e)
    return {"id": r["id"], "sample": k, "seed": seed, "qtype": r.get("qtype"), "answer_kind": r["answer_kind"], "gold": r["gold"],
            "text": "", "finish": "error", "error": err, "completion_tokens": None}


n_err = 0
with open(out, "w", encoding="utf-8") as f, cf.ThreadPoolExecutor(conc) as ex:
    for x in ex.map(ask, jobs):
        n_err += x["finish"] == "error"
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
print(f"[{model}] {len(jobs)} raw answers written to {out} ({n_err} request errors)")
