#!/usr/bin/env python
"""Diagnostic: score an adapter from the RAW text vLLM returns (no reasoning parser), to tell a model behaviour from
an artefact of the serving-side reasoning parser.

usage: raw_probe.py <code_dir> <data_dir> <base_url> <model_name> <out.jsonl> [n_questions]
Sends each evaluation question once (temperature 1.0, top-p 0.95, 4,096 max tokens) to /v1/chat/completions of a vLLM
server started WITHOUT --reasoning-parser, keeps the raw content, and checks it with the project parser.
Prints accuracy, and how often the final number appears doubled ("Final answer: 88" for 8) in the raw text.
Standard library only.
"""
import concurrent.futures as cf
import json
import re
import sys
import urllib.request

code, data, url, model, out = sys.argv[1:6]
n = int(sys.argv[6]) if len(sys.argv) > 6 else 0
sys.path.insert(0, code)
import cricket_qa as Q  # noqa: E402

rows = [json.loads(l) for l in open(f"{data}/data/eval-00000.jsonl", encoding="utf-8")]
if n:
    rows = rows[:n]


def ask(r):
    body = {"model": model, "messages": r["messages"], "temperature": 1.0, "top_p": 0.95, "max_tokens": 4096,
            "skip_special_tokens": False}
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer dummy"})
    for _ in range(3):
        try:
            c = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]
            return r, (c["message"].get("content") or ""), c.get("finish_reason")
        except Exception as e:  # noqa: BLE001
            err = str(e)
    return r, "ERROR " + err, "error"


def s(x):
    return str(int(x)) if float(x).is_integer() else str(x)


res = []
with cf.ThreadPoolExecutor(64) as ex:
    for r, text, fin in ex.map(ask, rows):
        t = text if "</think>" in text else "</think>" + text
        pred = Q.parse_answer(t) if fin == "stop" else None
        ok = Q.is_correct(pred, r["gold"], r["answer_kind"])
        after = t.split("</think>", 1)[1]
        res.append({"id": r["id"], "gold": r["gold"], "pred": pred, "correct": ok, "finish": fin,
                    "has_think_close": "</think>" in text, "n_final": len(re.findall(r"final answer", after, re.I)),
                    "doubled": pred is not None and s(pred) in (s(r["gold"]) * 2, s(r["gold"]) * 3), "raw_tail": text[-220:]})
with open(out, "w", encoding="utf-8") as f:
    for x in res:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
N = len(res)
print(f"[{model}] raw-text accuracy {sum(x['correct'] for x in res) / N * 100:.2f}% over {N} answers; "
      f"doubled final number {sum(x['doubled'] for x in res)}; closing think marker present {sum(x['has_think_close'] for x in res)}; "
      f"more than one 'Final answer' {sum(x['n_final'] > 1 for x in res)}; not finished {sum(x['finish'] != 'stop' for x in res)}")
for x in [x for x in res if x["doubled"]][:4] + [x for x in res if x["correct"]][:3]:
    print("  ", "DOUBLED" if x["doubled"] else "OK", "gold", x["gold"], "pred", x["pred"], repr(x["raw_tail"][-150:]))
