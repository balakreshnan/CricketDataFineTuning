#!/usr/bin/env python
"""Paper, editorial comment 3: rescore IDENTICAL raw generations (raw_dump.py) through a vLLM reasoning parser and the
project's answer check, exactly as the NeMo Gym cricket environment does after the server-side parser.

usage: parser_rescore.py <code_dir> <model_dir> <parser_name> <plugin_or_-> <raw.jsonl> <out_prefix>
  parser_name  nemotron_v3 (evaluation server, vLLM 0.31) or nano_v3 (NeMo RL training, plugin on vLLM 0.33)
  plugin_or_-  path of a reasoning-parser plugin file to import first (NeMo RL's nano_v3), or - for none
Run it with the Python of the environment whose parser is wanted (vLLM 0.31 container, or NeMo RL's vLLM 0.33 venv).
Writes <out_prefix>.jsonl (one row per answer: id, sample, pred, correct, doubled) and <out_prefix>.json (summary).
"""
import importlib.util
import json
import re
import sys
from types import SimpleNamespace

code, model_dir, parser_name, plugin, raw_path, out_prefix = sys.argv[1:7]
sys.path.insert(0, code)
import cricket_qa as Q  # noqa: E402
import vllm  # noqa: E402
from vllm.reasoning import ReasoningParserManager  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

if plugin != "-":
    spec = importlib.util.spec_from_file_location("reasoning_plugin", plugin)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["reasoning_plugin"] = mod      # vLLM 0.33 re-imports registered parsers lazily by module name
    spec.loader.exec_module(mod)
tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
parser = ReasoningParserManager.get_reasoning_parser(parser_name)(tok)
extract = getattr(parser, "extract_reasoning", None) or parser.extract_reasoning_content
FINAL_LINE = re.compile(r"^\s*Final answer\s*:", re.M | re.I)   # recorded rule: line start, case-insensitive
request = SimpleNamespace(chat_template_kwargs=None, include_reasoning=True, skip_special_tokens=True)


def s(x):
    return str(int(x)) if float(x).is_integer() else str(x)


rows, n_err = [], 0
for line in open(raw_path, encoding="utf-8"):
    r = json.loads(line)
    if r["finish"] == "error":
        n_err += 1
    try:
        _reasoning, content = extract(r["text"], request)
    except Exception as e:  # noqa: BLE001
        _reasoning, content = None, None
        r["parser_error"] = str(e)[:200]
    # same as the environment's verify(): the answer part after the server parser, closing marker re-added
    pred = Q.parse_answer("</think>" + content) if content and content.strip() else None
    ok = Q.is_correct(pred, r["gold"], r["answer_kind"])
    rows.append({"id": r["id"], "sample": r["sample"], "qtype": r.get("qtype"), "finish": r["finish"], "pred": pred,
                 "correct": bool(ok), "content_tail": (content or "")[-160:],
                 "doubled": pred is not None and not ok and s(pred) in (s(r["gold"]) * 2, s(r["gold"]) * 3),
                 "seed": r.get("seed"), "completion_tokens": r.get("completion_tokens"), "truncated": r["finish"] == "length",
                 "n_final_raw": len(FINAL_LINE.findall(r["text"])),
                 "n_think_close_raw": r["text"].count("</think>")})
with open(out_prefix + ".jsonl", "w", encoding="utf-8") as f:
    for x in rows:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
N = len(rows)
summ = {"parser": parser_name, "vllm": vllm.__version__, "raw_file": raw_path, "answers": N, "request_errors": n_err,
        "accuracy": sum(x["correct"] for x in rows) / N, "doubled": sum(x["doubled"] for x in rows),
        "wrong": sum(not x["correct"] for x in rows), "no_answer": sum(x["pred"] is None for x in rows),
        "multi_final_raw": sum(x["n_final_raw"] > 1 for x in rows), "multi_think_close_raw": sum(x["n_think_close_raw"] > 1 for x in rows),
        "parser_errors": sum("parser_error" in x for x in rows)}
json.dump(summ, open(out_prefix + ".json", "w"), indent=1)
print(f"[{parser_name} / vLLM {vllm.__version__}] {raw_path}: accuracy {summ['accuracy'] * 100:.2f}% of {N}; "
      f"doubled {summ['doubled']} of {summ['wrong']} wrong; no answer {summ['no_answer']}; raw texts with >1 'Final answer' "
      f"{summ['multi_final_raw']}, >1 closing marker {summ['multi_think_close_raw']}; parser errors {summ['parser_errors']}")
