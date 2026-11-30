#!/usr/bin/env python
"""Install the cricket environment into NeMo RL's NeMo Gym checkout and write the task files NeMo RL trains on.

usage: prepare.py <code_dir> <data_dir> <nemo_rl_repo> <out_data_dir>
Writes <out_data_dir>/train.jsonl and validation.jsonl (flat NeMo Gym rows routed with agent_ref) and copies them, plus
the environment, to <nemo_rl_repo>/3rdparty/Gym-workspace/Gym/resources_servers/cricket_qa. Standard library only.
"""
import glob
import json
import os
import re
import shutil
import sys
from pathlib import Path

code, data, repo, out = (Path(p) for p in sys.argv[1:5])
gym = repo / "3rdparty" / "Gym-workspace" / "Gym"
dst = gym / "resources_servers" / "cricket_qa"
(dst / "configs").mkdir(parents=True, exist_ok=True)
(dst / "data").mkdir(exist_ok=True)
out.mkdir(parents=True, exist_ok=True)
src = code / "nemorl" / "gym" / "cricket_qa"


def put(path, text):
    """Write only if the content differs, and atomically: several jobs may run this at the same time."""
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


put(dst / "app.py", (src / "app.py").read_text(encoding="utf-8"))
cfg = (src / "configs" / "cricket_qa.yaml").read_text(encoding="utf-8")
put(dst / "configs" / "cricket_qa.yaml", cfg)
# One config file per length coefficient (NRL_LEN_COEF) or, for the adaptive baselines (NRL_PENALTY_MODE gated or
# lagrangian), per run; the file name comes from NRL_GYM_CFG, which cricket_rhea.yaml also reads.
coef = os.environ.get("NRL_LEN_COEF", "0.4")
mode = os.environ.get("NRL_PENALTY_MODE", "static")
lines = [f"len_coef: {float(coef)}"]
if mode != "static":
    lines += [f"penalty_mode: {mode}", f"acc_target: {float(os.environ.get('NRL_ACC_TARGET', '0.95'))}",
              f"target_len: {float(os.environ.get('NRL_TARGET_LEN', '256'))}",
              f"lam_lr: {float(os.environ.get('NRL_LAM_LR', '0.02'))}",
              f"window: {int(os.environ.get('NRL_WINDOW', '512'))}",
              f"state_file: {os.environ['NRL_RUN_DIR']}/penalty_state.json"]
if os.environ.get("NRL_FORMAT_RULE", "0") == "1":      # editorial control 2026-11-30, see app.py
    lines += ["format_rule: true"]
if os.environ.get("NRL_ANSWER_LOG"):
    lines += [f"answer_log: {os.environ['NRL_ANSWER_LOG']}"]
cfg_coef, n = re.subn(r"len_coef: [0-9.]+", "\n      ".join(lines), cfg)
assert n == 1, "len_coef line not found in cricket_qa.yaml"
put(dst / "configs" / os.environ.get("NRL_GYM_CFG", f"cricket_qa_len{coef}.yaml"), cfg_coef)
put(dst / "cricket_rules.py", (code / "cricket_qa.py").read_text(encoding="utf-8"))   # the project answer parser and checker
# Same dependency file as a simple existing environment, under this environment's name.
pp = (gym / "resources_servers" / "mcqa" / "pyproject.toml").read_text()
pp = pp.replace("gym-resources-servers-mcqa", "gym-resources-servers-cricket-qa")
pp = re.sub(r'\n    "tiktoken",', "", pp)
put(dst / "pyproject.toml", pp)

AGENT = {"type": "responses_api_agents", "name": "cricket_qa_simple_agent"}


def task(r, gold):
    return {"responses_create_params": {"input": r["messages"][:2]}, "agent_ref": AGENT, "qid": r["id"],
            "qtype": r["qtype"], "answer_kind": r["answer_kind"], "gold": gold}


train = []
for f in sorted(glob.glob(str(data / "data" / "train-*.jsonl"))):
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        train.append(task(r, r["gold_answer"]))
val = [task(r, r["gold"]) for r in (json.loads(l) for l in open(data / "data" / "eval-00000.jsonl", encoding="utf-8"))]
for name, rows in (("train.jsonl", train), ("validation.jsonl", val), ("example.jsonl", val[:6])):
    text = "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in rows)
    put(dst / "data" / name, text)
    if name != "example.jsonl":
        put(out / name, text)
print(f"cricket_qa installed in {dst} (len_coef {coef}, penalty mode {mode}); {len(train)} train tasks, {len(val)} validation tasks; data in {out}")
