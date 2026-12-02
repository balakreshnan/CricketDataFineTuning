#!/usr/bin/env python
"""Analyses from existing records for the editorial plan (item 5), run on Rhea.

usage: analysis.py <lustre_root> <out_dir>
Writes into <out_dir>:
  per_run.tsv / per_run.json      every evaluation: accuracy, tokens (mean/median/p95), truncation, throughput,
                                  energy per answer and per correct answer, 95% question-bootstrap intervals
  per_setting.tsv                 setting means over training seeds (per-run metrics averaged; never products of means),
                                  with intervals conditional on the evaluated checkpoints
  paired.tsv                      paired differences between settings / conditions on shared question resamples
  training_cost.tsv, training_cost_settings.tsv   Table 5 with and without spare (no-step) jobs, from job-level GPU logs
  configs/<run>.diff, config_diffs.tsv            saved effective config of every run against the reference run
  manifest.json                   procedure, seeds, inputs

Bootstrap: 10,000 replicates, analysis seed 20261130. Question ids are resampled with replacement and all sampled
answers of a question are carried together. Cricket: resampled within the three 200-question categories. The same
question resamples are used for every run of a task, so differences are paired. Intervals are 95% percentile
intervals. They are conditional on the evaluated checkpoints: training-seed variation is shown by the per-run rows and
the seed range, not folded into the interval.
Needs numpy.
"""
import difflib
import glob
import json
import os
import re
import sys
import time

import numpy as np

L, OUT = sys.argv[1], sys.argv[2]
T, N, C = f"{L}/nemotron-rhea/runs", f"{L}/nemo-rl/runs", f"{L}/nemotron-rhea/runs/ctrl-1130"
B, SEED = 10000, 20261130
os.makedirs(f"{OUT}/configs", exist_ok=True)

# ---------------------------------------------------------------- evaluation inventory
E = []   # dict(name, task, setting, seed, path, energy=(file, tag) or None, kind)


def add(name, task, setting, seed, path, energy=None, kind="sweep"):
    if os.path.isfile(path):
        E.append(dict(name=name, task=task, setting=setting, seed=seed, path=path, energy=energy, kind=kind))
    else:
        print("missing:", name, path)


def gym(run, tag="tuned"):
    return f"{T}/{run}/gym/{tag}.jsonl", (f"{T}/{run}/gym/energy.json", tag)


for i, d in enumerate(("gym", "gym-energy"), 1):
    add(f"cricket-base-eval{i}", "cricket", "base", i, f"{T}/nemorl-cricket-1124/{d}/base.jsonl",
        (f"{T}/nemorl-cricket-1124/{d}/energy.json", "base"), "base")
for c, seeds in (("0", (1, 2, 3)), ("0.1", (1, 2, 3, 4, 5)), ("0.4", (1, 2, 3, 4, 5)), ("1.0", (1, 2, 3))):
    for s in seeds:
        p, e = gym(f"sweep-c{c}-s{s}"); add(f"sweep-c{c}-s{s}", "cricket", f"c={c}", s, p, e)
for s in (1, 2, 3):
    p, e = gym(f"gated-c0.4-s{s}"); add(f"gated-c0.4-s{s}", "cricket", "gated 0.4", s, p, e)
    p, e = gym(f"lagr-c0-s{s}"); add(f"lagr-c0-s{s}", "cricket", "target-length", s, p, e)
p, e = gym("gsm8k-base", "base"); add("gsm8k-base", "gsm8k", "base", 1, p, e, "base")
for c in ("0", "0.1", "0.4"):
    for s in (1, 2, 3):
        p, e = gym(f"gsm8k-c{c}-s{s}"); add(f"gsm8k-c{c}-s{s}", "gsm8k", f"c={c}", s, p, e)
for s in (1, 2):
    p, e = gym(f"gsm8k-gated-c0.4-s{s}"); add(f"gsm8k-gated-c0.4-s{s}", "gsm8k", "gated 0.4", s, p, e)
    p, e = gym(f"gsm8k-lagr-c0-s{s}"); add(f"gsm8k-lagr-c0-s{s}", "gsm8k", "target-length", s, p, e)
# 2026-11-30 controls
for task, d in (("cricket", "cricket"), ("gsm8k", "gsm8k")):
    for lab, setting in (("base-c64-t16384", "base 16k"), ("base-c64-t32768", "base 32k")):
        add(f"{task}-{setting.replace(' ', '-')}", task, setting, 1, f"{C}/long-{d}/{lab}.jsonl",
            (f"{C}/long-{d}/ctrl_energy.json", lab), "control")
    add(f"{task}-base-concise", task, "base concise 4k", 1, f"{C}/concise-{d}/base-c64-t4096.jsonl",
        (f"{C}/concise-{d}/ctrl_energy.json", "base-c64-t4096"), "control")
for c in ("0", "0.1", "0.4"):
    p, e = gym(f"gsm8k-nostd-c{c}-s1"); add(f"gsm8k-nostd-c{c}-s1", "gsm8k", f"no-std c={c}", 1, p, e, "control")
p, e = gym("gsm8k-rerun-c0.4-s3"); add("gsm8k-rerun-c0.4-s3", "gsm8k", "rerun c=0.4 s3", 3, p, e, "control")
p, e = gym("gsm8k-fmtfix-c0.4-s3"); add("gsm8k-fmtfix-c0.4-s3", "gsm8k", "format-fix c=0.4 s3", 3, p, e, "control")
for run, lab in (("energy-base", "base"), ("energy-sweep-c0-s1", "tuned"), ("energy-sweep-c0.1-s1", "tuned"),
                 ("energy-sweep-c0.4-s1", "tuned"), ("energy-sweep-c1.0-s1", "tuned")):
    for conc in (16, 64, 128):
        add(f"{run}-conc{conc}", "cricket", f"{run.replace('energy-', '').replace('sweep-', '')} conc{conc} (NVML)", 1,
            f"{C}/{run}/{lab}-c{conc}-t4096.jsonl", (f"{C}/{run}/ctrl_energy.json", f"{lab}-c{conc}-t4096"), "energy")

# ---------------------------------------------------------------- load per-question arrays
QID = {}          # task -> ordered question ids (+ strata)


def load(e):
    rows = [json.loads(l) for l in open(e["path"], encoding="utf-8") if l.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["qid"], []).append(r)
    task = e["task"]
    if task not in QID:
        qs = sorted(by, key=lambda q: (by[q][0].get("qtype", ""), q))
        QID[task] = (qs, [by[q][0].get("qtype", "") for q in qs])
    qs = QID[task][0]
    assert set(qs) == set(by), (e["name"], len(qs), len(by))
    e["n"] = np.array([len(by[q]) for q in qs], float)
    e["c"] = np.array([sum(r["reward"] > 0 for r in by[q]) for q in qs], float)
    e["t"] = np.array([sum(r.get("output_tokens") or 0 for r in by[q]) for q in qs], float)
    toks = sorted(r.get("output_tokens") or 0 for r in rows)
    e["answers"] = len(rows); e["correct"] = int(e["c"].sum())
    e["acc"] = e["c"].sum() / len(rows); e["tok"] = e["t"].sum() / len(rows)
    e["tok_median"] = toks[len(toks) // 2]; e["tok_p95"] = toks[int(0.95 * (len(toks) - 1))]
    e["trunc"] = sum(not r.get("finished", True) for r in rows) / len(rows)
    en = None
    if e["energy"] and os.path.isfile(e["energy"][0]):
        en = json.load(open(e["energy"][0])).get(e["energy"][1])
    if en:
        wh = en["energy_wh"]
        e["mwh_answer"] = 1000 * wh / len(rows)
        e["mwh_correct"] = 1000 * wh / e["correct"] if e["correct"] else None      # flagged, not a finite ratio
        e["answers_s"] = en["answers_per_s"]; e["power_w"] = en["avg_power_w"]; e["eval_s"] = en["seconds"]
        e["energy_method"] = en.get("energy_method", "mean power (15 s nvidia-smi) x duration")
    else:
        e["mwh_answer"] = e["mwh_correct"] = e["answers_s"] = e["power_w"] = e["eval_s"] = e["energy_method"] = None


t0 = time.time()
for e in E:
    load(e)
print(f"loaded {len(E)} evaluations in {time.time() - t0:.0f} s")

# ---------------------------------------------------------------- bootstrap
rng = np.random.default_rng(SEED)
IDX = {}
for task, (qs, strata) in QID.items():
    strata = np.array(strata)
    if task == "cricket":
        parts = []
        for st in sorted(set(strata)):
            pos = np.flatnonzero(strata == st)
            parts.append(pos[rng.integers(0, len(pos), size=(B, len(pos)))])
        IDX[task] = np.concatenate(parts, axis=1)
    else:
        IDX[task] = rng.integers(0, len(qs), size=(B, len(qs)))
for e in E:
    idx = IDX[e["task"]]
    nn = e["n"][idx].sum(1)
    e["acc_b"] = e["c"][idx].sum(1) / nn
    e["tok_b"] = e["t"][idx].sum(1) / nn


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def f(x, d=2):
    return "" if x is None else f"{x:.{d}f}"


# per run
cols = ["name", "task", "setting", "seed", "kind", "answers", "accuracy_pct", "acc_lo", "acc_hi", "mean_tokens", "tok_lo",
        "tok_hi", "median_tokens", "p95_tokens", "truncated_pct", "answers_per_s", "mwh_per_answer", "mwh_per_correct",
        "avg_power_w", "energy_method"]
per_run = []
for e in E:
    a, t = ci(e["acc_b"]), ci(e["tok_b"])
    per_run.append(dict(name=e["name"], task=e["task"], setting=e["setting"], seed=e["seed"], kind=e["kind"],
                        answers=e["answers"], accuracy_pct=round(100 * e["acc"], 2), acc_lo=round(100 * a[0], 2),
                        acc_hi=round(100 * a[1], 2), mean_tokens=round(e["tok"], 1), tok_lo=round(t[0], 1),
                        tok_hi=round(t[1], 1), median_tokens=e["tok_median"], p95_tokens=e["tok_p95"],
                        truncated_pct=round(100 * e["trunc"], 2),
                        answers_per_s=None if e["answers_s"] is None else round(e["answers_s"], 2),
                        mwh_per_answer=None if e["mwh_answer"] is None else round(e["mwh_answer"], 2),
                        mwh_per_correct=None if e["mwh_correct"] is None else round(e["mwh_correct"], 2),
                        avg_power_w=None if e["power_w"] is None else round(e["power_w"]), energy_method=e["energy_method"]))
with open(f"{OUT}/per_run.tsv", "w") as fo:
    fo.write("\t".join(cols) + "\n")
    for r in per_run:
        fo.write("\t".join("" if r[c] is None else str(r[c]) for c in cols) + "\n")
json.dump(per_run, open(f"{OUT}/per_run.json", "w"), indent=1)

# per setting (mean over seeds of per-run metrics)
S = {}
for e in E:
    if e["kind"] != "energy":
        S.setdefault((e["task"], e["setting"]), []).append(e)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


with open(f"{OUT}/per_setting.tsv", "w") as fo:
    fo.write("task\tsetting\truns\taccuracy_pct\tacc_ci_lo\tacc_ci_hi\tacc_seed_min\tacc_seed_max\tmean_tokens\ttok_ci_lo\ttok_ci_hi\t"
             "tok_seed_min\ttok_seed_max\ttruncated_pct\tanswers_per_s\tmwh_per_answer\tmwh_per_correct\n")
    for (task, setting), es in S.items():
        ab = np.mean([e["acc_b"] for e in es], axis=0); tb = np.mean([e["tok_b"] for e in es], axis=0)
        a, t = ci(ab), ci(tb)
        fo.write("\t".join([task, setting, str(len(es)), f(100 * mean([e["acc"] for e in es])), f(100 * a[0]), f(100 * a[1]),
                            f(100 * min(e["acc"] for e in es)), f(100 * max(e["acc"] for e in es)),
                            f(mean([e["tok"] for e in es]), 1), f(t[0], 1), f(t[1], 1), f(min(e["tok"] for e in es), 1),
                            f(max(e["tok"] for e in es), 1), f(100 * mean([e["trunc"] for e in es])),
                            f(mean([e["answers_s"] for e in es])), f(mean([e["mwh_answer"] for e in es])),
                            f(mean([e["mwh_correct"] for e in es]))]) + "\n")

# paired differences (A minus B), setting means, shared question resamples
PAIRS = [("cricket", "c=0", "base"), ("cricket", "c=0.1", "base"), ("cricket", "c=0.1", "c=0"), ("cricket", "c=0.4", "c=0"),
         ("cricket", "c=1.0", "c=0"), ("cricket", "c=1.0", "c=0.4"), ("cricket", "gated 0.4", "c=0.4"),
         ("cricket", "target-length", "c=0.4"), ("cricket", "gated 0.4", "c=0.1"), ("cricket", "target-length", "c=0.1"),
         ("cricket", "base 16k", "base"), ("cricket", "base 32k", "base"), ("cricket", "base concise 4k", "base"),
         ("cricket", "c=0", "base 32k"), ("cricket", "c=0.1", "base 32k"), ("cricket", "c=0", "base concise 4k"),
         ("gsm8k", "c=0", "base"), ("gsm8k", "c=0.1", "c=0"), ("gsm8k", "c=0.4", "c=0"), ("gsm8k", "gated 0.4", "c=0.1"),
         ("gsm8k", "target-length", "c=0.1"), ("gsm8k", "base 16k", "base"), ("gsm8k", "base 32k", "base"),
         ("gsm8k", "base concise 4k", "base"), ("gsm8k", "c=0", "base 32k"), ("gsm8k", "c=0", "base concise 4k"),
         ("gsm8k", "format-fix c=0.4 s3", "rerun c=0.4 s3")]
RUN_PAIRS = [("gsm8k-nostd-c0-s1", "gsm8k-c0-s1"), ("gsm8k-nostd-c0.1-s1", "gsm8k-c0.1-s1"),
             ("gsm8k-nostd-c0.4-s1", "gsm8k-c0.4-s1"), ("gsm8k-nostd-c0.4-s1", "gsm8k-nostd-c0-s1"),
             ("gsm8k-nostd-c0.1-s1", "gsm8k-nostd-c0-s1"), ("gsm8k-c0.4-s1", "gsm8k-c0-s1"), ("gsm8k-c0.1-s1", "gsm8k-c0-s1"),
             ("gsm8k-rerun-c0.4-s3", "gsm8k-c0.4-s3"), ("gsm8k-fmtfix-c0.4-s3", "gsm8k-c0.4-s3"),
             ("gsm8k-fmtfix-c0.4-s3", "gsm8k-rerun-c0.4-s3")]
byname = {e["name"]: e for e in E}
with open(f"{OUT}/paired.tsv", "w") as fo:
    fo.write("task\tA\tB\truns_A\truns_B\tacc_diff_pts\tacc_lo\tacc_hi\ttoken_diff\ttok_lo\ttok_hi\ttoken_ratio_A_over_B\n")

    def row(task, la, lb, ea, eb):
        da = np.mean([e["acc_b"] for e in ea], 0) - np.mean([e["acc_b"] for e in eb], 0)
        dt = np.mean([e["tok_b"] for e in ea], 0) - np.mean([e["tok_b"] for e in eb], 0)
        ma, mb = mean([e["acc"] for e in ea]) - mean([e["acc"] for e in eb]), mean([e["tok"] for e in ea]) - mean([e["tok"] for e in eb])
        a, t = ci(da), ci(dt)
        fo.write("\t".join([task, la, lb, str(len(ea)), str(len(eb)), f(100 * ma), f(100 * a[0]), f(100 * a[1]), f(mb, 1),
                            f(t[0], 1), f(t[1], 1), f(mean([e["tok"] for e in ea]) / mean([e["tok"] for e in eb]), 3)]) + "\n")

    for task, a, b in PAIRS:
        if (task, a) in S and (task, b) in S:
            row(task, a, b, S[(task, a)], S[(task, b)])
    for a, b in RUN_PAIRS:
        if a in byname and b in byname:
            row(byname[a]["task"], a, b, [byname[a]], [byname[b]])

# ---------------------------------------------------------------- training cost with / without spare jobs
def ts(s):
    return time.mktime(time.strptime(s[:19], "%Y/%m/%d %H:%M:%S"))


TRAIN = [e["name"] for e in E if e["kind"] == "sweep"] + ["gsm8k-nostd-c0-s1", "gsm8k-nostd-c0.1-s1", "gsm8k-nostd-c0.4-s1",
                                                          "gsm8k-rerun-c0.4-s3", "gsm8k-fmtfix-c0.4-s3"]
setting_of = {e["name"]: (e["task"], e["setting"]) for e in E}
cost_rows = []
for run in TRAIN:
    jobs = {}
    for fpath in glob.glob(f"{N}/{run}/gpulog/*.csv"):
        job = re.search(r"-(\d+)\.csv$", fpath).group(1)
        j = jobs.setdefault(job, dict(t0=None, t1=None, psum=0.0, pn=0, usum=0.0, gpus=set()))
        host = os.path.basename(fpath).split("-")[0]
        for line in open(fpath):
            c = [x.strip() for x in line.split(",")]
            if len(c) < 7:
                continue
            try:
                t, p, u = ts(c[0]), float(c[5]), float(c[2])
            except ValueError:
                continue
            j["t0"] = t if j["t0"] is None else min(j["t0"], t); j["t1"] = t if j["t1"] is None else max(j["t1"], t)
            j["psum"] += p; j["usum"] += u; j["pn"] += 1; j["gpus"].add((host, c[1]))
    for job, j in sorted(jobs.items()):
        if not j["pn"]:
            continue
        log = f"{N}/{run}/train-{job}.log"
        steps = len(re.findall(rb"=== Step \d+", open(log, "rb").read())) if os.path.isfile(log) else None
        minutes = (j["t1"] - j["t0"] + 15) / 60
        kwh = j["psum"] / j["pn"] * len(j["gpus"]) * minutes / 60 / 1000
        cost_rows.append(dict(run=run, task=setting_of[run][0], setting=setting_of[run][1], job=job, gpus=len(j["gpus"]),
                              minutes=minutes, kwh=kwh, steps_logged=steps, spare=steps == 0,
                              mean_power_w=j["psum"] / j["pn"], mean_util_pct=j["usum"] / j["pn"]))
with open(f"{OUT}/training_cost.tsv", "w") as fo:
    fo.write("run\ttask\tsetting\tjob\tgpus\tminutes\tkwh\tsteps_logged\tspare_job\tmean_power_w_per_gpu\tmean_util_pct\n")
    for r in cost_rows:
        fo.write(f"{r['run']}\t{r['task']}\t{r['setting']}\t{r['job']}\t{r['gpus']}\t{r['minutes']:.1f}\t{r['kwh']:.2f}\t"
                 f"{r['steps_logged']}\t{int(r['spare'])}\t{r['mean_power_w']:.0f}\t{r['mean_util_pct']:.1f}\n")
agg = {}
for r in cost_rows:
    a = agg.setdefault((r["task"], r["setting"]), {})
    x = a.setdefault(r["run"], dict(min_all=0, kwh_all=0, min_tr=0, kwh_tr=0, spare=0))
    x["min_all"] += r["minutes"]; x["kwh_all"] += r["kwh"]
    if r["spare"]:
        x["spare"] += 1
    else:
        x["min_tr"] += r["minutes"]; x["kwh_tr"] += r["kwh"]
with open(f"{OUT}/training_cost_settings.tsv", "w") as fo:
    fo.write("task\tsetting\truns\truns_with_spare_job\tjob_minutes_all\tkwh_all\tjob_minutes_training_only\tkwh_training_only\n")
    tot = dict(min_all=0, kwh_all=0, min_tr=0, kwh_tr=0)
    for (task, setting), runs in agg.items():
        k = len(runs)
        fo.write(f"{task}\t{setting}\t{k}\t{sum(x['spare'] > 0 for x in runs.values())}\t"
                 f"{sum(x['min_all'] for x in runs.values()) / k:.1f}\t{sum(x['kwh_all'] for x in runs.values()) / k:.2f}\t"
                 f"{sum(x['min_tr'] for x in runs.values()) / k:.1f}\t{sum(x['kwh_tr'] for x in runs.values()) / k:.2f}\n")
        if not setting.startswith(("no-std", "rerun", "format-fix")):
            for key in tot:
                tot[key] += sum(x[key] for x in runs.values())
    fo.write(f"ALL 35 sweep runs (totals)\t\t\t\t{tot['min_all']:.0f}\t{tot['kwh_all']:.1f}\t{tot['min_tr']:.0f}\t{tot['kwh_tr']:.1f}\n")

# ---------------------------------------------------------------- config diffs against the reference run
REF = "gsm8k-c0-s1"


def cfg(run):
    c = sorted(glob.glob(f"{N}/{run}/checkpoints/step_*/config.yaml"), key=lambda p: int(re.search(r"step_(\d+)", p).group(1)))
    return open(c[-1]).read().splitlines() if c else None


def norm(lines, run):
    return [l.replace(run, "<RUN>") for l in lines]


ref = norm(cfg(REF), REF)
with open(f"{OUT}/config_diffs.tsv", "w") as fo:
    fo.write("run\tchanged_lines\tchanged_keys\n")
    for run in TRAIN:
        c = cfg(run)
        if c is None:
            fo.write(f"{run}\tno saved config\t\n"); continue
        d = [l for l in difflib.unified_diff(ref, norm(c, run), "reference:" + REF, run, lineterm="", n=0)]
        open(f"{OUT}/configs/{run}.diff", "w").write("\n".join(d) + "\n")
        ch = [l for l in d if l[:1] in "+-" and not l.startswith(("+++", "---"))]
        keys = sorted({l[1:].split(":")[0].strip() for l in ch})
        fo.write(f"{run}\t{len(ch)}\t{', '.join(keys)}\n")

json.dump(dict(bootstrap=dict(replicates=B, seed=SEED, unit="question id (all sampled answers carried together)",
                              cricket="stratified by the three question categories", interval="95% percentile",
                              note="conditional on the evaluated checkpoints; paired through shared question resamples"),
               evaluations=[dict(name=e["name"], path=e["path"]) for e in E], reference_config=REF,
               created=time.strftime("%Y-%m-%d %H:%M:%S")), open(f"{OUT}/manifest.json", "w"), indent=1)
print("done:", OUT, f"({time.time() - t0:.0f} s)")
