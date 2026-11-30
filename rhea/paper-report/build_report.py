#!/usr/bin/env python3
"""Build rl_length_sweep_report.html from data/sweep_raw.txt.

Usage:  python build_report.py
Reads   paper-report/data/sweep_raw.txt   (sections separated by lines starting with ###)
Writes  paper-report/rl_length_sweep_report.html  (single self-contained file, no external resources)

All narrative text and the hard-coded facts (earlier runs, published work, set-up) live in this
file; every number that describes the sweep is computed from the data file.
"""
import collections
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "sweep_raw.txt"
EXTRA = HERE / "data" / "sweep_extra.txt"
GSM = HERE / "data" / "gsm8k_raw.txt"
GSM_EXTRA = HERE / "data" / "gsm8k_extra.txt"
MORE = HERE / "data" / "more_raw.txt"
MORE_EXTRA = HERE / "data" / "more_extra.txt"
# Control runs of 2026-11-30 (editorial review): GSM8K without reward normalisation, an unchanged rerun and a
# format-aware reward. Collected with collect_raw.sh / collect_extra.sh in the same format as the files above.
CTRL = HERE / "data" / "ctrl_raw.txt"
CTRL_EXTRA = HERE / "data" / "ctrl_extra.txt"
VARIANT = {"nostd-": "no reward normalisation", "rerun-": "unchanged rerun", "fmtfix-": "format-aware reward"}
GSM_COEFS = ["0", "0.1", "0.4"]
GSM_SEEDS = [1, 2]
GPU_MEM_MIB = 286524
OUT = HERE / "rl_length_sweep_report.html"

COEFS = ["0", "0.1", "0.4", "1.0"]
SEEDS = [1, 2, 3]
TYPES = ["overall", "run_rate", "chase_rate", "milestone"]
GPUS_PER_NODE = 4

# ----------------------------------------------------------------------------------------------
# Hard-coded facts that are not in the data file
# ----------------------------------------------------------------------------------------------
# Earlier runs on the same task, from the project's run tracker. Scored with eval.py, not NeMo Gym.
EARLIER_RUNS = [
    {"method": "LoRA on distilled reasoning traces", "model": "Qwen3.8-27B", "steps": None,
     "gpus": 32, "hours": 4.5, "gpuh": 144, "acc0": 97.00, "acc1": 97.92, "tok0": 734, "tok1": 455,
     "scorer": "eval.py"},
    {"method": "RLVR, 100 steps", "model": "Qwen3.8-27B", "steps": 100,
     "gpus": 32, "hours": 1.33, "gpuh": 43, "acc0": 97.00, "acc1": 99.17, "tok0": 734, "tok1": 109,
     "scorer": "eval.py"},
    {"method": "RLVR, 120 steps", "model": "Qwen3.8-27B", "steps": 120,
     "gpus": 32, "hours": 1.76, "gpuh": 56, "acc0": 97.00, "acc1": 99.96, "tok0": 734, "tok1": 119,
     "scorer": "eval.py"},
    {"method": "RLVR, 60 steps", "model": "Qwen3.6-35B-A3B", "steps": 60,
     "gpus": 32, "hours": 2.65, "gpuh": 85, "acc0": 93.62, "acc1": 98.96, "tok0": 2177, "tok1": 151,
     "scorer": "eval.py"},
    # GPU-hours from the tracker; accuracy and tokens for this row are filled from the data file
    # (NeMo Gym harness) in build_data().
    {"method": "NeMo RL (GRPO), 100 steps, c = 0.4", "model": "Nemotron-3.5-Lightning-30B-A3B", "steps": 100,
     "gpus": 16, "hours": 1.62, "gpuh": 26, "hours_approx": True, "scorer": "NeMo Gym"},
]

# Answer repetition (found 2026-11-29). The doubled-answer counts of the 18 original runs are not in
# a data file: they were checked separately and are zero for all except sweep-c0.4-s2 (108 of its
# 117 wrong answers). Counts for the later runs come from data/more_raw.txt.
DOUBLED_ORIGINAL = {"sweep-c0.4-s2": 108}
# Raw-text check without the server's reasoning parser, one answer per question
# (diagnostic jobs 179185 and 179186).
RAW_TEXT_CHECK = {"gsm8k-c0.4-s3": {"acc": 91.81, "n": 1319}, "sweep-c0.4-s2": {"acc": 99.17, "n": 600}}
RAW_MULTI_FINAL = {"run": "gsm8k-c0.4-s3", "count": 1318, "of": 1319}
# Baseline runs whose evaluation had not finished when data/more_raw.txt was pulled: shown without numbers.
STILL_RUNNING = []
# A run counts as affected by answer repetition when at least REP_MIN wrong answers are a doubled correct number.
# One run (gsm8k-gated-c0.4-s2) has a single such answer out of 5,276, which can happen by chance (e.g. 11 for 1).
REP_MIN = 5
GATE_ACC, GATE_COEF, TARGET_TOKENS, CTRL_STEP = 95, 0.4, 256, 0.02

SPECDEC = {"date": "2026-11-23", "alone_tps": 36, "draft_lo": 17, "draft_hi": 25, "best_ratio": 0.70}


# ----------------------------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------------------------
def read_sections(path):
    secs, name = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("###"):
            name = line[3:].strip()
            secs[name] = []
        elif name is not None:
            secs[name].append(line)
    return secs


def read_extra(path):
    """Sections '###NAME col,col,...' followed by CSV rows -> {NAME: [dict, ...]}."""
    secs, name, cols = {}, None, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("###"):
            name, hdr = line[3:].split(None, 1)
            cols = [c.strip() for c in hdr.split(",")]
            secs[name] = []
        elif name and line.strip():
            vals = line.split(",")
            if len(vals) == len(cols):
                secs[name].append(dict(zip(cols, vals)))
    return secs


def fnum(x):
    return float(x) if x not in ("", None) else None


RANGES = {"all": (2, 60), "early": (2, 10), "late": (51, 60)}
# index of each field in the per-step rows embedded in the page (run["st"])
ST = ["step", "job", "loss", "kl", "gen", "refit", "transfer", "lpprep", "logp", "train", "tprep", "ckpt",
      "other", "inflight", "active", "idle", "total", "warm"]


def build_extra(sweep, jobs, path=EXTRA, coefs=None):
    """Per-step phase timings and per-minute GPU telemetry (data/sweep_extra.txt, data/gsm8k_extra.txt).

    Rows of runs that are not in `sweep` are ignored (e.g. seed-3 GSM8K runs that are still training).
    """
    coefs = COEFS if coefs is None else coefs
    known = {r["run"] for r in sweep}
    X = {k: [d for d in v if d["run"] in known] for k, v in read_extra(path).items()}
    steps = collections.defaultdict(dict)
    for d in X["STEPS"]:
        run, step, job = d["run"], int(d["step"]), int(d["job"])
        if step not in steps[run] or steps[run][step]["job"] <= job:
            steps[run][step] = dict(d, job=job)
    gpu = collections.defaultdict(lambda: collections.defaultdict(list))
    for d in X["GPU"]:
        gpu[d["run"]][int(d["job"])].append(d)

    step_jobs = collections.defaultdict(lambda: collections.defaultdict(list))
    job_first_step = {}
    for d in X["STEPS"]:
        step_jobs[d["run"]][int(d["job"])].append(float(d["total_s"]))
        job_first_step[int(d["job"])] = min(job_first_step.get(int(d["job"]), 10 ** 9), int(d["step"]))

    # Estimated minute at which the first logged step of a job starts. For completed jobs the step
    # times are laid end to end so that the last step ends one minute before the last GPU sample.
    # Timed-out jobs use the median offset of the completed jobs.
    offs = {}
    for run, js in gpu.items():
        for job, rows in js.items():
            if job in step_jobs[run] and jobs[job]["state"] == "COMPLETED":
                offs[job] = max(0.0, len(rows) - 1 - sum(step_jobs[run][job]) / 60)
    med_off = sorted(offs.values())[len(offs) // 2]

    for r in sweep:
        run = r["run"]
        st = []
        first_of_job = {}
        for s in sorted(steps[run]):
            first_of_job.setdefault(steps[run][s]["job"], s)
        for s in sorted(steps[run]):
            d = steps[run][s]
            v = {k: fnum(d[k]) for k in d if k not in ("run", "job", "step")}
            parts = [v["generation"], v["prepare_for_generation_total"], v["logprob_inference_prep"],
                     v["policy_and_reference_logprobs"], v["policy_training"], v["training_prep"],
                     v["checkpointing"] or 0.0]
            other = max(0.0, v["total_s"] - sum(parts))
            st.append([s, d["job"], round(v["loss"], 4), round(v["kl_err"], 4), v["generation"],
                       v["prepare_for_generation_total"], v["prepare_for_generation_transfer_and_update_weights"],
                       v["logprob_inference_prep"], v["policy_and_reference_logprobs"], v["policy_training"],
                       v["training_prep"], v["checkpointing"], round(other, 2), v["max_inflight"],
                       v["mean_active_s"], v["mean_idle_s"], v["total_s"],
                       1 if first_of_job[d["job"]] == s else 0])
        r["st"] = st
        segs = []
        for job in sorted(gpu[run]):
            rows = gpu[run][job]
            logged = step_jobs[run].get(job, [])
            off = None
            if logged:
                off = offs.get(job, min(med_off, max(0.0, len(rows) - sum(logged) / 60)))
            segs.append({
                "job": job, "t0": rows[0]["minute"], "state": jobs[job]["state"],
                "off": None if off is None else round(off, 1),
                # steps logged by this job, including steps later repeated by a resumed job
                "s0": job_first_step.get(job), "secs": [round(x, 1) for x in logged],
                "rows": [[float(d["avg_util"]), int(float(d["avg_mem_mib"])), int(float(d["peak_mem_mib"])),
                          float(d["avg_power_w"]), float(d["avg_temp_c"]), float(d["max_temp_c"])] for d in rows],
            })
        r["gpu"] = segs
        allrows = [row for sg in segs for row in sg["rows"]]
        loaded = [row for row in allrows if row[1] >= 10000]
        r["gs"] = {
            "minutes": len(allrows), "minutes_loaded": len(loaded),
            "util": mean(row[0] for row in allrows), "util_loaded": mean(row[0] for row in loaded),
            "mem_loaded": mean(row[1] for row in loaded), "peak": max(row[2] for row in allrows),
            "power": mean(row[3] for row in allrows), "power_loaded": mean(row[3] for row in loaded),
            "kwh": sum(row[3] for row in allrows) * 16 / 60 / 1000,
            "tmax": max(row[5] for row in allrows), "tavg": mean(row[4] for row in allrows),
        }
        # training jobs of this run: union of the jobs seen in the training log and the GPU log
        r["jobs"] = sorted(set(r["jobs"]) | set(gpu[run]))
        r["resumed"] = len(step_jobs[run]) > 1
        r["train_gpuh"] = sum(jobs[j]["hours"] * jobs[j]["nodes"] * GPUS_PER_NODE for j in r["jobs"])

    I = {k: i for i, k in enumerate(ST)}
    phase, gcoef, eng, health = {}, {}, {}, {}
    for c in coefs:
        rs = [r for r in sweep if r["c"] == c]
        phase[c], eng[c] = {}, {}
        for name, (a, b) in RANGES.items():
            rows = [x for r in rs for x in r["st"] if a <= x[0] <= b]

            def m(k):
                return mean((x[I[k]] or 0.0) for x in rows)

            phase[c][name] = {"gen": m("gen"), "refit": m("refit"), "transfer": m("transfer"),
                              "logp": m("lpprep") + m("logp"), "train": m("train") + m("tprep"),
                              "misc": m("ckpt") + m("other"), "total": m("total")}
            eng[c][name] = {"active": m("active"), "idle": m("idle"), "inflight": m("inflight"),
                            "busy": m("active") / (m("active") + m("idle")) * 100}
        ck = [x[I["ckpt"]] for r in rs for x in r["st"] if x[I["ckpt"]] is not None]
        phase[c]["ckpt_when_logged"] = mean(ck)
        g = [r["gs"] for r in rs]
        gcoef[c] = {k: mean(x[k] for x in g) for k in g[0]}
        gcoef[c]["peak"] = max(x["peak"] for x in g)
        gcoef[c]["tmax"] = max(x["tmax"] for x in g)
        gcoef[c]["kwh_min"] = min(x["kwh"] for x in g)
        gcoef[c]["kwh_max"] = max(x["kwh"] for x in g)
        loss = sorted(x[I["loss"]] for r in rs for x in r["st"])
        kl = sorted(x[I["kl"]] for r in rs for x in r["st"])
        health[c] = {"loss_med": loss[len(loss) // 2], "loss_min": loss[0], "loss_max": loss[-1],
                     "kl_med": kl[len(kl) // 2], "kl_min": kl[0], "kl_max": kl[-1]}
    empty = [row[3] for r in sweep for sg in r["gpu"] for row in sg["rows"] if row[1] == 0 and row[0] == 0]
    warm = [x for r in sweep for x in r["st"] if x[I["warm"]]]
    nxt = [r["st"][x[0]] for r in sweep for x in r["st"] if x[I["warm"]] and x[0] < len(r["st"])]
    # run whose generation KL error is highest over the last ten steps
    def klm(r, a, b):
        return mean(x[I["kl"]] for x in r["st"] if a <= x[0] <= b)
    top = max(sweep, key=lambda r: klm(r, 51, 60))
    others = [klm(r, 51, 60) for r in sweep if r is not top]
    klrise = {"run": top["run"], "first": klm(top, 1, 10), "last": klm(top, 51, 60),
              "others_lo": min(others), "others_hi": max(others)}
    return {"klrise": klrise, "phase": phase, "gcoef": gcoef, "eng": eng, "health": health, "ST": ST, "memMiB": GPU_MEM_MIB, "emptyPower": mean(empty),
            "warm": {"first": mean(x[I["total"]] for x in warm), "next": mean(x[I["total"]] for x in nxt),
                     "n": len(warm)}}


def tel_group(rs):
    """Phase timings, engine activity, GPU summary and health for one group of runs (one setting)."""
    I = {k: i for i, k in enumerate(ST)}
    phase, eng = {}, {}
    for name, (a, b) in RANGES.items():
        rows = [x for r in rs for x in r["st"] if a <= x[0] <= b]

        def m(k):
            return mean((x[I[k]] or 0.0) for x in rows)

        phase[name] = {"gen": m("gen"), "refit": m("refit"), "transfer": m("transfer"),
                       "logp": m("lpprep") + m("logp"), "train": m("train") + m("tprep"),
                       "misc": m("ckpt") + m("other"), "total": m("total")}
        eng[name] = {"active": m("active"), "idle": m("idle"), "inflight": m("inflight"),
                     "busy": m("active") / (m("active") + m("idle")) * 100}
    phase["ckpt_when_logged"] = mean(x[I["ckpt"]] for r in rs for x in r["st"] if x[I["ckpt"]] is not None)
    g = [r["gs"] for r in rs]
    gc = {k: mean(x[k] for x in g) for k in g[0]}
    gc["peak"] = max(x["peak"] for x in g)
    gc["tmax"] = max(x["tmax"] for x in g)
    gc["kwh_min"], gc["kwh_max"] = min(x["kwh"] for x in g), max(x["kwh"] for x in g)
    loss = sorted(x[I["loss"]] for r in rs for x in r["st"])
    kl = sorted(x[I["kl"]] for r in rs for x in r["st"])
    health = {"loss_med": loss[len(loss) // 2], "loss_min": loss[0], "loss_max": loss[-1],
              "kl_med": kl[len(kl) // 2], "kl_min": kl[0], "kl_max": kl[-1]}
    return phase, eng, gc, health


def tel_summary(runs):
    """Figures over all runs with telemetry: warm-up, KL drift, power before anything is loaded, spare jobs."""
    I = {k: i for i, k in enumerate(ST)}
    warm = [x for r in runs for x in r["st"] if x[I["warm"]]]
    nxt = [r["st"][x[0]] for r in runs for x in r["st"] if x[I["warm"]] and x[0] < len(r["st"])]

    def klm(r, a, b):
        return mean(x[I["kl"]] for x in r["st"] if a <= x[0] <= b)

    top = max(runs, key=lambda r: klm(r, 51, 60))
    others = [klm(r, 51, 60) for r in runs if r is not top]
    kl = [x[I["kl"]] for r in runs for x in r["st"]]

    def empty(rs):
        return mean(row[3] for r in rs for sg in r["gpu"] for row in sg["rows"] if row[1] == 0 and row[0] == 0)

    return {"warm": {"first": mean(x[I["total"]] for x in warm), "next": mean(x[I["total"]] for x in nxt), "n": len(warm)},
            "klrise": {"run": top["run"], "first": klm(top, 1, 10), "last": klm(top, 51, 60),
                       "others_lo": min(others), "others_hi": max(others), "n_others": len(others)},
            "kl_min": min(kl), "kl_max": max(kl), "n_steps": len(kl),
            "emptyCricket": empty([r for r in runs if r["task"] == "cricket"]),
            "emptyGsm": empty([r for r in runs if r["task"] == "gsm8k"]),
            "nostep": [[sg["job"], r["run"], len(sg["rows"]), sum(row[3] for row in sg["rows"]) * 16 / 60 / 1000]
                       for r in runs for sg in r["gpu"] if sg["off"] is None]}


def hours(hms):
    days = 0
    if "-" in hms:
        d, hms = hms.split("-", 1)
        days = int(d)
    parts = [int(p) for p in hms.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return days * 24 + h + m / 60 + s / 3600


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def stat(xs):
    xs = list(xs)
    return {"mean": mean(xs), "min": min(xs), "max": max(xs)}


def summ(s):
    """Reduce an evaluation summary to what the page needs (percentages, not fractions)."""
    out = {}
    for t in TYPES:
        if t not in s:
            continue
        o = s[t]
        # The file stores rates rounded to 5 decimals; recover the exact share from the answer count
        # so that e.g. 0.95925 of 5,276 answers is 5,061 / 5,276 = 95.92%, not 95.93%.
        ns = o["samples"]

        def pct(rate):
            return round(rate * ns) / ns * 100

        out[t] = {"acc": pct(o["accuracy"]), "tok": o["mean_tokens"], "trunc": pct(o["truncated_rate"]),
                  "pass4": o["pass@4"] * 100, "noans": pct(o["no_answer_rate"])}
    return out


def energy(e):
    if not e:
        return None
    return {"aps": e["answers_per_s"], "power": e["avg_power_w"], "mwh": e["wh_per_correct"] * 1000,
            "seconds": e["seconds"], "samples": e["power_samples"], "tps": e["tokens_per_s"],
            "wh": e["energy_wh"]}


def add_rep(r, answers=None, wrong=None, doubled=None):
    """Attach answer counts and the 'if doubled answers were counted as correct' estimate to a run."""
    o = r["sum"]["overall"]
    ns = answers if answers is not None else r["samples"]
    if wrong is None:
        wrong = ns - round(o["acc"] / 100 * ns)
    if doubled is None:
        doubled = DOUBLED_ORIGINAL.get(r["run"], 0)
    r["answers"], r["wrong"], r["doubled"] = ns, wrong, doubled
    r["adj"] = (ns - wrong + doubled) / ns * 100                     # estimate, not a measurement
    r["adj_mwh"] = r["en"]["wh"] * 1000 / (ns - wrong + doubled)     # energy per correct answer under the same estimate
    return r


def coef_stats(runs, coefs, types=False):
    out = {}
    for c in coefs:
        rs = [r for r in runs if r["c"] == c]
        d = {"n": len(rs), "seeds": [r["seed"] for r in rs], "n_doubled": sum(r["doubled"] >= REP_MIN for r in rs),
             "acc": stat(r["sum"]["overall"]["acc"] for r in rs), "adj": stat(r["adj"] for r in rs),
             "tok": stat(r["sum"]["overall"]["tok"] for r in rs), "trunc": stat(r["sum"]["overall"]["trunc"] for r in rs),
             "aps": stat(r["en"]["aps"] for r in rs), "power": stat(r["en"]["power"] for r in rs),
             "mwh": stat(r["en"]["mwh"] for r in rs), "adj_mwh": stat(r["adj_mwh"] for r in rs),
             "train_gpuh": stat(r["train_gpuh"] for r in rs),
             "step_first10": mean(row[3] for r in rs for row in r["train"] if row[0] <= 10),
             "step_last10": mean(row[3] for r in rs for row in r["train"] if row[0] > 50)}
        clean = [r for r in rs if r["doubled"] == 0]
        if clean:
            d["clean"] = {"n": len(clean), "acc": stat(r["sum"]["overall"]["acc"] for r in clean),
                          "tok": stat(r["sum"]["overall"]["tok"] for r in clean), "mwh": stat(r["en"]["mwh"] for r in clean),
                          "aps": stat(r["en"]["aps"] for r in clean)}
        if types:
            for t in TYPES[1:]:
                d[t] = stat(r["sum"][t]["acc"] for r in rs)
        out[c] = d
    return out


def build_more(path=MORE):
    """Extra seeds and adaptive baselines (data/more_raw.txt) or the control runs (data/ctrl_raw.txt). EVAL is keyed by run name."""
    secs = read_sections(path)
    ev = json.loads(next(l for l in secs["EVAL"] if l.strip()))
    rows = collections.defaultdict(dict)
    job_run = {}
    for line in secs["TRAIN"]:
        q = line.strip().split(",")
        if len(q) != 6:
            continue
        run, step, job = q[0], int(q[2]), int(q[1].split("-")[1])
        job_run[job] = run
        if step not in rows[run] or rows[run][step][0] <= job:
            rows[run][step] = (job, float(q[3]), float(q[4]), float(q[5]))
    jobs = {}
    for line in secs["JOBS"]:
        q = line.strip().split("|")
        if len(q) == 5:
            jobs[int(q[0])] = {"name": q[1], "state": q[2], "hours": hours(q[3]), "nodes": int(q[4])}
    # Attribute 4-node training jobs to runs: a job that wrote a training log belongs to that run; a
    # 4-node training job with no log that directly follows it (the chained resume job, which finds
    # the run finished or continues it) is attributed to the same run.
    run_jobs = collections.defaultdict(list)
    last = None
    tot = {"train_node_h": 0.0, "n_train_jobs": 0, "n_timeout": 0, "n_active": 0, "eval_node_h": 0.0, "n_eval_jobs": 0,
           "smoke_node_h": 0.0, "n_smoke": 0, "probe_node_h": 0.0, "n_probe": 0, "unattributed": []}
    for jid in sorted(jobs):
        j = jobs[jid]
        kind = j["name"].rsplit(".", 1)[-1]
        if kind == "train" and j["nodes"] == 4:
            run = job_run.get(jid) or (last[1] if last and jid - last[0] <= 2 else None)
            if run:
                run_jobs[run].append(jid)
                last = (jid, run)
            else:
                tot["unattributed"].append(jid)
            tot["train_node_h"] += j["hours"] * 4
            tot["n_train_jobs"] += 1
            tot["n_timeout"] += j["state"] == "TIMEOUT"
            tot["n_active"] += j["state"] in ("RUNNING", "PENDING")
        elif kind == "train":
            tot["smoke_node_h"] += j["hours"] * j["nodes"]
            tot["n_smoke"] += 1
        elif kind == "gymeval":
            tot["eval_node_h"] += j["hours"] * j["nodes"]
            tot["n_eval_jobs"] += 1
        else:
            tot["probe_node_h"] += j["hours"] * j["nodes"]
            tot["n_probe"] += 1
    tot["train_gpu_h"] = tot["train_node_h"] * GPUS_PER_NODE
    tot["eval_gpu_h"] = tot["eval_node_h"]
    tot["other_node_h"] = tot["smoke_node_h"] + tot["probe_node_h"]

    def parse(run):
        m = re.match(r"^(gsm8k-)?(sweep-|gated-|lagr-|nostd-|rerun-|fmtfix-)?c([0-9.]+)-s(\d+)$", run)
        kind = {"gated-": "gated", "lagr-": "lagr", "nostd-": "nostd", "rerun-": "repfix", "fmtfix-": "repfix"}.get(m.group(2), "fixed")
        return ("gsm8k" if m.group(1) else "cricket"), kind, m.group(3), int(m.group(4))

    runs = []
    for run, e in ev.items():
        task, kind, c, seed = parse(run)
        tj = run_jobs.get(run, [])
        r = {"run": run, "task": task, "kind": kind, "c": c, "seed": seed, "sum": summ(e["tuned"]),
             "en": energy(e["energy"]["tuned"]), "idle": e["energy"]["idle_power_w"],
             "train": [[st, rows[run][st][1], round(rows[run][st][2], 1), rows[run][st][3]] for st in sorted(rows[run])],
             "jobs": tj, "resumed": sum(1 for j in tj if j in job_run) > 1,
             "train_gpuh": sum(jobs[j]["hours"] * jobs[j]["nodes"] * GPUS_PER_NODE for j in tj),
             "job_minutes": sum(jobs[j]["hours"] for j in tj) * 60}
        add_rep(r, e["answers"], e["wrong"], e["doubled"])
        vm = re.match(r"^(?:gsm8k-)?(nostd-|rerun-|fmtfix-)", run)
        if vm:
            r["variant"] = VARIANT[vm.group(1)]
        if "controller" in e:
            r["ctrl"] = [[int(x[0]), round(x[1] * 100, 2), x[2], round(x[3], 4)] for x in e["controller"]]
        runs.append(r)
    running = []
    for run in STILL_RUNNING:
        tj = run_jobs.get(run, [])
        task, kind, c, seed = parse(run)
        running.append({"run": run, "task": task, "kind": kind, "c": c, "seed": seed, "jobs": tj,
                        "steps_logged": len(rows.get(run, {})),
                        "states": [jobs[j]["state"] for j in tj]})
    return {"runs": runs, "running": running, "totals": tot, "jobs": jobs}


def method_stats(rs):
    return {"n": len(rs), "n_doubled": sum(r["doubled"] >= REP_MIN for r in rs),
            "acc": stat(r["sum"]["overall"]["acc"] for r in rs), "adj": stat(r["adj"] for r in rs),
            "tok": stat(r["sum"]["overall"]["tok"] for r in rs), "aps": stat(r["en"]["aps"] for r in rs),
            "mwh": stat(r["en"]["mwh"] for r in rs), "power": stat(r["en"]["power"] for r in rs)}


def build_gsm8k():
    """Second task: GSM8K (data/gsm8k_raw.txt). Summaries have only the 'overall' key."""
    secs = read_sections(GSM)
    ev = json.loads(next(l for l in secs["EVAL"] if l.strip()))
    rows = collections.defaultdict(dict)
    run_jobs = collections.defaultdict(set)
    for line in secs["TRAIN"]:
        q = line.strip().split(",")
        if len(q) != 6:
            continue
        run, step, job = q[0], int(q[2]), int(q[1].split("-")[1])
        run_jobs[run].add(job)
        if step not in rows[run] or rows[run][step][0] <= job:
            rows[run][step] = (job, float(q[3]), float(q[4]), float(q[5]))
    jobs = {}
    tot = {"train_node_h": 0.0, "eval_node_h": 0.0, "other_node_h": 0.0, "n_train_jobs": 0, "n_eval_jobs": 0,
           "n_other_jobs": 0, "n_timeout": 0}
    for line in secs["JOBS"]:
        q = line.strip().split("|")
        if len(q) != 5:
            continue
        jid, name, state, h, nn = int(q[0]), q[1], q[2], hours(q[3]), int(q[4])
        jobs[jid] = {"name": name, "state": state, "hours": h, "nodes": nn}
        if name.endswith(".train"):
            tot["train_node_h"] += h * nn
            tot["n_train_jobs"] += 1
            tot["n_timeout"] += state == "TIMEOUT"
        elif name.endswith(".gymeval"):
            tot["eval_node_h"] += h * nn
            tot["n_eval_jobs"] += 1
        else:
            tot["other_node_h"] += h * nn
            tot["n_other_jobs"] += 1
    tot["train_gpu_h"] = tot["train_node_h"] * GPUS_PER_NODE
    tot["eval_gpu_h"] = tot["eval_node_h"]
    attributed = set()
    runs = []
    b = ev["gsm8k-base/gym"]
    base = {"sum": summ(b["base"]), "en": energy(b["energy"]["base"]), "idle": b["energy"]["idle_power_w"]}
    for c in GSM_COEFS:
        for sd in GSM_SEEDS:
            run = f"gsm8k-c{c}-s{sd}"
            e = ev[f"{run}/gym"]
            tj = sorted(run_jobs[run])
            attributed |= set(tj)
            runs.append({"run": run, "c": c, "seed": sd, "task": "gsm8k", "kind": "fixed", "samples": e["tuned"]["overall"]["samples"],
                         "sum": summ(e["tuned"]), "en": energy(e["energy"]["tuned"]),
                         "train": [[st, rows[run][st][1], round(rows[run][st][2], 1), rows[run][st][3]]
                                   for st in sorted(rows[run])],
                         "jobs": tj, "resumed": len(tj) > 1,
                         "first_job_last_step": max(st for st, v in rows[run].items()) if len(tj) == 1 else
                         min(st for st, v in rows[run].items() if v[0] == tj[-1]) - 1})
    gx = build_extra(runs, jobs, GSM_EXTRA, GSM_COEFS)
    for r in runs:
        attributed |= set(r["jobs"])
    tot["unattributed_train_jobs"] = sorted(j for j, v in jobs.items() if v["name"].endswith(".train") and j not in attributed)
    tot["nostep_jobs"] = [[sg["job"], r["run"]] for r in runs for sg in r["gpu"] if sg["off"] is None]
    tot["n_resumed"] = sum(r["resumed"] for r in runs)
    for r in runs:
        add_rep(r)
        r["job_minutes"] = sum(jobs[jb]["hours"] for jb in r["jobs"]) * 60
    return {"coefs": GSM_COEFS, "runs": runs, "base": base, "totals": tot,
            "gcoef": gx["gcoef"], "phase": gx["phase"], "eng": gx["eng"], "emptyPower": gx["emptyPower"]}


def build_data():
    secs = read_sections(RAW)
    ev = json.loads(next(l for l in secs["EVAL"] if l.strip()))

    # --- training logs: per run and step keep the row from the later log file ------------------
    rows = collections.defaultdict(dict)
    run_jobs = collections.defaultdict(set)
    for line in secs["TRAIN"]:
        p = line.strip().split(",")
        if len(p) != 6:
            continue
        run, log, step = p[0], p[1], int(p[2])
        job = int(log.split("-")[1])
        run_jobs[run].add(job)
        if step not in rows[run] or rows[run][step][0] <= job:
            rows[run][step] = (job, float(p[3]), float(p[4]), float(p[5]))

    # --- Slurm jobs -----------------------------------------------------------------------------
    jobs = {}
    train_node_h = eval_node_h = 0.0
    n_train = n_eval = n_timeout = 0
    for line in secs["JOBS"]:
        p = line.strip().split("|")
        if len(p) != 5:
            continue
        jid, name, state, elapsed, nn = int(p[0]), p[1], p[2], p[3], int(p[4])
        h = hours(elapsed)
        jobs[jid] = {"name": name, "state": state, "hours": h, "nodes": nn}
        if name.endswith(".train"):
            train_node_h += h * nn
            n_train += 1
            n_timeout += state == "TIMEOUT"
        else:
            eval_node_h += h * nn
            n_eval += 1

    # --- sweep runs -----------------------------------------------------------------------------
    sweep = []
    for c in COEFS:
        for s in SEEDS:
            run = f"sweep-c{c}-s{s}"
            e = ev[f"{run}/gym"]
            steps = sorted(rows[run])
            tj = sorted(run_jobs[run])
            sweep.append({
                "run": run, "c": c, "seed": s, "task": "cricket", "kind": "fixed",
                "samples": e["tuned"]["overall"]["samples"],
                "sum": summ(e["tuned"]), "en": energy(e["energy"]["tuned"]),
                "idle": e["energy"]["idle_power_w"],
                "train": [[st, rows[run][st][1], round(rows[run][st][2], 1), rows[run][st][3]] for st in steps],
                "jobs": tj, "resumed": len(tj) > 1,
                "train_gpuh": sum(jobs[j]["hours"] * jobs[j]["nodes"] * GPUS_PER_NODE for j in tj),
            })

    extra = build_extra(sweep, jobs)

    for r in sweep:
        add_rep(r)
        r["job_minutes"] = sum(jobs[jb]["hours"] for jb in r["jobs"]) * 60

    # --- extra seeds and adaptive baselines; their telemetry is in data/more_extra.txt ------------
    more = build_more()
    mr = more["runs"]
    build_extra(mr, more["jobs"], MORE_EXTRA, coefs=[])   # attaches st / gpu / gs to each run
    for r in mr:
        r["job_minutes"] = sum(more["jobs"][jb]["hours"] for jb in r["jobs"]) * 60
    order = lambda r: (COEFS.index(r["c"]), r["seed"])
    # --- control runs of 2026-11-30; same loaders, kept apart from the fixed-coefficient statistics
    ctl = build_more(CTRL)
    cr = sorted(ctl["runs"], key=lambda r: (r["kind"], r.get("variant", ""), float(r["c"])))
    build_extra(cr, ctl["jobs"], CTRL_EXTRA, coefs=[])
    for r in cr:
        r["job_minutes"] = sum(ctl["jobs"][jb]["hours"] for jb in r["jobs"]) * 60
    ck = sorted(sweep + [r for r in mr if r["task"] == "cricket" and r["kind"] == "fixed"], key=order)
    coef = coef_stats(ck, COEFS, types=True)

    # --- base, original run, other models -------------------------------------------------------
    o1, o2 = ev["nemorl-cricket-1124/gym"], ev["nemorl-cricket-1124/gym-energy"]
    base_evals = [
        {"label": "Base Nemotron, first evaluation", "sum": summ(o1["base"]), "en": None},
        {"label": "Base Nemotron, second evaluation", "sum": summ(o2["base"]), "en": energy(o2["energy"]["base"])},
    ]
    orig_evals = [
        {"label": "100-step run (c = 0.4, seed 42), first evaluation", "sum": summ(o1["tuned"]), "en": None},
        {"label": "100-step run (c = 0.4, seed 42), re-evaluation", "sum": summ(o2["tuned"]),
         "en": energy(o2["energy"]["tuned"])},
    ]
    base = {
        "acc": mean(b["sum"]["overall"]["acc"] for b in base_evals),
        "tok": mean(b["sum"]["overall"]["tok"] for b in base_evals),
        "trunc": mean(b["sum"]["overall"]["trunc"] for b in base_evals),
        "types": {t: mean(b["sum"][t]["acc"] for b in base_evals) for t in TYPES},
        "en": base_evals[1]["en"],
    }

    def arch(name, kind, method, key, en_key=None):
        e, ee = ev[key], ev[en_key or key]
        return {"name": name, "kind": kind, "method": method,
                "base": summ(e["base"]), "tuned": summ(e["tuned"]),
                "base_en": energy(ee["energy"]["base"]), "tuned_en": energy(ee["energy"]["tuned"])}

    archs = [
        arch("Nemotron-3.5-Lightning-30B-A3B", "hybrid Mamba-Transformer, mixture of experts",
             "NeMo RL (GRPO), 100 steps, c = 0.4", "nemorl-cricket-1124/gym", "nemorl-cricket-1124/gym-energy"),
        arch("Qwen3.8-27B", "hybrid linear/full attention, dense feed-forward", "RLVR, project script", "qwen38-rlvr-1114/gym"),
        arch("Qwen3.6-35B-A3B", "hybrid linear/full attention, mixture of experts", "RLVR, project script", "qwen36-rlvr-1113/gym"),
    ]

    earlier = [dict(r) for r in EARLIER_RUNS]
    earlier[-1].update(acc0=base_evals[0]["sum"]["overall"]["acc"], acc1=orig_evals[0]["sum"]["overall"]["acc"],
                       tok0=base_evals[0]["sum"]["overall"]["tok"], tok1=orig_evals[0]["sum"]["overall"]["tok"])

    totals = {"train_node_h": train_node_h, "train_gpu_h": train_node_h * GPUS_PER_NODE,
              "eval_node_h": eval_node_h, "eval_gpu_h": eval_node_h,  # 1 node, 1 GPU serves
              "n_train_jobs": n_train, "n_eval_jobs": n_eval, "n_timeout": n_timeout,
              "n_resumed": sum(r["resumed"] for r in sweep)}
    idle = [e["energy"]["idle_power_w"] for e in ev.values() if "energy" in e]

    gsm = build_gsm8k()
    gsm["ev"] = sorted(gsm["runs"] + [r for r in mr if r["task"] == "gsm8k" and r["kind"] == "fixed"], key=order)
    gsm["coef"] = coef_stats(gsm["ev"], GSM_COEFS)
    gsm["bl"] = [r for r in mr if r["task"] == "gsm8k" and r["kind"] != "fixed"]
    gsm["ctl"] = cr
    gsm["running"] = more["running"]
    bo, ben = gsm["base"]["sum"]["overall"], gsm["base"]["en"]

    def cmp_row(acc, tok, mwh, bacc, btok, bmwh):
        return {"gain": acc - bacc, "tokred": (1 - tok / btok) * 100, "efac": bmwh / mwh}

    gsm["cmp"] = {
        "cricket": {c: cmp_row(coef[c]["acc"]["mean"], coef[c]["tok"]["mean"], coef[c]["mwh"]["mean"],
                               base["acc"], base["tok"], base["en"]["mwh"]) for c in COEFS},
        "gsm8k": {c: cmp_row(gsm["coef"][c]["acc"]["mean"], gsm["coef"][c]["tok"]["mean"], gsm["coef"][c]["mwh"]["mean"],
                             bo["acc"], bo["tok"], ben["mwh"]) for c in GSM_COEFS},
        "gsm8k_adj": {c: cmp_row(gsm["coef"][c]["adj"]["mean"], gsm["coef"][c]["tok"]["mean"], gsm["coef"][c]["adj_mwh"]["mean"],
                                 bo["acc"], bo["tok"], ben["mwh"]) for c in GSM_COEFS}}
    bl = {k: [r for r in mr if r["task"] == "cricket" and r["kind"] == k] for k in ("gated", "lagr")}
    blstat = {k: method_stats(v) for k, v in bl.items()}
    blstat["fixed01"] = method_stats([r for r in ck if r["c"] == "0.1"])
    blstat["fixed04"] = method_stats([r for r in ck if r["c"] == "0.4"])
    every = ck + bl["gated"] + bl["lagr"] + gsm["ev"] + gsm["bl"] + gsm["ctl"]
    # --- telemetry aggregates per setting, over all runs (first 18 and the 17 newer ones)
    for r in every:
        r["set"] = r["c"] if r["kind"] == "fixed" else r["kind"]
    tset = []
    for task, coefs in (("cricket", COEFS), ("gsm8k", GSM_COEFS)):
        for key in coefs + ["gated", "lagr", "nostd", "repfix"]:
            rs = [r for r in every if r["task"] == task and r["set"] == key]
            if rs:
                ph, en, gc, hl = tel_group(rs)
                tset.append({"task": task, "set": key, "n": len(rs), "runs": [r["run"] for r in rs],
                             "phase": ph, "eng": en, "g": gc, "health": hl})

    def by_set(task, field, coefs):
        return {t["set"]: t[field] for t in tset if t["task"] == task and t["set"] in coefs}

    for field, key in (("phase", "phase"), ("eng", "eng"), ("g", "gcoef"), ("health", "health")):
        extra[key] = by_set("cricket", field, COEFS)
        if key != "health":
            gsm[key] = by_set("gsm8k", field, GSM_COEFS)
    ts = tel_summary(every)
    extra.update(warm=ts["warm"], klrise=ts["klrise"], emptyPower=ts["emptyCricket"])
    gsm["emptyPower"] = ts["emptyGsm"]
    rep = {"n_adapters": len(every), "affected": [r["run"] for r in every if r["doubled"] >= REP_MIN],
           "n_clean": sum(r["doubled"] == 0 for r in every), "raw": RAW_TEXT_CHECK, "multi": RAW_MULTI_FINAL}
    return {"tset": tset, "telsum": ts, "ck": ck, "bl": bl, "blstat": blstat, "rep": rep, "moreTotals": more["totals"], "ctlTotals": ctl["totals"],
            "ctrlCfg": {"gateAcc": GATE_ACC, "gateCoef": GATE_COEF, "target": TARGET_TOKENS, "step": CTRL_STEP},
            "G": gsm, "coefs": COEFS, "sweep": sweep, "coef": coef, "base": base, "baseEvals": base_evals,
            "origEvals": orig_evals, "archs": archs, "earlier": earlier, "totals": totals,
            "idle": {"min": min(idle), "max": max(idle)}, **extra}


# ----------------------------------------------------------------------------------------------
# Text tokens (@@name@@ in the template)
# ----------------------------------------------------------------------------------------------
def n(x, d=0):
    return f"{x:,.{d}f}"


def tokens_for(D):
    c, b, t = D["coef"], D["base"], D["totals"]
    k = {}
    for cc, tag in zip(COEFS, ["c0", "c01", "c04", "c10"]):
        s = c[cc]
        k[f"{tag}_acc"] = n(s["acc"]["mean"], 2)
        k[f"{tag}_acc_lo"] = n(s["acc"]["min"], 2)
        k[f"{tag}_acc_hi"] = n(s["acc"]["max"], 2)
        k[f"{tag}_acc_spread"] = n(s["acc"]["max"] - s["acc"]["min"], 2)
        k[f"{tag}_tok"] = n(s["tok"]["mean"])
        k[f"{tag}_tok_lo"] = n(s["tok"]["min"])
        k[f"{tag}_tok_hi"] = n(s["tok"]["max"])
        k[f"{tag}_mwh"] = n(s["mwh"]["mean"], 1)
        k[f"{tag}_aps"] = n(s["aps"]["mean"], 1)
        k[f"{tag}_power"] = n(s["power"]["mean"])
        k[f"{tag}_gpuh"] = n(s["train_gpuh"]["mean"], 1)
        k[f"{tag}_step_first"] = n(s["step_first10"])
        k[f"{tag}_step_last"] = n(s["step_last10"])
        k[f"{tag}_trunc"] = n(s["trunc"]["mean"], 2)
    ps = [r["en"]["samples"] for r in D["ck"]]
    k["ps_lo"], k["ps_hi"] = str(min(ps)), str(max(ps))
    k["base_acc"] = n(b["acc"], 1)
    k["base_acc2"] = n(b["acc"], 2)
    k["base_tok"] = n(round(b["tok"] / 5) * 5)
    k["base_trunc"] = n(b["trunc"], 1)
    k["base_mwh"] = n(b["en"]["mwh"], 1)
    k["base_aps"] = n(b["en"]["aps"], 1)
    k["base_power"] = n(b["en"]["power"])
    k["b1_acc"], k["b2_acc"] = (n(e["sum"]["overall"]["acc"], 2) for e in D["baseEvals"])
    k["b1_tok"], k["b2_tok"] = (n(e["sum"]["overall"]["tok"]) for e in D["baseEvals"])
    k["b1_trunc"], k["b2_trunc"] = (n(e["sum"]["overall"]["trunc"], 2) for e in D["baseEvals"])
    k["o1_acc"], k["o2_acc"] = (n(e["sum"]["overall"]["acc"], 2) for e in D["origEvals"])
    k["o1_tok"], k["o2_tok"] = (n(e["sum"]["overall"]["tok"]) for e in D["origEvals"])
    k["c0_shorter"] = n((1 - c["0"]["tok"]["mean"] / b["tok"]) * 100)
    k["train_node_h"] = n(t["train_node_h"], 1)
    k["train_gpu_h"] = n(t["train_gpu_h"])
    k["eval_gpu_h"] = n(t["eval_gpu_h"], 1)
    k["n_train_jobs"] = str(t["n_train_jobs"])
    k["n_eval_jobs"] = str(t["n_eval_jobs"])
    k["n_timeout"] = str(t["n_timeout"])
    k["n_resumed"] = str(t["n_resumed"])
    k["gpuh_per_run"] = n(t["train_gpu_h"] / len(D["sweep"]), 1)
    s2 = next(r for r in D["sweep"] if r["run"] == "sweep-c0.4-s2")["sum"]
    k["s2_mile"] = n(s2["milestone"]["acc"], 2)
    k["s2_rr"] = n(s2["run_rate"]["acc"], 2)
    k["s2_cr"] = n(s2["chase_rate"]["acc"], 2)
    k["s2_all"] = n(s2["overall"]["acc"], 2)
    q38, q36 = D["archs"][1], D["archs"][2]
    for tag, a in (("q38", q38), ("q36", q36)):
        k[f"{tag}_acc0"] = n(a["base"]["overall"]["acc"], 2)
        k[f"{tag}_acc1"] = n(a["tuned"]["overall"]["acc"], 2)
        k[f"{tag}_tok0"] = n(a["base"]["overall"]["tok"])
        k[f"{tag}_tok1"] = n(a["tuned"]["overall"]["tok"])
    k["q36_mile0"] = n(q36["base"]["milestone"]["acc"], 2)
    k["q36_mile1"] = n(q36["tuned"]["milestone"]["acc"], 2)
    cap = D["memMiB"]
    k["cap_gib"] = n(cap / 1024, 1)
    for cc, tag in zip(COEFS, ["c0", "c01", "c04", "c10"]):
        for rng in RANGES:
            ph, en = D["phase"][cc][rng], D["eng"][cc][rng]
            k[f"ph_{tag}_{rng}_gen"] = n(ph["gen"], 1)
            k[f"ph_{tag}_{rng}_refit"] = n(ph["refit"], 1)
            k[f"ph_{tag}_{rng}_train"] = n(ph["train"], 1)
            k[f"ph_{tag}_{rng}_logp"] = n(ph["logp"], 1)
            k[f"ph_{tag}_{rng}_total"] = n(ph["total"], 1)
            k[f"ph_{tag}_{rng}_genp"] = n(ph["gen"] / ph["total"] * 100)
            k[f"ph_{tag}_{rng}_refitp"] = n(ph["refit"] / ph["total"] * 100)
            k[f"ph_{tag}_{rng}_trainp"] = n(ph["train"] / ph["total"] * 100)
            k[f"eng_{tag}_{rng}_busy"] = n(en["busy"])
            k[f"eng_{tag}_{rng}_active"] = n(en["active"], 1)
            k[f"eng_{tag}_{rng}_idle"] = n(en["idle"], 1)
            k[f"eng_{tag}_{rng}_inflight"] = n(en["inflight"])
        g = D["gcoef"][cc]
        k[f"g_{tag}_util"] = n(g["util"], 1)
        k[f"g_{tag}_util_loaded"] = n(g["util_loaded"], 1)
        k[f"g_{tag}_mem_gib"] = n(g["mem_loaded"] / 1024, 1)
        k[f"g_{tag}_mem_pct"] = n(g["mem_loaded"] / cap * 100, 1)
        k[f"g_{tag}_peak_gib"] = n(g["peak"] / 1024, 1)
        k[f"g_{tag}_peak_pct"] = n(g["peak"] / cap * 100, 1)
        k[f"g_{tag}_power"] = n(g["power"])
        k[f"g_{tag}_kwh"] = n(g["kwh"], 1)
        k[f"g_{tag}_kwh_lo"] = n(g["kwh_min"], 1)
        k[f"g_{tag}_kwh_hi"] = n(g["kwh_max"], 1)
        k[f"g_{tag}_tmax"] = n(g["tmax"])
        k[f"g_{tag}_minutes"] = n(g["minutes"])
        h = D["health"][cc]
        k[f"loss_{tag}_med"] = f"{h['loss_med']:.3f}" if abs(h["loss_med"]) < 0.1 else n(h["loss_med"], 2)
        k[f"loss_{tag}_max"] = n(h["loss_max"], 2)
    allph = [D["phase"][cc][rng] for cc in COEFS for rng in RANGES]
    infl = [D["eng"][cc]["all"]["inflight"] for cc in COEFS]
    k["infl_lo"], k["infl_hi"] = n(min(infl)), n(max(infl))
    k["refit_lo"] = n(min(x["refit"] for x in allph), 1)
    k["refit_hi"] = n(max(x["refit"] for x in allph), 1)
    k["transfer"] = n(mean(x["transfer"] for x in allph), 1)
    early = [D["phase"][cc]["early"]["gen"] for cc in COEFS]
    k["gen_early_lo"], k["gen_early_hi"] = n(min(early)), n(max(early))
    k["kl_min"] = f"{min(D['health'][cc]['kl_min'] for cc in COEFS):.4f}"
    k["kl_max"] = f"{max(D['health'][cc]['kl_max'] for cc in COEFS):.4f}"
    k["kl_med_lo"] = f"{min(D['health'][cc]['kl_med'] for cc in COEFS):.4f}"
    k["kl_med_hi"] = f"{max(D['health'][cc]['kl_med'] for cc in COEFS):.4f}"
    k["kl_min"], k["kl_max"] = f"{D['telsum']['kl_min']:.4f}", f"{D['telsum']['kl_max']:.4f}"
    k["kl_med_lo"] = f"{min(t_['health']['kl_med'] for t_ in D['tset']):.4f}"
    k["kl_med_hi"] = f"{max(t_['health']['kl_med'] for t_ in D['tset']):.4f}"
    k["kl_steps"] = n(D["telsum"]["n_steps"])
    k["klr_n_others"] = str(D["klrise"]["n_others"])
    kr = D["klrise"]
    k["klr_run"] = kr["run"]
    k["klr_first"], k["klr_last"] = f"{kr['first']:.4f}", f"{kr['last']:.4f}"
    k["klr_olo"], k["klr_ohi"] = f"{kr['others_lo']:.4f}", f"{kr['others_hi']:.4f}"
    k["warm_first"], k["warm_next"], k["warm_n"] = n(D["warm"]["first"]), n(D["warm"]["next"]), str(D["warm"]["n"])
    k["empty_power"] = n(D["emptyPower"])
    k["ckpt_s"] = n(mean(D["phase"][cc]["ckpt_when_logged"] for cc in COEFS), 1)
    G = D["G"]
    gb = G["base"]["sum"]["overall"]
    k["gs_base_acc"], k["gs_base_tok"], k["gs_base_trunc"] = n(gb["acc"], 2), n(gb["tok"]), n(gb["trunc"], 2)
    k["gs_base_mwh"], k["gs_base_aps"] = n(G["base"]["en"]["mwh"], 1), n(G["base"]["en"]["aps"], 1)
    ev = G["ev"]

    def lst(vals, d=2):
        v = [n(x, d) for x in vals]
        return ", ".join(v[:-1]) + " and " + v[-1]

    for cc, tag in zip(GSM_COEFS, ["c0", "c01", "c04"]):
        rs = [r for r in ev if r["c"] == cc]
        st, cm, ca = G["coef"][cc], G["cmp"]["gsm8k"][cc], G["cmp"]["gsm8k_adj"][cc]
        k[f"gs_{tag}_acc"] = n(st["acc"]["mean"], 2)
        k[f"gs_{tag}_adj"] = n(st["adj"]["mean"], 2)
        k[f"gs_{tag}_accs"] = lst(r["sum"]["overall"]["acc"] for r in rs)
        k[f"gs_{tag}_tok"] = n(st["tok"]["mean"])
        k[f"gs_{tag}_toks"] = lst((r["sum"]["overall"]["tok"] for r in rs), 0)
        k[f"gs_{tag}_mwh"] = n(st["mwh"]["mean"], 1)
        k[f"gs_{tag}_gain"] = ("+" if cm["gain"] >= 0 else "&minus;") + n(abs(cm["gain"]), 2)
        k[f"gs_{tag}_gain_adj"] = ("+" if ca["gain"] >= 0 else "&minus;") + n(abs(ca["gain"]), 2)
        k[f"gs_{tag}_ratio"] = n(gb["tok"] / st["tok"]["mean"], 1)
        k[f"gs_{tag}_tokred"] = n(cm["tokred"])
        k[f"gs_{tag}_efac"] = n(cm["efac"], 1)
        k[f"gs_{tag}_efac_adj"] = n(ca["efac"], 1)
        cl = st["clean"]
        k[f"gs_{tag}_clean_n"] = str(cl["n"])
        k[f"gs_{tag}_clean_acc"] = n(cl["acc"]["mean"], 2)
        k[f"gs_{tag}_clean_tok"] = n(cl["tok"]["mean"])
        k[f"gs_{tag}_clean_mwh"] = n(cl["mwh"]["mean"], 1)
        k[f"gs_{tag}_clean_mwhs"] = lst((r["en"]["mwh"] for r in rs if r["doubled"] == 0), 1)
        k[f"gs_{tag}_clean_ratio"] = n(gb["tok"] / cl["tok"]["mean"], 1)
        k[f"gs_{tag}_clean_efac"] = n(G["base"]["en"]["mwh"] / cl["mwh"]["mean"], 1)
        k[f"gs_{tag}_aps"] = n(st["aps"]["mean"], 1)
    clean = [r for r in ev if r["doubled"] == 0]
    lenclean = [r for r in clean if r["c"] != "0"]
    k["gs_n_ev"], k["gs_n_clean"], k["gs_n_lenclean"] = str(len(ev)), str(len(clean)), str(len(lenclean))
    k["gs_acc_lo"] = n(min(r["sum"]["overall"]["acc"] for r in clean), 2)
    k["gs_acc_hi"] = n(max(r["sum"]["overall"]["acc"] for r in clean), 2)
    k["gs_len_clean_lo"] = n(min(r["sum"]["overall"]["acc"] for r in lenclean), 2)
    k["gs_len_clean_hi"] = n(max(r["sum"]["overall"]["acc"] for r in lenclean), 2)
    rgain = [r["sum"]["overall"]["acc"] - gb["acc"] for r in clean]
    k["gs_rgain_lo"], k["gs_rgain_hi"] = n(min(rgain), 2), n(max(rgain), 2)
    adjm = [G["coef"][cc]["adj"]["mean"] for cc in GSM_COEFS]
    k["gs_adj_spread"] = n(max(adjm) - min(adjm), 2)
    k["gs_trunc_max"] = n(max(r["sum"]["overall"]["trunc"] for r in ev), 2)
    k["gs_err_lo"] = n(100 - max(r["sum"]["overall"]["acc"] for r in clean), 2)
    k["gs_err_hi"] = n(100 - min(r["sum"]["overall"]["acc"] for r in clean), 2)
    k["gs_base_acc1"] = n(gb["acc"], 1)
    k["gs_base_tok_ratio"] = n(1 / (gb["trunc"] / 100))

    # --- cricket: extra seeds, baselines
    ck = D["ck"]
    k["n_ck"] = str(len(ck))
    for cc, tag in zip(COEFS, ["c0", "c01", "c04", "c10"]):
        k[f"{tag}_n"] = str(c[cc]["n"])
        k[f"{tag}_adj"] = n(c[cc]["adj"]["mean"], 2)
        k[f"{tag}_adj_lo"], k[f"{tag}_adj_hi"] = n(c[cc]["adj"]["min"], 2), n(c[cc]["adj"]["max"], 2)
        k[f"{tag}_gap"] = n(c["0"]["acc"]["mean"] - c[cc]["acc"]["mean"], 2)
    for key, tag in (("gated", "bg"), ("lagr", "bl"), ("fixed01", "bf1"), ("fixed04", "bf4")):
        st = D["blstat"][key]
        k[f"{tag}_n"] = str(st["n"])
        k[f"{tag}_acc"] = n(st["acc"]["mean"], 2)
        k[f"{tag}_acc_lo"], k[f"{tag}_acc_hi"] = n(st["acc"]["min"], 2), n(st["acc"]["max"], 2)
        k[f"{tag}_adj"] = n(st["adj"]["mean"], 2)
        k[f"{tag}_tok"] = n(st["tok"]["mean"])
        k[f"{tag}_tok_lo"], k[f"{tag}_tok_hi"] = n(st["tok"]["min"]), n(st["tok"]["max"])
        k[f"{tag}_mwh"] = n(st["mwh"]["mean"], 1)
        k[f"{tag}_aps"] = n(st["aps"]["mean"], 1)
    lg, gt_ = D["bl"]["lagr"], D["bl"]["gated"]
    peaks = [max(r["ctrl"], key=lambda x: x[3]) for r in lg]
    k["l_peak_lo"], k["l_peak_hi"] = n(min(x[3] for x in peaks), 2), n(max(x[3] for x in peaks), 2)
    k["l_peak_s_lo"], k["l_peak_s_hi"] = str(min(x[0] for x in peaks)), str(max(x[0] for x in peaks))
    cross = [next(x[0] for x in r["ctrl"] if x[2] < TARGET_TOKENS) for r in lg]
    k["l_cross_lo"], k["l_cross_hi"] = str(min(cross)), str(max(cross))
    k["l_final_lo"], k["l_final_hi"] = n(min(r["ctrl"][-1][3] for r in lg), 2), n(max(r["ctrl"][-1][3] for r in lg), 2)
    k["l_ftok_lo"], k["l_ftok_hi"] = n(min(r["ctrl"][-1][2] for r in lg)), n(max(r["ctrl"][-1][2] for r in lg))
    last10 = [mean(x[2] for x in r["ctrl"][-10:]) for r in lg]
    k["l_l10_lo"], k["l_l10_hi"] = n(min(last10)), n(max(last10))
    dec = CTRL_STEP * (TARGET_TOKENS - mean(last10)) / TARGET_TOKENS
    k["l_l10_mean"] = n(mean(last10))
    k["l_dec"] = n(dec, 3)
    k["l_steps_zero"] = n(mean(r["ctrl"][-1][3] for r in lg) / dec)
    k["l_ev_tok_lo"], k["l_ev_tok_hi"] = n(min(r["sum"]["overall"]["tok"] for r in lg)), n(max(r["sum"]["overall"]["tok"] for r in lg))
    first_on = [next(x[0] for x in r["ctrl"] if x[3] > 0) for r in gt_]
    steps_on = [sum(1 for x in r["ctrl"] if x[3] > 0) for r in gt_]
    k["g_on_lo"], k["g_on_hi"] = str(min(first_on)), str(max(first_on))
    k["g_steps_lo"], k["g_steps_hi"] = str(min(steps_on)), str(max(steps_on))
    gg = G["bl"][0]
    k["gg_run"] = gg["run"]
    k["gg_acc"], k["gg_tok"] = n(gg["sum"]["overall"]["acc"], 2), n(gg["sum"]["overall"]["tok"])
    k["gg_mwh"], k["gg_aps"] = n(gg["en"]["mwh"], 1), n(gg["en"]["aps"], 1)
    k["gg_on"] = str(sum(1 for x in gg["ctrl"] if x[3] > 0))
    k["gg_first"] = str(next(x[0] for x in gg["ctrl"] if x[3] > 0))
    k["n_running"] = str(len(G["running"]))
    k["running_list"] = ", ".join("<code>%s</code>" % r["run"] for r in G["running"])

    # --- answer repetition
    rp = D["rep"]
    k["n_adapters"], k["n_clean"], k["n_affected"] = str(rp["n_adapters"]), str(rp["n_clean"]), str(len(rp["affected"]))
    every = ck + gt_ + lg + ev + G["bl"]
    byname = {r["run"]: r for r in every}
    for tag, run in (("s2", "sweep-c0.4-s2"), ("g3", "gated-c0.4-s3"), ("q01", "gsm8k-c0.1-s3"), ("q04", "gsm8k-c0.4-s3")):
        r = byname[run]
        k[f"rp_{tag}_dbl"], k[f"rp_{tag}_wrong"], k[f"rp_{tag}_n"] = n(r["doubled"]), n(r["wrong"]), n(r["answers"])
        k[f"rp_{tag}_acc"], k[f"rp_{tag}_adj"] = n(r["sum"]["overall"]["acc"], 2), n(r["adj"], 2)
    assert sorted(rp["affected"]) == sorted(["sweep-c0.4-s2", "gated-c0.4-s3", "gsm8k-c0.1-s3", "gsm8k-c0.4-s3"]), rp["affected"]
    k["raw_q04"], k["raw_q04_n"] = n(RAW_TEXT_CHECK["gsm8k-c0.4-s3"]["acc"], 2), n(RAW_TEXT_CHECK["gsm8k-c0.4-s3"]["n"])
    k["raw_s2"], k["raw_s2_n"] = n(RAW_TEXT_CHECK["sweep-c0.4-s2"]["acc"], 2), n(RAW_TEXT_CHECK["sweep-c0.4-s2"]["n"])
    k["raw_multi"], k["raw_multi_of"] = n(RAW_MULTI_FINAL["count"]), n(RAW_MULTI_FINAL["of"])
    k["v_trunc_max"] = n(max(r["sum"]["overall"]["trunc"] for r in every), 2)

    # --- value / conclusion figures (recomputed, not typed in)
    cm_ = [c[cc]["acc"]["mean"] for cc in COEFS]
    k["v_ck_lo"], k["v_ck_hi"] = n(min(cm_), 2), n(max(cm_), 2)
    gh = [c[cc]["train_gpuh"]["mean"] for cc in COEFS]
    k["v_gpuh_lo"], k["v_gpuh_hi"] = n(min(gh)), n(max(gh))
    ap = [c[cc]["aps"]["mean"] for cc in COEFS]
    k["v_aps_lo"], k["v_aps_hi"] = n(min(ap), 1), n(max(ap), 1)
    k["v_c01_ratio"] = n(c["0"]["tok"]["mean"] / c["0.1"]["tok"]["mean"], 1)
    k["v_c01_base_ratio"] = n(b["tok"] / c["0.1"]["tok"]["mean"], 1)
    k["v_c01_efac"] = n(b["en"]["mwh"] / c["0.1"]["mwh"]["mean"], 1)
    k["v_c10_efac"] = n(b["en"]["mwh"] / c["1.0"]["mwh"]["mean"], 1)
    ut = [D["gcoef"][cc]["util"] for cc in COEFS]
    k["v_util_lo"], k["v_util_hi"] = n(min(ut)), n(max(ut))
    k["c01_acc1"], k["c01_aps1"] = n(c["0.1"]["acc"]["mean"], 1), n(c["0.1"]["aps"]["mean"], 1)
    k["v_hw_share"] = n(b["en"]["aps"] / c["0.1"]["aps"]["mean"] * 100)
    k["v_aps_x"] = n(c["0.1"]["aps"]["mean"] / b["en"]["aps"], 1)
    k["v_kwh_base"], k["v_kwh_c01"], k["v_kwh_c10"] = n(b["en"]["mwh"]), n(c["0.1"]["mwh"]["mean"]), n(c["1.0"]["mwh"]["mean"])
    k["v_gkwh_base"] = n(G["base"]["en"]["mwh"])
    k["v_gkwh_c01"], k["v_gkwh_c04"] = n(G["coef"]["0.1"]["clean"]["mwh"]["mean"]), n(G["coef"]["0.4"]["clean"]["mwh"]["mean"])
    save = b["en"]["mwh"] - c["0.1"]["mwh"]["mean"]
    kwh01 = D["gcoef"]["0.1"]["kwh"]
    answers = kwh01 * 1e6 / save
    k["v_save"], k["v_kwh01"] = n(save), n(kwh01)
    k["v_kwh01_n"] = str(c["0.1"]["n"])
    k["v_payback"] = n(round(answers, -4))
    k["v_payback_h"] = n(answers / (c["0.1"]["aps"]["mean"] * c["0.1"]["acc"]["mean"] / 100) / 3600)
    k["v_cut_ck"] = n(100 / b["trunc"])
    k["v_cut_gs"] = n(100 / gb["trunc"])

    # --- compute totals: extra seeds and baselines
    mt = D["moreTotals"]
    k["mt_train_jobs"], k["mt_timeout"], k["mt_active"] = str(mt["n_train_jobs"]), str(mt["n_timeout"]), str(mt["n_active"])
    k["mt_node_h"], k["mt_gpu_h"] = n(mt["train_node_h"], 1), n(mt["train_gpu_h"])
    k["mt_eval_jobs"], k["mt_eval_gpu_h"] = str(mt["n_eval_jobs"]), n(mt["eval_gpu_h"], 1)
    k["mt_smoke"], k["mt_smoke_h"] = str(mt["n_smoke"]), n(mt["smoke_node_h"], 1)
    k["mt_probe"], k["mt_probe_h"] = str(mt["n_probe"]), n(mt["probe_node_h"], 1)
    k["mt_runs"] = str(len(every) - len(D["sweep"]) - len(G["runs"]))
    gt = G["totals"]
    k["gs_train_gpu_h"], k["gs_train_node_h"] = n(gt["train_gpu_h"]), n(gt["train_node_h"], 1)
    k["gs_eval_gpu_h"] = n(gt["eval_gpu_h"], 1)
    k["gs_n_train_jobs"], k["gs_n_eval_jobs"], k["gs_n_timeout"] = str(gt["n_train_jobs"]), str(gt["n_eval_jobs"]), str(gt["n_timeout"])
    k["gs_resumed_runs"] = ", ".join(r["run"] for r in G["runs"] if r["resumed"])
    notes = ["Job %d of <code>%s</code> appears in the job list and the GPU log but logged no training steps; it is counted in the compute total and in that run's energy." % (j, r)
             for j, r in gt["nostep_jobs"]]
    if gt["unattributed_train_jobs"]:
        notes.append("Training job(s) %s appear in the job list but in no training or GPU log; they are counted in the compute total."
                     % ", ".join(str(j) for j in gt["unattributed_train_jobs"]))
    k["gs_unattr"] = " ".join(notes)
    ct = D["ctlTotals"]      # control runs of 2026-11-30: their one-node control evaluations are counted under "probe"
    k["all_train_gpu_h"] = n(t["train_gpu_h"] + gt["train_gpu_h"] + mt["train_gpu_h"] + ct["train_gpu_h"])
    k["all_node_h"] = n(t["train_node_h"] + gt["train_node_h"] + mt["train_node_h"] + ct["train_node_h"])
    k["all_eval_gpu_h"] = n(t["eval_gpu_h"] + gt["eval_gpu_h"] + mt["eval_gpu_h"] + ct["eval_gpu_h"] + ct["probe_node_h"], 1)
    k["all_train_jobs"] = str(t["n_train_jobs"] + gt["n_train_jobs"] + mt["n_train_jobs"] + ct["n_train_jobs"])
    k["all_eval_jobs"] = str(t["n_eval_jobs"] + gt["n_eval_jobs"] + mt["n_eval_jobs"] + ct["n_eval_jobs"] + ct["n_probe"])
    k["ctl_train_gpu_h"], k["ctl_n_probe"] = n(ct["train_gpu_h"]), str(ct["n_probe"])
    k["ctl_kwh"] = n(sum(r["gs"]["kwh"] for r in G["ctl"]))
    k["all_runs"] = str(rp["n_adapters"])
    cc_ = D["G"]["cmp"]["cricket"]
    for cc, tag in zip(COEFS, ["c0", "c01", "c04", "c10"]):
        k[f"ck_{tag}_gain"] = n(cc_[cc]["gain"], 2)
        k[f"ck_{tag}_efac"] = n(cc_[cc]["efac"], 1)
        k[f"ck_{tag}_tokred"] = n(cc_[cc]["tokred"])
    # --- GPU telemetry across all runs of both tasks
    ck_runs = ck + gt_ + lg                 # all 22 cricket runs
    gs_runs = ev + G["bl"] + G["ctl"]       # all 18 GSM8K runs (13 sweep runs and 5 control runs)
    allr = ck_runs + gs_runs
    # --- one table with every run: data used, time, GPU utilisation, memory, power, energy, result
    def run_rows(runs, task, train_rows, eval_q):
        out = []
        for r in runs:
            g, o = r["gs"], r["sum"]["overall"]
            coef_txt = {"fixed": r["c"], "gated": "0.4, gated", "lagr": "controller", "nostd": r["c"] + ", no normalisation",
                        "repfix": r["c"] + ", " + r.get("variant", "")}[r["kind"]]
            out.append(
                "<tr><td>%s</td><td><code>%s</code></td><td class=num>%s</td><td class=num>%s</td><td class=num>%s</td>"
                "<td class=num>3,840 / 30,720</td><td class=num>%s &times; 4</td><td class=num>%d</td><td class=num>%s</td>"
                "<td class=num>%s</td><td class=num>%s</td><td class=num>%s</td><td class=num>%s</td><td class=num>%s</td>"
                "<td class=num>%s</td><td class=num>%s</td><td class=num>%s%%</td><td class=num>%s</td></tr>"
                % (task, r["run"], coef_txt, r["seed"], train_rows, eval_q, len(r["jobs"]), n(g["minutes"]),
                   n(g["minutes"] * 16 / 60, 1), n(g["util"], 1), n(g["mem_loaded"] / 1024, 1), n(g["peak"] / 1024, 1),
                   n(g["power"]), n(g["power"] * 16 / 1000, 2), n(g["kwh"], 1), n(o["acc"], 2), n(o["tok"])))
        return out
    k["runs_table"] = chr(10).join(run_rows(ck_runs, "Cricket", "458,702", "600")
                                + run_rows(gs_runs, "GSM8K", "7,473", "1,319"))
    k["n_tel"], k["n_ck_tel"], k["n_gs_tel"] = str(len(allr)), str(len(ck_runs)), str(len(gs_runs))
    ns = D["telsum"]["nostep"]
    k["n_nostep"] = str(len(ns))
    k["nostep_min_lo"], k["nostep_min_hi"] = str(min(x[2] for x in ns)), str(max(x[2] for x in ns))
    k["nostep_kwh_lo"], k["nostep_kwh_hi"] = n(min(x[3] for x in ns), 1), n(max(x[3] for x in ns), 1)
    k["nostep_kwh_sum"] = n(sum(x[3] for x in ns), 1)
    k["n_two_jobs"] = str(sum(1 for r in allr if len(r["jobs"]) > 1))
    k["n_resumed_all"] = str(sum(1 for r in allr if r["resumed"]))
    for t_ in D["tset"]:
        if t_["set"] in ("gated", "lagr"):
            tag = ("ck" if t_["task"] == "cricket" else "gs") + "_" + t_["set"]
            g = t_["g"]
            k[f"xb_{tag}_n"] = str(t_["n"])
            k[f"xb_{tag}_power"] = n(g["power"])
            k[f"xb_{tag}_util"] = n(g["util"], 1)
            k[f"xb_{tag}_mem"] = n(g["mem_loaded"] / 1024, 1)
            k[f"xb_{tag}_kwh"] = n(g["kwh"], 1)
            k[f"xb_{tag}_kwh_lo"], k[f"xb_{tag}_kwh_hi"] = n(g["kwh_min"], 1), n(g["kwh_max"], 1)
            k[f"xb_{tag}_min"] = n(g["minutes"])
            k[f"xb_{tag}_late"] = n(t_["phase"]["late"]["total"], 1)
            k[f"xb_{tag}_late_gen"] = n(t_["phase"]["late"]["gen"], 1)
            k[f"xb_{tag}_busy"] = n(t_["eng"]["late"]["busy"])
    for cc, tag in zip(COEFS, ["c0", "c01", "c04", "c10"]):
        k[f"g_{tag}_n"] = str(next(t_["n"] for t_ in D["tset"] if t_["task"] == "cricket" and t_["set"] == cc))
    k["rt_minutes"] = n(sum(r["gs"]["minutes"] for r in allr))
    k["rt_gpuh"] = n(sum(r["gs"]["minutes"] for r in allr) * 16 / 60)

    def rng(runs, f, d=0):
        v = [f(r["gs"]) for r in runs]
        return n(min(v), d), n(max(v), d)

    for tag, runs in (("ck", ck_runs), ("gs", gs_runs), ("all", allr)):
        k[f"x_{tag}_pw_lo"], k[f"x_{tag}_pw_hi"] = rng(runs, lambda g: g["power"])
        k[f"x_{tag}_ut_lo"], k[f"x_{tag}_ut_hi"] = rng(runs, lambda g: g["util"], 1)
        k[f"x_{tag}_utl_lo"], k[f"x_{tag}_utl_hi"] = rng(runs, lambda g: g["util_loaded"], 1)
        k[f"x_{tag}_kw_lo"], k[f"x_{tag}_kw_hi"] = rng(runs, lambda g: g["power"] * 16 / 1000, 2)
        k[f"x_{tag}_pk_lo"], k[f"x_{tag}_pk_hi"] = rng(runs, lambda g: g["peak"] / 1024, 1)
        k[f"x_{tag}_pkp_lo"], k[f"x_{tag}_pkp_hi"] = rng(runs, lambda g: g["peak"] / cap * 100, 1)
        k[f"x_{tag}_pw_mean"] = n(mean(r["gs"]["power"] for r in runs))
        k[f"x_{tag}_ut_mean"] = n(mean(r["gs"]["util"] for r in runs), 1)
    for cc, tag in zip(GSM_COEFS, ["c0", "c01", "c04"]):
        g = G["gcoef"][cc]
        k[f"xg_{tag}_power"] = n(g["power"])
        k[f"xg_{tag}_util"] = n(g["util"], 1)
        k[f"xg_{tag}_mem"] = n(g["mem_loaded"] / 1024, 1)
        k[f"xg_{tag}_kwh"] = n(g["kwh"], 1)
        k[f"xg_{tag}_min"] = n(g["minutes"])
    hi = max(allr, key=lambda r: r["gs"]["kwh"])
    lo = min(allr, key=lambda r: r["gs"]["kwh"])
    for tag, r in (("hi", hi), ("lo", lo)):
        k[f"x_e{tag}_run"] = r["run"]
        k[f"x_e{tag}_kwh"] = n(r["gs"]["kwh"], 1)
        k[f"x_e{tag}_min"] = str(r["gs"]["minutes"])
        k[f"x_e{tag}_pw"] = n(r["gs"]["power"])
    k["x_e_ratio"] = n(hi["gs"]["kwh"] / lo["gs"]["kwh"], 1)
    k["x_min_ratio"] = n(hi["gs"]["minutes"] / lo["gs"]["minutes"], 1)
    k["x_pw_ratio"] = n(hi["gs"]["power"] / lo["gs"]["power"], 2)
    k["x_gs_empty"] = n(G["emptyPower"])
    k["x_idle_share"] = n(mean([D["emptyPower"], G["emptyPower"]]) / mean(r["gs"]["power"] for r in allr) * 100)
    k["x_all_kwh"] = n(sum(r["gs"]["kwh"] for r in allr))
    k["x_ck_kwh"] = n(sum(r["gs"]["kwh"] for r in ck_runs))
    # compute table by task (from the GPU logs: job minutes x 16 GPUs)
    for tag, runs in (("ck", ck_runs), ("gs", gs_runs)):
        mins = sum(r["gs"]["minutes"] for r in runs)
        k[f"ct_{tag}_runs"] = str(len(runs))
        k[f"ct_{tag}_jobs"] = str(sum(len(r["jobs"]) for r in runs))
        k[f"ct_{tag}_node_h"] = n(mins * 4 / 60, 1)
        k[f"ct_{tag}_gpu_h"] = n(mins * 16 / 60)
        k[f"ct_{tag}_kwh"] = n(sum(r["gs"]["kwh"] for r in runs))
    allmins = sum(r["gs"]["minutes"] for r in ck_runs + gs_runs)
    k["ct_all_jobs"] = str(sum(len(r["jobs"]) for r in ck_runs + gs_runs))
    k["ct_all_node_h"], k["ct_all_gpu_h"] = n(allmins * 4 / 60, 1), n(allmins * 16 / 60)
    k["x_gs_kwh"] = n(sum(r["gs"]["kwh"] for r in gs_runs))
    k["sd_alone"] = str(SPECDEC["alone_tps"])
    k["sd_lo"], k["sd_hi"] = str(SPECDEC["draft_lo"]), str(SPECDEC["draft_hi"])
    k["sd_ratio"] = f"{SPECDEC['best_ratio']:.2f}"
    return k


# ----------------------------------------------------------------------------------------------
# Template
# ----------------------------------------------------------------------------------------------
TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>What a Length Penalty Buys: Accuracy, Tokens and Energy in Reinforcement Fine-Tuning of a Reasoning Model</title>
<style>
:root{
  --bg:#f5f6f8; --surface:#ffffff; --surface2:#f0f2f5; --ink:#1a1f2b; --ink2:#454e60; --muted:#667085;
  --grid:#e4e7ec; --axis:#98a1b0; --border:#d9dde4;
  --base:#2a78d6; --c0:#1baf7a; --c01:#8a5cd6; --c04:#eb6834; --c10:#d1418f; --tuned:#33415c;
  --warn-bg:#fff6e5; --warn-border:#e0b252;
  --p1:#2a78d6; --p2:#d99a00; --p3:#0f9aa8; --p4:#7b5bd0; --p5:#8a93a3; --p6:#c2362f;
}
@media (prefers-color-scheme: dark){
  :root{
    --bg:#11141a; --surface:#1a1f28; --surface2:#232a35; --ink:#e9ecf2; --ink2:#bcc3cf; --muted:#8f98a9;
    --grid:#2b323f; --axis:#5f6879; --border:#333b49;
    --base:#5a9cf0; --c0:#35c994; --c01:#a988ee; --c04:#f58456; --c10:#e76cb0; --tuned:#c9d3e6;
    --warn-bg:#2b2413; --warn-border:#8a6d2a;
    --p1:#5a9cf0; --p2:#e6b530; --p3:#35b9c6; --p4:#a58cf0; --p5:#9aa3b3; --p6:#f07a72;
  }
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  font-size:16px;line-height:1.55;overflow-wrap:break-word}
main{max-width:1120px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:1.75rem;line-height:1.2;margin:0 0 8px}
h2{font-size:1.25rem;line-height:1.3;margin:0 0 4px}
h3{font-size:1rem;margin:16px 0 4px}
p{margin:8px 0}
.lede{color:var(--ink2);max-width:75ch}
.sub{color:var(--muted);font-size:.9rem;margin:0 0 12px;max-width:85ch}
.note{color:var(--muted);font-size:.85rem;max-width:90ch}
code{font-family:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace;font-size:.88em;
  background:var(--surface2);padding:1px 4px;border-radius:4px;overflow-wrap:anywhere}
section{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:20px;margin:20px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:20px 0 0}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:14px 16px;
  border-top:4px solid var(--axis);min-width:0}
.tile .k{font-size:.8rem;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.tile .v{font-size:1.7rem;font-weight:650;line-height:1.2;margin-top:2px;font-variant-numeric:tabular-nums}
.tile .d{font-size:.85rem;color:var(--ink2)}
.controls{display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;margin:8px 0 10px}
.controls label{font-size:.9rem;color:var(--ink2);display:inline-flex;align-items:center;gap:6px}
select,button{font:inherit;color:var(--ink)}
select{background:var(--surface);border:1px solid var(--axis);border-radius:6px;padding:5px 8px;max-width:100%}
input[type=checkbox]{width:16px;height:16px;accent-color:var(--base);margin:0}
.seg{display:inline-flex;flex-wrap:wrap;gap:6px}
.seg button,.legend button{background:var(--surface);border:1px solid var(--axis);border-radius:6px;
  padding:5px 10px;cursor:pointer;font-size:.9rem;display:inline-flex;align-items:center;gap:6px}
.seg button[aria-pressed=true]{background:var(--ink);color:var(--surface);border-color:var(--ink)}
.legend{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 8px}
.legend button[aria-pressed=false]{opacity:.45;text-decoration:line-through}
button:focus-visible,select:focus-visible,input:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--base);outline-offset:2px}
.sw{width:14px;height:14px;flex:none}
.chart{width:100%;position:relative}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
svg text{font-family:inherit;fill:var(--ink2);font-size:12px}
svg .axl{fill:var(--muted);font-size:12px}
svg .dl{fill:var(--ink);font-size:12px;font-weight:600}
svg .grid{stroke:var(--grid);stroke-width:1}
svg .axis{stroke:var(--axis);stroke-width:1}
svg .ring{stroke:var(--surface);stroke-width:2}
svg .pt{cursor:pointer}
svg .pt:focus{outline:none}
svg .pt:focus-visible{stroke:var(--ink);stroke-width:2.5}
svg .line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round;transition:opacity .15s}
svg .ref{stroke:var(--base);stroke-width:1.5;stroke-dasharray:6 4;fill:none}
svg .whisk{stroke-width:2;fill:none}
.pv-gen{--col:var(--p1)} .pv-refit{--col:var(--p2)} .pv-logp{--col:var(--p3)} .pv-train{--col:var(--p4)} .pv-misc{--col:var(--p5)}
.player{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;margin:8px 0}
.player button,.btn{background:var(--surface);border:1px solid var(--axis);border-radius:6px;padding:5px 14px;cursor:pointer;font-size:.9rem;min-width:72px}
.player button[aria-pressed=true]{background:var(--ink);color:var(--surface);border-color:var(--ink)}
.player input[type=range]{flex:1 1 160px;min-width:120px;accent-color:var(--base)}
.player output{font-size:.9rem;color:var(--ink2);font-variant-numeric:tabular-nums;min-width:8.5em}
.stack{display:flex;height:26px;border-radius:4px;overflow:hidden;background:var(--surface2);min-width:0}
.stack i{display:block;height:100%;background:var(--col);width:0;box-shadow:inset -2px 0 0 var(--surface);transition:width .35s ease}
ul.pleg{list-style:none;padding:0;margin:8px 0;display:flex;flex-wrap:wrap;gap:4px 18px;font-size:.88rem;max-width:none}
ul.pleg li{margin:0} ul.pleg b{font-variant-numeric:tabular-nums;font-weight:600}
.srow{display:grid;grid-template-columns:minmax(0,190px) minmax(0,1fr);gap:2px 10px;align-items:center;margin:8px 0}
.srow .sl{font-weight:600;font-size:.9rem} .srow .st2{grid-column:2;font-size:.84rem;color:var(--ink2)}
.brow.wide{grid-template-columns:minmax(0,170px) minmax(0,1fr) minmax(0,150px)}
.gtiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:12px 0}
.gtile{border:1px solid var(--border);border-top:4px solid var(--col);border-radius:8px;padding:10px 12px;font-size:.86rem;min-width:0}
.gtile h3{margin:0 0 4px;font-size:.95rem} .gtile dl{margin:0;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2px 10px}
.gtile dt{color:var(--ink2)} .gtile dd{margin:0;text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
.diagwrap{overflow-x:auto;max-width:100%;border:1px solid var(--border);border-radius:8px;padding:6px}
.diagwrap svg{display:block;width:100%;min-width:740px;height:auto}
#arch-svg .cont rect{fill:none;stroke:var(--axis);stroke-width:1.2;stroke-dasharray:5 4}
#arch-svg .node rect{fill:var(--surface2);stroke:var(--axis);stroke-width:1.2}
#arch-svg .node{cursor:pointer} #arch-svg .node:focus{outline:none}
#arch-svg .node:hover rect,#arch-svg .node:focus-visible rect,#arch-svg .node.sel rect{stroke:var(--base);stroke-width:2.5}
#arch-svg .nl{fill:var(--ink);font-size:12.5px;font-weight:600} #arch-svg .ns{fill:var(--muted);font-size:11px}
#arch-svg .cl{fill:var(--ink2);font-size:12px;font-weight:600}
#arch-svg .wire{fill:none;stroke:var(--axis);stroke-width:1.3}
#arch-svg .gv{fill:var(--p1);opacity:.28;stroke:none} #arch-svg .gp{fill:var(--p4);opacity:.28;stroke:none}
#arch-svg .pk1{fill:var(--p1)} #arch-svg .pk2{fill:var(--p4)} #arch-svg .pk3{fill:var(--p2)}
#arch-desc{border-left:4px solid var(--base);background:var(--surface2);border-radius:0 6px 6px 0;padding:8px 12px;margin:10px 0;min-height:3.4em;font-size:.92rem;max-width:95ch}
ol.flow{list-style:none;padding:0;margin:10px 0;display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;max-width:none;counter-reset:fl}
ol.flow li{counter-increment:fl;border:1px solid var(--border);border-radius:8px;padding:8px 10px;margin:0;font-size:.86rem;background:var(--surface);
  transition:border-color .25s,background-color .25s,transform .25s}
ol.flow li::before{content:counter(fl);display:inline-block;width:1.5em;height:1.5em;line-height:1.5em;text-align:center;border-radius:50%;
  background:var(--surface2);font-size:.78rem;font-weight:600;margin-right:6px}
ol.flow li b{font-weight:600} ol.flow li .ds{display:block;color:var(--muted);font-size:.8rem;margin:2px 0}
ol.flow li .tm{display:block;font-variant-numeric:tabular-nums;font-weight:650}
ol.flow li.on{border-color:var(--base);background:var(--surface2);transform:translateY(-3px);box-shadow:0 0 0 2px var(--base)}
.cv-c0{--col:var(--c0)} .cv-c01{--col:var(--c01)} .cv-c04{--col:var(--c04)} .cv-c10{--col:var(--c10)}
.xbar{transform-box:fill-box;transform-origin:0 100%;transition:transform .55s cubic-bezier(.2,.7,.2,1);fill:var(--col);cursor:pointer}
.xbar.gsm{fill-opacity:.3;stroke:var(--col);stroke-width:2;vector-effect:non-scaling-stroke}
.xbar.blb{stroke:var(--ink);stroke-width:1.6;stroke-dasharray:4 3;vector-effect:non-scaling-stroke}
.xbar:focus{outline:none} .xbar:focus-visible{stroke:var(--ink);stroke-width:2.5;vector-effect:non-scaling-stroke}
.xval{transition:transform .55s cubic-bezier(.2,.7,.2,1)}
.xgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin:10px 0}
.xcell{border:1px solid var(--border);border-radius:6px;padding:6px 8px;min-width:0;font-size:.78rem}
.xcell .hd{font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.xcell .rd{color:var(--ink2);font-variant-numeric:tabular-nums}
.xcell svg{display:block;width:100%;height:auto;margin:3px 0}
.xcell .ln{fill:none;stroke:var(--col);stroke-width:1.4;vector-effect:non-scaling-stroke}
.xcell .cu{stroke:var(--ink);stroke-width:1.5;vector-effect:non-scaling-stroke}
.cv-t1{--col:var(--p3)} .cv-t2{--col:var(--p2)} .cv-t3{--col:var(--p5)}
.cv-nostd{--col:var(--p2)} .cv-repfix{--col:var(--p6)}
.cv-gated{--col:var(--p3)} .cv-lagr{--col:var(--tuned)} .cv-dbl{--col:var(--c04)} .cv-oth{--col:var(--p5)}
svg .adjl{stroke:var(--col);stroke-width:1.4;stroke-dasharray:3 3;fill:none}
svg .adjm{fill:var(--surface);stroke:var(--col);stroke-width:2}
ol.flow.rep{grid-template-columns:repeat(auto-fit,minmax(200px,1fr))}
ol.flow.rep code{display:block;margin-top:4px;white-space:pre-wrap;overflow-wrap:anywhere;font-size:.8rem;padding:4px 6px}
.rprow{display:grid;grid-template-columns:minmax(0,150px) minmax(0,1fr);gap:2px 12px;align-items:center;margin:10px 0}
.rprow .nm{font-weight:600;font-size:.88rem;overflow-wrap:anywhere} .rprow .tx{grid-column:2;font-size:.84rem;color:var(--ink2)}
tr.mean td{font-weight:600;background:var(--surface2)} tr.grp td{font-weight:600;color:var(--ink2);background:var(--surface2);text-align:left}
@media (max-width:600px){ .rprow{grid-template-columns:minmax(0,1fr)} .rprow .tx{grid-column:1} }
.brow.t{grid-template-columns:104px minmax(0,1fr) 104px}
.cv-base{--col:var(--base)} .cv-orig{--col:var(--c04)} .cv-tuned{--col:var(--tuned)}
.fillc{fill:var(--col)} .strokec{stroke:var(--col)}
#tip{position:fixed;z-index:10;pointer-events:none;background:var(--ink);color:var(--surface);
  padding:8px 10px;border-radius:6px;font-size:.82rem;line-height:1.4;max-width:260px;display:none;
  box-shadow:0 2px 8px rgba(0,0,0,.25)}
#tip b{font-weight:650}
#tip .tr{display:flex;justify-content:space-between;gap:14px;font-variant-numeric:tabular-nums}
#tb-allruns th{white-space:normal;min-width:64px;vertical-align:bottom} #tb-allruns td:nth-child(-n+2),#tb-allruns th:nth-child(-n+2){text-align:left}
#tb-models td,#tb-models th{white-space:normal;text-align:left;vertical-align:top} #tb-models td:first-child{font-weight:600;min-width:150px}
.tablewrap{overflow-x:auto;max-width:100%;border:1px solid var(--border);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:.84rem;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;text-align:right;border-bottom:1px solid var(--grid);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
td.l,th.l{text-align:left}
td.wrap{white-space:normal;min-width:150px}
thead th{background:var(--surface2);color:var(--ink2);font-weight:600;position:sticky;top:0}
tbody tr:last-child td{border-bottom:0}
th button{background:none;border:0;padding:0;font:inherit;font-weight:600;color:inherit;cursor:pointer;white-space:normal;text-align:inherit}
thead th{white-space:normal;vertical-align:bottom;min-width:56px}
th button .ar{display:inline-block;width:1em;color:var(--muted)}
.chip{display:inline-block;width:10px;height:10px;border-radius:2px;background:var(--col);margin-right:6px;vertical-align:baseline}
.flag{background:var(--warn-bg);border:1px solid var(--warn-border);border-radius:6px;padding:1px 6px;font-size:.78rem;white-space:nowrap}
.pending{border:1px dashed var(--axis);border-radius:8px;padding:12px 14px;margin:10px 0;background:var(--surface2)}
.pending .st{display:inline-block;border:1px solid var(--warn-border);background:var(--warn-bg);border-radius:999px;
  padding:0 10px;font-size:.8rem;font-weight:600;margin-right:8px}
.arch{display:grid;gap:14px;margin-top:8px}
.arch .m{display:grid;grid-template-columns:minmax(0,230px) minmax(0,1fr);gap:4px 14px;align-items:center;
  padding:10px 0;border-top:1px solid var(--grid)}
.arch .m:first-child{border-top:0}
.arch .nm{font-weight:600}
.arch .kd{font-size:.82rem;color:var(--muted)}
.brow{display:grid;grid-template-columns:48px minmax(0,1fr) 92px;gap:8px;align-items:center;font-size:.85rem;margin:3px 0}
.brow .lab{color:var(--ink2)}
.brow .trk{height:16px;background:var(--surface2);border-radius:4px;overflow:hidden}
.brow .bar{height:100%;width:0;background:var(--col);border-radius:0 4px 4px 0;transition:width .7s cubic-bezier(.2,.7,.2,1)}
.brow .val{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
.gbar{display:inline-block;height:10px;background:var(--tuned);border-radius:0 3px 3px 0;vertical-align:middle;margin-right:8px}
ol.find{padding-left:1.3em;max-width:90ch} ol.find li{margin:8px 0}
ul{padding-left:1.2em;max-width:90ch} ul li{margin:5px 0}
a{color:var(--base)} a:hover{text-decoration-thickness:2px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:8px 28px}
details{margin:8px 0} summary{cursor:pointer;color:var(--ink2);font-size:.92rem}
footer{color:var(--muted);font-size:.82rem;margin-top:24px}
@media (max-width:600px){
  section{padding:14px} h1{font-size:1.4rem}
  .arch .m{grid-template-columns:minmax(0,1fr)}
  .brow.wide{grid-template-columns:minmax(0,1fr) auto} .brow.wide .trk{grid-column:1/-1;order:3}
  .srow{grid-template-columns:minmax(0,1fr)} .srow .st2{grid-column:1}
  .tile .v{font-size:1.4rem}
}
@media (prefers-reduced-motion: reduce){
  *,*::before,*::after{transition:none !important;animation:none !important;scroll-behavior:auto !important}
}
</style>
</head>
<body>
<main>
<header>
  <h1>What a Length Penalty Buys: Accuracy, Tokens and Energy in Reinforcement Fine-Tuning of a Reasoning Model</h1>
  <p class="lede">GRPO runs with <code>nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16</code>, varying how strongly the reward penalises
  long answers (the length coefficient c), 60 training steps per run. Main task: T20 cricket rate and milestone questions with exact numeric answers,
  @@n_ck@@ fixed-coefficient runs (c = 0 and 1.0 with three seeds, c = 0.1 and 0.4 with five), evaluated on 600 held-out questions with four sampled answers each (2,400 answers per evaluation).
  Second task: GSM8K, @@gs_n_ev@@ runs (c = 0, 0.1 and 0.4, three seeds each), evaluated on all 1,319 test problems with four sampled answers each (5,276 answers per evaluation).
  Two adaptive baselines, an accuracy-gated length term and a target-length controller, were run in the same set-up: six runs on cricket and four on GSM8K.</p>
  <div class="tiles" id="tiles">
    <div class="tile" style="border-top-color:var(--base)"><div class="k">Base model, no training</div>
      <div class="v">@@base_acc@@%</div><div class="d">about @@base_tok@@ output tokens per answer; @@base_trunc@@% of answers cut off (mean of two evaluations)</div></div>
    <div class="tile" style="border-top-color:var(--c0)"><div class="k">Best accuracy: c = 0</div>
      <div class="v">@@c0_acc@@%</div><div class="d">@@c0_tok@@ tokens; seeds @@c0_acc_lo@@&ndash;@@c0_acc_hi@@%</div></div>
    <div class="tile" style="border-top-color:var(--c01)"><div class="k">Best trade-off: c = 0.1</div>
      <div class="v">@@c01_acc@@%</div><div class="d">@@c01_tok@@ tokens; @@c01_n@@ seeds, @@c01_acc_lo@@&ndash;@@c01_acc_hi@@%</div></div>
    <div class="tile" style="border-top-color:var(--c10)"><div class="k">Fewest tokens: c = 1.0</div>
      <div class="v">@@c10_tok@@ tokens</div><div class="d">@@c10_acc@@% accuracy; seeds @@c10_acc_lo@@&ndash;@@c10_acc_hi@@%</div></div>
    <div class="tile" style="border-top-color:var(--p2)"><div class="k">Second task: GSM8K, c = 0</div>
      <div class="v">@@gs_base_acc@@ &rarr; @@gs_c0_acc@@%</div><div class="d">three seeds, @@gs_base_tok@@ &rarr; @@gs_c0_tok@@ tokens. With a length term, four of six runs score @@gs_len_clean_lo@@&ndash;@@gs_len_clean_hi@@%; the other two repeat their answer and score @@rp_q01_acc@@% and @@rp_q04_acc@@% in the harness</div></div>
    <div class="tile" style="border-top-color:var(--c04)"><div class="k">Answer repetition</div>
      <div class="v">@@n_affected@@ of @@n_adapters@@ adapters</div><div class="d">all four trained with a length term; they repeat the final answer, and the harness scores the merged number as wrong</div></div>
    <div class="tile"><div class="k">Compute used</div>
      <div class="v">@@all_train_gpu_h@@ GPU-h</div><div class="d">training: cricket sweep @@train_gpu_h@@, GSM8K @@gs_train_gpu_h@@, extra seeds and baselines @@mt_gpu_h@@; evaluation @@all_eval_gpu_h@@ GPU-hours</div></div>
  </div>
</header>

<section aria-labelledby="h-intro">
  <h2 id="h-intro">Introduction</h2>
  <h3>What we are trying to achieve</h3>
  <p style="max-width:90ch">Reasoning models spend most of their output on working that the user never reads, and every output token costs GPU time and energy. The base model here writes about 1,600 tokens to answer a cricket rate question and about 780 for a GSM8K problem, and loses 6&ndash;10% of its answers because it runs into the 4,096-token limit before it finishes. The aim of these experiments is to <strong>reduce the tokens per answer, and with them the cost and the power used per answer, without giving up accuracy</strong>.</p>
  <ul>
    <li><strong>Tokens and cost.</strong> Serving cost scales with output tokens: fewer tokens per answer means more answers per second from the same GPU.</li>
    <li><strong>Power and energy.</strong> We measure GPU power during evaluation and report energy per correct answer, so the saving is stated in watt-hours, not only in tokens.</li>
    <li><strong>Accuracy.</strong> Every setting is scored on held-out questions with exact answers, so any accuracy paid for shorter answers is visible.</li>
    <li><strong>The method.</strong> Reinforcement learning with a verifiable reward (the answer is checked exactly) trains a small LoRA adapter. An optional length term in the reward, set by the length coefficient c, pushes answers to be shorter. The experiments measure what each value of c buys and what it costs.</li>
  </ul>
  <h3>The datasets</h3>
  <ul>
    <li><strong>Cricket (main task):</strong> <a href="https://huggingface.co/datasets/Balab2021/CricketData-T20-Reasoning-Qwen3.8-Full" target="_blank" rel="noopener"><code>Balab2021/CricketData-T20-Reasoning-Qwen3.8-Full</code></a> on Hugging Face (public). About 500,000 questions built from T20 match records: 458,702 for training and 41,298 for testing. Each question gives a match situation and asks for one number, of three kinds: current run rate, required run rate in a chase, or a milestone (for example, balls needed to reach a score). 600 test questions, 200 of each kind, are the held-out set used for every cricket evaluation here.</li>
    <li>The dataset also contains worked reasoning for each question, distilled from Qwen3.8-27B. The reinforcement learning in this report does not use that reasoning: it uses only the question and the correct number, which the reward checks exactly.</li>
    <li><strong>GSM8K (second task):</strong> <a href="https://huggingface.co/datasets/openai/gsm8k" target="_blank" rel="noopener"><code>openai/gsm8k</code></a>, grade-school maths word problems with a single numeric answer: 7,473 training problems and 1,319 test problems, all 1,319 used for evaluation. The files were taken from the original public release and converted to the same question format as the cricket data.</li>
  </ul>
  <div class="two">
    <div>
      <h3>The model</h3>
      <ul>
        <li><code>nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16</code>: a reasoning model with about 30 billion parameters, of which about 3 billion are active for each token (the "A3B" in its name).</li>
        <li>Architecture: a hybrid of Mamba (state-space) layers and Transformer attention layers with mixture-of-experts feed-forward layers; 52 blocks (23 Mamba, 23 mixture-of-experts feed-forward, 6 attention); weights in 16-bit floating point (BF16), 65.8 GB on disk.</li>
        <li>It writes its reasoning before the final answer; that reasoning is what the training shortens.</li>
        <li>Only a rank-32 LoRA adapter is trained (about 95 MB, on the attention projections, the Mamba input projections and the shared-expert projections). The base weights are not changed.</li>
        <li>Two other models were scored with the same harness for comparison: Qwen3.8-27B (dense feed-forward layers) and Qwen3.6-35B-A3B (mixture of experts); both mix linear-attention and full-attention layers. The table below gives the details.</li>
      </ul>
    </div>
    <div>
      <h3>The cluster and the resources used</h3>
      <ul>
        <li>Vera Rubin cluster: each node has 4 NVIDIA Vera Rubin GPUs with 286,524 MiB (279.8 GiB) of memory each, and Arm (aarch64) CPUs with 352 cores per node. Jobs are scheduled with Slurm and use whole nodes.</li>
        <li><strong>Per training run: 4 nodes, 16 GPUs</strong>, 1,408 CPU cores and 4,477 GiB (about 4.4 TiB) of GPU memory in total. The busiest GPU used about 152 GiB, 54% of its memory.</li>
        <li><strong>Per evaluation: 1 node</strong>, with one GPU (279.8 GiB) serving the model and its adapter.</li>
        <li>Runs in this report: @@n_adapters@@ evaluated training runs of 60 steps each (@@n_ck@@ fixed-coefficient and 6 baseline runs on cricket; @@gs_n_ev@@ fixed-coefficient runs, 4 baseline runs and 5 control runs on GSM8K); @@all_train_jobs@@ training jobs and @@all_eval_jobs@@ evaluation jobs.</li>
        <li>Total so far: about @@all_train_gpu_h@@ GPU-hours of training (@@all_node_h@@ node-hours) and about @@all_eval_gpu_h@@ GPU-hours of evaluation. GPU energy for training, from the GPU logs of all @@n_tel@@ runs: about @@x_all_kwh@@ kWh.</li>
        <li><strong>5 of these runs are control runs added on 2026-11-30</strong> for the editorial review of the paper, all on GSM8K: c = 0, 0.1 and 0.4 with seed 1 and no reward normalisation, an unchanged rerun of c = 0.4 seed 3, and c = 0.4 seed 3 with a format-aware reward (@@ctl_train_gpu_h@@ GPU-hours and @@ctl_kwh@@ kWh of training, plus @@ctl_n_probe@@ one-node control evaluation and analysis jobs). They are included in the totals, tables and charts of this report, shown as their own settings, and are never mixed into the per-coefficient means.</li>
      </ul>
    </div>
  </div>
</section>

<section aria-labelledby="h-models">
  <h2 id="h-models">Models used and their architectures</h2>
  <p style="max-width:90ch">Three reasoning models appear in this report. The length-coefficient sweep, the GSM8K runs and the adaptive baselines all use Nemotron 3.5 Lightning. The two Qwen models were fine-tuned on cricket earlier with a separate reinforcement-learning script and are included for the three-architecture comparison. All figures are read from each model's configuration file and weight files.</p>
  <div class="tablewrap"><table id="tb-models">
    <thead><tr><th class="l">Property</th><th class="l">Nemotron 3.5 Lightning 30B-A3B</th><th class="l">Qwen3.8-27B</th><th class="l">Qwen3.6-35B-A3B</th></tr></thead>
    <tbody>
      <tr><td>Role in this report</td><td>Main model: @@n_adapters@@ training runs on cricket and GSM8K (35 sweep runs and 5 control runs)</td><td>Comparison on cricket (1 adapter)</td><td>Comparison on cricket (1 adapter)</td></tr>
      <tr><td>Architecture type</td><td>Hybrid: Mamba state-space blocks and attention blocks, with mixture-of-experts feed-forward blocks</td><td>Hybrid attention: linear-attention and full-attention layers, with dense feed-forward layers</td><td>Hybrid attention: linear-attention and full-attention layers, with mixture-of-experts feed-forward layers</td></tr>
      <tr><td>Depth</td><td>52 blocks</td><td>64 layers</td><td>40 layers</td></tr>
      <tr><td>Sequence-mixing layers</td><td>23 Mamba blocks and 6 attention blocks (blocks 5, 12, 19, 26, 33, 42)</td><td>48 linear-attention and 16 full-attention layers (every 4th layer is full attention)</td><td>30 linear-attention and 10 full-attention layers (every 4th layer is full attention)</td></tr>
      <tr><td>Attention heads</td><td>32 heads, 2 key-value heads, head size 128</td><td>24 heads, 4 key-value heads, head size 256</td><td>16 heads, 2 key-value heads, head size 256</td></tr>
      <tr><td>State-space or linear-attention settings</td><td>Mamba: 64 heads of size 64, state size 128, expansion 2, convolution kernel 4</td><td>Linear attention: 16 key heads and 48 value heads of size 128, convolution kernel 4</td><td>Linear attention: 16 key heads and 32 value heads of size 128, convolution kernel 4</td></tr>
      <tr><td>Hidden size</td><td>2,688</td><td>5,120</td><td>2,048</td></tr>
      <tr><td>Feed-forward</td><td>23 mixture-of-experts blocks: 128 routed experts, 6 used per token, plus 1 shared expert; expert size 1,856, shared expert size 3,712</td><td>Dense, size 17,408 in every layer</td><td>Mixture of experts in every layer: 256 experts, 8 used per token, plus a shared expert; expert size 512</td></tr>
      <tr><td>Parameters (from the model name)</td><td>About 30 billion, about 3 billion active per token</td><td>About 27 billion</td><td>About 35 billion, about 3 billion active per token</td></tr>
      <tr><td>Vocabulary</td><td>131,072</td><td>248,320</td><td>248,320</td></tr>
      <tr><td>Maximum context (positions)</td><td>262,144</td><td>262,144</td><td>262,144</td></tr>
      <tr><td>Inputs</td><td>Text</td><td>Text and images (27-layer vision encoder; not used here)</td><td>Text and images (27-layer vision encoder; not used here)</td></tr>
      <tr><td>Weights on disk</td><td>65.8 GB, 16-bit floating point</td><td>55.6 GB, 16-bit floating point</td><td>71.9 GB, 16-bit floating point</td></tr>
      <tr><td>What was trained</td><td>LoRA rank 32 (about 95 MB) on attention projections, Mamba input projections and shared-expert projections; GRPO in NeMo RL</td><td>LoRA rank 32; group-baseline policy gradient in the project's own script, 120 steps</td><td>LoRA rank 32 on attention and shared-expert layers; same script, 60 steps</td></tr>
      <tr><td>Cricket accuracy, base &rarr; adapter</td><td>86.25% &rarr; 97.58% (100-step run, c = 0.4)</td><td>96.00% &rarr; 100.00%</td><td>93.46% &rarr; 99.17%</td></tr>
      <tr><td>Output tokens, base &rarr; adapter</td><td>1,605 &rarr; 106</td><td>743 &rarr; 119</td><td>2,186 &rarr; 152</td></tr>
    </tbody></table></div>
  <p class="note" style="max-width:90ch">Parameter counts are taken from the model names, not counted here. The Nemotron checkpoint also contains one extra attention block and one extra feed-forward block used for multi-token prediction, which are not part of the 52. The accuracy and token rows repeat the "Three architectures, one harness" section; the Nemotron row there is the earlier 100-step run, not the 60-step sweep.</p>
</section>

<section aria-labelledby="h-setup">
  <h2 id="h-setup">Set-up</h2>
  <div class="two">
    <div>
      <h3>Task and model</h3>
      <ul>
        <li>Task ("cricket"): T20 cricket rate and milestone questions with exact numeric answers; 458,702 training questions, 600 held out. Three question types of 200 held-out questions each: run rate, chase rate, milestone.</li>
        <li>Model: <code>nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16</code>, a hybrid Mamba-Transformer with mixture of experts.</li>
        <li>Hardware: Vera Rubin cluster, NVIDIA Vera Rubin GPUs (4 per node, 286,524 MiB each), aarch64.</li>
      </ul>
    </div>
    <div>
      <h3>Second task: GSM8K</h3>
      <ul>
        <li>GSM8K from the original release: 7,473 training problems, 1,319 test problems.</li>
        <li>The system prompt asks for step-by-step work and then a plain number. The answer must be given as "Final answer: &lt;number&gt;" and is checked exactly.</li>
        <li>Training identical to the cricket sweep (60 steps, 64 questions &times; 8 answers, 4 nodes), with c = 0, 0.1 and 0.4 and three seeds each.</li>
        <li>Evaluation on all 1,319 test problems &times; 4 sampled answers = 5,276 answers; otherwise the same harness and settings.</li>
      </ul>
    </div>
    <div>
      <h3>Training</h3>
      <ul>
        <li>GRPO in NVIDIA NeMo RL with a rank-32 LoRA. Each step: 64 questions &times; 8 sampled answers. 60 steps per run on 4 nodes (16 GPUs).</li>
        <li>Generation with vLLM 0.33: temperature 1.0, top-p 0.95, at most 4,096 new tokens.</li>
        <li>Reward from a NeMo Gym environment: a finished, exactly correct answer scores <code>1 &minus; c &times; output_tokens / 4096</code>; anything else scores 0. c is the length coefficient; c = 0 is a plain correct/incorrect reward.</li>
      </ul>
    </div>
    <div>
      <h3>Evaluation (same harness for every result unless marked)</h3>
      <ul>
        <li>NeMo Gym 0.7.0; 600 held-out questions &times; 4 sampled answers = 2,400 answers; temperature 1.0, top-p 0.95, at most 4,096 output tokens.</li>
        <li>vLLM 0.31 on one GPU, serving the adapter as a LoRA module, 64 concurrent requests.</li>
        <li>"Cut off" means the answer reached the 4,096-token limit before finishing.</li>
      </ul>
    </div>
    <div>
      <h3>Energy</h3>
      <ul>
        <li>Energy = mean power of the serving GPU (sampled every 15 s) &times; duration of the evaluation run.</li>
        <li>The duration includes NeMo Gym start-up. That matters more for short runs, so the throughput of the tuned models is understated.</li>
        <li>Idle power with the model loaded is about 490&ndash;520 W and is included in the energy figures.</li>
      </ul>
    </div>
  </div>
</section>


<section aria-labelledby="h-allruns">
  <h2 id="h-allruns">All training runs: data, time and GPU resources</h2>
  <p style="max-width:90ch">One row per training run. Every run used 4 nodes (16 GPUs) and 60 training steps of 64 questions &times; 8 sampled answers, so each run drew 3,840 questions from its training set and generated 30,720 answers. GPU figures are averages over all 16 GPUs and all logged minutes of the run's training jobs (sampled every 15 s); memory is the average per GPU once the model is loaded; accuracy and tokens are from the held-out evaluation of the run's final adapter. Job time is the number of minutes in the GPU log of the run's training jobs, and GPU-hours are that time &times; 16.</p>
  <div class="tablewrap"><table id="tb-allruns">
    <thead><tr><th>Dataset</th><th>Run</th><th class=num>Length coefficient</th><th class=num>Seed</th><th class=num>Training rows available</th>
      <th class=num>Questions / answers used</th><th class=num>Evaluation questions &times; answers</th><th class=num>Training jobs</th><th class=num>Job time (min)</th>
      <th class=num>GPU-hours</th><th class=num>GPU utilisation, avg (%)</th><th class=num>Memory per GPU, avg (GiB)</th><th class=num>Memory, peak GPU (GiB)</th>
      <th class=num>Power per GPU, avg (W)</th><th class=num>Power, 16 GPUs (kW)</th><th class=num>Energy (kWh)</th><th class=num>Accuracy</th><th class=num>Avg output tokens</th></tr></thead>
    <tbody>
@@runs_table@@
    </tbody></table></div>
  <p class="note" style="max-width:90ch">Totals for all @@n_tel@@ runs: @@rt_minutes@@ job minutes, about @@rt_gpuh@@ GPU-hours (job minutes &times; 16 GPUs), and about @@x_all_kwh@@ kWh of GPU energy (cricket, @@n_ck_tel@@ runs: @@x_ck_kwh@@ kWh; GSM8K, @@n_gs_tel@@ runs: @@x_gs_kwh@@ kWh). Each GPU has 279.8 GiB of memory.
  @@n_two_jobs@@ runs have two training jobs: @@n_resumed_all@@ hit the 90-minute limit and were resumed from a checkpoint, and @@n_nostep@@ have a spare resume job that found nothing left to do and logged no training steps (@@nostep_min_lo@@&ndash;@@nostep_min_hi@@ minutes, @@nostep_kwh_lo@@&ndash;@@nostep_kwh_hi@@ kWh each); the minutes and energy of both kinds are counted in the run. The base model, with no training, scores @@base_acc@@% with about @@base_tok@@ tokens on cricket and @@gs_base_acc@@% with @@gs_base_tok@@ tokens on GSM8K.
  Accuracy is the harness score; four runs (<code>sweep-c0.4-s2</code>, <code>gated-c0.4-s3</code>, <code>gsm8k-c0.1-s3</code>, <code>gsm8k-c0.4-s3</code>) lose answers to answer repetition, described in its own section.
  In the coefficient column, "0.4, gated" is the accuracy-gated baseline and "controller" the target-length baseline.</p>
</section>

<section aria-labelledby="h-sys">
  <h2 id="h-sys">System architecture</h2>
  <p class="sub">How one training job is laid out on the cluster. Select or hover a component for a description. The moving dots show the direction of requests (blue),
  Ray tasks and weights (violet) and logged outputs (amber); they are illustrative, not measured traffic.</p>
  <div class="player"><button type="button" id="arch-play" aria-pressed="true">Pause</button><span class="note" style="margin:0">Animation of the diagram and of the step below</span></div>
  <div class="diagwrap"><svg id="arch-svg" viewBox="0 0 760 462" role="group" aria-label="Diagram of one training job: a Slurm job of four nodes with four GPUs each, a Ray head on node 1 and Ray workers on nodes 2 to 4, NeMo Gym servers and the driver script on node 1, and three logged outputs"></svg></div>
  <div id="arch-desc" aria-live="polite"></div>
  <h3>One training step</h3>
  <div class="controls">
    <label for="fl-c">Average seconds for coefficient</label>
    <select id="fl-c"><option value="0">c = 0</option><option value="0.1">c = 0.1</option><option value="0.4">c = 0.4</option><option value="1.0">c = 1.0</option></select>
    <div class="seg" id="fl-seg" role="group" aria-label="Steps averaged">
      <button type="button" data-r="all" aria-pressed="true">Steps 2&ndash;60</button>
      <button type="button" data-r="early" aria-pressed="false">Steps 2&ndash;10</button>
      <button type="button" data-r="late" aria-pressed="false">Steps 51&ndash;60</button>
    </div>
  </div>
  <ol class="flow" id="fl-list"></ol>
  <p class="note" id="fl-note"></p>
</section>

<section aria-labelledby="h-scatter">
  <h2 id="h-scatter">Accuracy versus answer length</h2>
  <p class="sub">Each point is one evaluation of 2,400 answers. Further left is shorter; higher is more accurate.
  Select a legend entry to hide or show it. Hover or focus a point for details. For <code>sweep-c0.4-s2</code>, which repeats its answer, a hollow marker joined by a dashed line
  shows the estimate if doubled answers were counted as correct; the filled marker is the harness score.</p>
  <div class="controls">
    <label><input type="checkbox" id="sc-means"> Show per-coefficient means with min&ndash;max whiskers</label>
  </div>
  <div class="legend" id="sc-legend" role="group" aria-label="Series shown in the scatter plot"></div>
  <div class="chart" id="ch-scatter"></div>
  <p class="note">Base model: @@b1_acc@@% and @@b2_acc@@% accuracy, @@b1_tok@@ and @@b2_tok@@ mean output tokens,
  @@b1_trunc@@% and @@b2_trunc@@% of answers cut off (two evaluations). The earlier 100-step run (c = 0.4, seed 42):
  @@o1_acc@@% at @@o1_tok@@ tokens, and @@o2_acc@@% at @@o2_tok@@ tokens when the same adapter was re-evaluated two days later.
  The token axis is logarithmic.</p>
@@ED_BASE@@
</section>

<section aria-labelledby="h-type">
  <h2 id="h-type">Per question type</h2>
  <p class="sub">Held-out accuracy of each run by coefficient. Within each coefficient the dots are the seeds in order from left to right (three seeds at c = 0 and 1.0, five at c = 0.1 and 0.4);
  the short bar is their mean. The dashed line is the base model (mean of two evaluations).</p>
  <div class="controls">
    <label for="ty-sel">Question type</label>
    <select id="ty-sel">
      <option value="overall">Overall (600 questions)</option>
      <option value="run_rate">Run rate (200 questions)</option>
      <option value="chase_rate">Chase rate (200 questions)</option>
      <option value="milestone">Milestone (200 questions)</option>
    </select>
  </div>
  <div class="chart" id="ch-type"></div>
  <p class="note">One seed at c = 0.4 (<code>sweep-c0.4-s2</code>) scored @@s2_mile@@% on milestone questions while scoring
  @@s2_rr@@% on run rate and @@s2_cr@@% on chase rate (@@s2_all@@% overall). A later check of the raw model output showed why: this adapter often repeats its closing marker and answer (for example <code>&lt;/think&gt;Final answer: 312&lt;/think&gt;Final answer: 312</code>). The evaluation server removes the markers, the two copies run together ("Final answer: 312312"), and the exact check marks the answer wrong; 108 of this run's 117 wrong answers are of this kind. Scored on the raw text (600 answers, one per question), the same adapter is 99.17% correct. The training reward did not penalise the repetition.</p>
</section>

<section aria-labelledby="h-train">
  <h2 id="h-train">Training curves</h2>
  <p class="sub">One line per cricket run, 60 steps each; colour is the setting (fixed coefficient, accuracy-gated, or target-length controller). Hover over the plot for run, step and value.</p>
  <div class="controls">
    <label for="train-sel">Metric</label>
    <select id="train-sel">
      <option value="1">Average reward per step</option>
      <option value="2">Mean answer length (tokens)</option>
      <option value="3">Step time (seconds)</option>
    </select>
    <span id="train-checks" role="group" aria-label="Settings shown" style="display:inline-flex;flex-wrap:wrap;gap:6px 14px"></span>
  </div>
  <div class="chart" id="ch-train"></div>
  <p class="note" id="train-note"></p>
  <p class="note">Mean step time, first 10 steps &rarr; last 10 steps: c = 0: @@c0_step_first@@ &rarr; @@c0_step_last@@ s;
  c = 0.1: @@c01_step_first@@ &rarr; @@c01_step_last@@ s; c = 0.4: @@c04_step_first@@ &rarr; @@c04_step_last@@ s;
  c = 1.0: @@c10_step_first@@ &rarr; @@c10_step_last@@ s.
  Mean training GPU-hours per run from Slurm elapsed time (16 GPUs; includes start-up, and for resumed runs the steps repeated after the checkpoint):
  c = 0: @@c0_gpuh@@; c = 0.1: @@c01_gpuh@@; c = 0.4: @@c04_gpuh@@; c = 1.0: @@c10_gpuh@@.
  The chart includes the extra seeds (4 and 5) at c = 0.1 and 0.4. @@n_resumed@@ of the 12 original runs hit the job time limit and were resumed from a checkpoint; for those, each step shows the value from the later log.</p>
</section>


<section aria-labelledby="h-phase">
  <h2 id="h-phase">Where the time goes in a step</h2>
  <p class="sub">Seconds per phase of each training step, from the training log. Choose a run, then play or drag the slider: the bar shows the selected step,
  drawn to the same scale as the slowest step of that run, so it shrinks as the step gets faster.</p>
  <div class="controls">
    <label for="ph-run">Run (all @@n_tel@@ runs)</label><select id="ph-run"></select>
  </div>
  <div class="player">
    <button type="button" id="ph-play" aria-pressed="false">Play</button>
    <input type="range" id="ph-step" min="1" max="60" step="1" value="1" aria-label="Training step">
    <output id="ph-out" for="ph-step"></output>
  </div>
  <div class="stack" id="ph-bar" role="img" aria-label="Phase times of the selected step"></div>
  <ul class="pleg" id="ph-leg"></ul>
  <p class="note" id="ph-info" aria-live="off"></p>
  <div class="chart" id="ch-phase"></div>
  <h3>Share of step time by setting (all @@n_tel@@ runs)</h3>
  <div class="controls">
    <div class="seg" id="ph-seg" role="group" aria-label="Steps averaged">
      <button type="button" data-r="all" aria-pressed="true">Steps 2&ndash;60</button>
      <button type="button" data-r="early" aria-pressed="false">Steps 2&ndash;10</button>
      <button type="button" data-r="late" aria-pressed="false">Steps 51&ndash;60</button>
    </div>
  </div>
  <div id="ph-sum"></div>
  <p style="max-width:90ch"><strong>What the data shows</strong> (cricket runs with a fixed coefficient; the bars above also show the baselines and GSM8K). In steps 2&ndash;10 generation takes @@gen_early_lo@@&ndash;@@gen_early_hi@@ s per step at every coefficient.
  By steps 51&ndash;60 it is @@ph_c0_late_gen@@ s at c = 0, @@ph_c01_late_gen@@ s at c = 0.1, @@ph_c04_late_gen@@ s at c = 0.4 and @@ph_c10_late_gen@@ s at c = 1.0.
  Log-probabilities and the gradient update also get shorter with the answers. The refit does not: it stays between @@refit_lo@@ and @@refit_hi@@ s in every coefficient and period
  (the weight transfer itself is about @@transfer@@ s of that). So in the last ten steps at c = 1.0 the refit (@@ph_c10_late_refit@@ s, @@ph_c10_late_refitp@@% of the step) takes longer than
  generation (@@ph_c10_late_gen@@ s, @@ph_c10_late_genp@@%), while at c = 0 generation is still @@ph_c0_late_genp@@% of the step and the refit @@ph_c0_late_refitp@@%.
  Averaged over steps 2&ndash;60, generation / refit / policy training take @@ph_c0_all_genp@@% / @@ph_c0_all_refitp@@% / @@ph_c0_all_trainp@@% of a @@ph_c0_all_total@@ s step at c = 0 and
  @@ph_c10_all_genp@@% / @@ph_c10_all_refitp@@% / @@ph_c10_all_trainp@@% of a @@ph_c10_all_total@@ s step at c = 1.0.</p>
  <p class="note">Groups: generation = <code>generation</code>; refit = <code>prepare_for_generation_total</code>; log-probabilities = <code>logprob_inference_prep</code> + <code>policy_and_reference_logprobs</code>;
  policy training = <code>training_prep</code> + <code>policy_training</code>; checkpointing and other = <code>checkpointing</code> (logged every 5 steps, about @@ckpt_s@@ s when written) + step time not covered by a logged phase.
  The first step after a start or a resume is slower because of warm-up (mean @@warm_first@@ s against @@warm_next@@ s for the step after it, over the @@warm_n@@ jobs of all @@n_tel@@ runs that logged steps).
  Step 1 is left out of the averages; the first step after a resume is not.</p>
</section>

<section aria-labelledby="h-eng">
  <h2 id="h-eng">vLLM engines: busy versus idle</h2>
  <p class="sub">During the generation phase of each step, the training log records how long the 16 vLLM engines were busy and idle on average, and the largest number of requests in flight on one engine.</p>
  <div class="controls">
    <label for="eng-task">Task</label>
    <select id="eng-task"><option value="c">Cricket (@@n_ck_tel@@ runs)</option><option value="g">GSM8K (@@n_gs_tel@@ runs)</option></select>
    <label for="eng-sel">Metric</label>
    <select id="eng-sel">
      <option value="busy">Busy share of the generation phase (%)</option>
      <option value="active">Mean active time per engine (seconds)</option>
      <option value="idle">Mean idle time per engine (seconds)</option>
      <option value="inflight">Largest number of requests in flight on one engine</option>
    </select>
    <span id="eng-checks" role="group" aria-label="Settings shown" style="display:inline-flex;flex-wrap:wrap;gap:6px 14px"></span>
  </div>
  <div class="chart" id="ch-eng"></div>
  <p class="note" id="eng-note"></p>
  <p style="max-width:90ch"><strong>What the data shows</strong> (cricket runs with a fixed coefficient; choose the task and tick the settings to see the others). Busy share = active / (active + idle). In steps 2&ndash;10 the engines are busy
  @@eng_c0_early_busy@@% (c = 0), @@eng_c01_early_busy@@% (c = 0.1), @@eng_c04_early_busy@@% (c = 0.4) and @@eng_c10_early_busy@@% (c = 1.0) of the generation phase.
  In steps 51&ndash;60 that is @@eng_c0_late_busy@@%, @@eng_c01_late_busy@@%, @@eng_c04_late_busy@@% and @@eng_c10_late_busy@@%.
  At c = 1.0 the engines are then active for @@eng_c10_late_active@@ s and idle for @@eng_c10_late_idle@@ s per step. So as answers shorten, a growing part of the remaining generation phase is
  engines waiting, not decoding; generation capacity is not what limits the late steps. The log does not say what the engines wait for.
  The largest number of requests in flight on one engine averages @@infl_lo@@&ndash;@@infl_hi@@ across the four coefficients (512 requests over 16 engines is 32 each if spread evenly).</p>
</section>

<section aria-labelledby="h-health">
  <h2 id="h-health">Training health</h2>
  <p class="sub">Loss and generation KL error per step. The KL error is the mismatch between the log-probabilities of the vLLM sampler and of the trainer, a check that the weights pushed to vLLM match the trainer's.</p>
  <div class="controls">
    <label for="health-task">Task</label>
    <select id="health-task"><option value="c">Cricket (@@n_ck_tel@@ runs)</option><option value="g">GSM8K (@@n_gs_tel@@ runs)</option></select>
    <label for="health-sel">Metric</label>
    <select id="health-sel">
      <option value="kl">Generation KL error</option>
      <option value="loss">Loss</option>
    </select>
    <span id="health-checks" role="group" aria-label="Settings shown" style="display:inline-flex;flex-wrap:wrap;gap:6px 14px"></span>
  </div>
  <div class="chart" id="ch-health"></div>
  <p class="note" id="health-note"></p>
  <p style="max-width:90ch"><strong>What the data shows.</strong> The generation KL error stayed between @@kl_min@@ and @@kl_max@@ over all @@kl_steps@@ steps of the @@n_tel@@ runs (median per setting @@kl_med_lo@@&ndash;@@kl_med_hi@@),
  including the steps after a resume. The highest values late in training are in <code>@@klr_run@@</code>: its mean over steps 51&ndash;60 is @@klr_last@@,
  against @@klr_first@@ over its first ten steps and @@klr_olo@@&ndash;@@klr_ohi@@ over steps 51&ndash;60 in the other @@klr_n_others@@ runs. For the fixed-coefficient cricket runs the median loss is @@loss_c0_med@@ at c = 0, @@loss_c01_med@@ at c = 0.1, @@loss_c04_med@@ at c = 0.4 and @@loss_c10_med@@ at c = 1.0, with single-step maxima of
  @@loss_c0_max@@, @@loss_c01_max@@, @@loss_c04_max@@ and @@loss_c10_max@@. The loss scale differs by orders of magnitude between c = 0 and the runs with a length term; the log does not explain why,
  so the loss is shown as a per-run signal and not for comparison across coefficients.</p>
</section>

<section aria-labelledby="h-gpu">
  <h2 id="h-gpu">GPU utilisation, memory, power and temperature during training</h2>
  <p class="sub">Per-minute means over all 16 GPUs of a training job (<code>nvidia-smi</code> every 15 s on each of the 4 nodes). Each GPU has 286,524 MiB (@@cap_gib@@ GiB).
  A resumed run has two jobs that ran hours apart; they are drawn one after the other against minutes of job time.</p>
  <div class="gtiles" id="gp-tiles"></div>
  <div class="controls">
    <label for="gp-run">Run (all @@n_tel@@ runs)</label><select id="gp-run"></select>
    <label for="gp-met">Metric</label>
    <select id="gp-met">
      <option value="util">Utilisation, mean of 16 GPUs (%)</option>
      <option value="mem">Memory in use per GPU, mean of 16 (GiB)</option>
      <option value="peak">Highest single-GPU memory (GiB)</option>
      <option value="power">Power per GPU, mean of 16 (W)</option>
      <option value="temp">Temperature, mean of 16 GPUs (&deg;C)</option>
      <option value="tmax">Hottest GPU (&deg;C)</option>
    </select>
  </div>
  <div class="chart" id="ch-gpu"></div>
  <h3>Replay</h3>
  <div class="player">
    <button type="button" id="gp-play" aria-pressed="false">Play</button>
    <input type="range" id="gp-min" min="0" max="1" step="1" value="0" aria-label="Minute of job time">
    <output id="gp-out" for="gp-min"></output>
  </div>
  <div id="gp-meters"></div>
  <p class="note" id="gp-info"></p>
  <p style="max-width:90ch"><strong>What the data shows.</strong> Estimated energy per training run (sum over job minutes of mean power &times; 16 GPUs):
  @@g_c0_kwh@@ kWh at c = 0 (seeds @@g_c0_kwh_lo@@&ndash;@@g_c0_kwh_hi@@), @@g_c01_kwh@@ kWh at c = 0.1 (@@g_c01_kwh_lo@@&ndash;@@g_c01_kwh_hi@@),
  @@g_c04_kwh@@ kWh at c = 0.4 (@@g_c04_kwh_lo@@&ndash;@@g_c04_kwh_hi@@) and @@g_c10_kwh@@ kWh at c = 1.0 (@@g_c10_kwh_lo@@&ndash;@@g_c10_kwh_hi@@).
  The difference is almost entirely run time (@@g_c0_minutes@@ against @@g_c10_minutes@@ job minutes on average): mean power per GPU is @@g_c0_power@@ W at c = 0 and @@g_c10_power@@ W at c = 1.0,
  against about @@empty_power@@ W in the minutes before anything is loaded on the GPUs.
  Long-answer (c = 0) and short-answer (c = 1.0) runs differ little in utilisation: @@g_c0_util@@% against @@g_c10_util@@% averaged over all job minutes
  (@@g_c0_util_loaded@@% against @@g_c10_util_loaded@@% once the models are loaded). Mean memory in use per GPU once loaded is @@g_c0_mem_gib@@ GiB (@@g_c0_mem_pct@@% of a GPU) at c = 0
  and @@g_c10_mem_gib@@ GiB (@@g_c10_mem_pct@@%) at c = 1.0. The highest single-GPU value is the same in both: @@g_c0_peak_gib@@ GiB (@@g_c0_peak_pct@@%) and @@g_c10_peak_gib@@ GiB (@@g_c10_peak_pct@@%),
  so close to half of each GPU's memory was never used.</p>
  <p class="note">These are means over 16 GPUs and over a minute. Generation and training alternate within a minute and across GPUs, so the figures do not show how busy a single GPU is inside one phase.
  Energy includes job start-up and, for resumed runs, the second start-up and the steps repeated after the checkpoint.
  In the replay, the training step shown for a minute is an estimate: the logged step times are laid end to end from an estimated start of training about 9&ndash;10 minutes into the job, so it can be off by about a minute.
  @@n_nostep@@ runs have a short second job that logged no training steps: a spare resume job that started, found the run finished and stopped after @@nostep_min_lo@@&ndash;@@nostep_min_hi@@ minutes. Its GPU minutes are counted in the run's job time and energy (@@nostep_kwh_sum@@ kWh over all such jobs).
  The tiles show the mean per setting over all @@n_tel@@ runs.</p>
</section>


<section aria-labelledby="h-xgpu">
  <h2 id="h-xgpu">GPU power, utilisation and memory across runs</h2>
  <p class="sub">The same per-minute GPU data as above, compared across all @@n_tel@@ runs: @@n_ck_tel@@ on cricket and @@n_gs_tel@@ on GSM8K. Colour is the setting: one colour per fixed coefficient, plus one for the accuracy-gated baseline and one for the target-length controller.
  Filled bars are cricket, outlined bars are GSM8K, and the two adaptive baselines also carry a dashed outline.
  "Once loaded" means the minutes in which the mean memory in use per GPU is at least 10,000 MiB, which leaves out job start-up and shut-down.</p>
  <h3>Per-run comparison</h3>
  <div class="controls">
    <label for="xb-met">Metric</label>
    <select id="xb-met">
      <option value="power">Mean power per GPU (W)</option>
      <option value="kw">Mean total power of the 16 GPUs (kW)</option>
      <option value="kwh">Training energy per run (kWh)</option>
      <option value="util">Mean GPU utilisation (%)</option>
      <option value="mem">Mean memory per GPU once loaded (GiB)</option>
      <option value="peak">Peak single-GPU memory (GiB)</option>
      <option value="minutes">Job minutes</option>
    </select>
    <label><input type="checkbox" id="xb-sort"> Sort by value</label>
  </div>
  <div class="legend" id="xb-legend" aria-hidden="true"></div>
  <div class="chart" id="ch-xbars"></div>
  <p class="note" id="xb-note"></p>
  <h3>All runs of one task over job time</h3>
  <div class="controls">
    <label for="xo-task">Task</label>
    <select id="xo-task"><option value="c">Cricket (@@n_ck_tel@@ runs)</option><option value="g">GSM8K (@@n_gs_tel@@ runs)</option></select>
    <label for="xo-met">Metric</label>
    <select id="xo-met">
      <option value="power">Power per GPU, mean of 16 (W)</option>
      <option value="util">Utilisation, mean of 16 GPUs (%)</option>
      <option value="mem">Memory in use per GPU, mean of 16 (GiB)</option>
      <option value="peak">Highest single-GPU memory (GiB)</option>
    </select>
    <span id="xo-checks" role="group" aria-label="Settings shown" style="display:inline-flex;flex-wrap:wrap;gap:6px 14px"></span>
    <label><input type="checkbox" id="xo-smooth"> Smooth (moving average over 5 minutes)</label>
  </div>
  <div class="chart" id="ch-xover"></div>
  <p class="note">For a run with two jobs, the minutes of the second job follow directly after those of the first: the hours between the jobs are removed so that the curves can be compared. Each job still begins with its own start-up minutes, visible as a dip.
  The moving average is taken inside each job, never across the join.</p>
  <h3>Power per GPU, every run</h3>
  <div class="player">
    <button type="button" id="xs-play" aria-pressed="false">Play</button>
    <input type="range" id="xs-min" min="0" max="1" step="1" value="0" aria-label="Minute of job time">
    <output id="xs-out" for="xs-min"></output>
  </div>
  <div class="xgrid" id="xs-grid"></div>
  <p class="note" id="xs-note"></p>
  <p style="max-width:90ch"><strong>What the data shows.</strong>
  <strong>Power.</strong> Mean power per GPU is nearly the same in every run: @@x_ck_pw_lo@@&ndash;@@x_ck_pw_hi@@ W in the @@n_ck_tel@@ cricket runs and @@x_gs_pw_lo@@&ndash;@@x_gs_pw_hi@@ W in the @@n_gs_tel@@ GSM8K runs
  (@@x_all_kw_lo@@&ndash;@@x_all_kw_hi@@ kW for the 16 GPUs). By fixed coefficient the cricket means are @@g_c0_power@@, @@g_c01_power@@, @@g_c04_power@@ and @@g_c10_power@@ W (c = 0, 0.1, 0.4, 1.0)
  and the GSM8K means @@xg_c0_power@@, @@xg_c01_power@@ and @@xg_c04_power@@ W (c = 0, 0.1, 0.4). Before anything is loaded the GPUs already draw about @@empty_power@@ W (cricket jobs) and @@x_gs_empty@@ W (GSM8K jobs),
  which is about @@x_idle_share@@% of the mean power over a run.
  <strong>Energy.</strong> Because power barely moves, energy follows run time. The most energy was used by <code>@@x_ehi_run@@</code> (@@x_ehi_kwh@@ kWh, @@x_ehi_min@@ job minutes at @@x_ehi_pw@@ W per GPU)
  and the least by <code>@@x_elo_run@@</code> (@@x_elo_kwh@@ kWh, @@x_elo_min@@ minutes at @@x_elo_pw@@ W): @@x_e_ratio@@&times; the energy from @@x_min_ratio@@&times; the minutes and @@x_pw_ratio@@&times; the power.
  The longest runs are those that hit the time limit and needed a second job. Mean energy per run with a fixed coefficient is @@g_c0_kwh@@, @@g_c01_kwh@@, @@g_c04_kwh@@ and @@g_c10_kwh@@ kWh on cricket (c = 0, 0.1, 0.4, 1.0)
  and @@xg_c0_kwh@@, @@xg_c01_kwh@@ and @@xg_c04_kwh@@ kWh on GSM8K (c = 0, 0.1, 0.4). All @@n_tel@@ runs together used about @@x_all_kwh@@ kWh of GPU energy (cricket @@x_ck_kwh@@, GSM8K @@x_gs_kwh@@).
  <strong>Utilisation.</strong> Mean utilisation over all job minutes is @@x_ck_ut_lo@@&ndash;@@x_ck_ut_hi@@% in the cricket runs and @@x_gs_ut_lo@@&ndash;@@x_gs_ut_hi@@% in the GSM8K runs
  (@@x_ck_utl_lo@@&ndash;@@x_ck_utl_hi@@% and @@x_gs_utl_lo@@&ndash;@@x_gs_utl_hi@@% once loaded). By fixed coefficient the means are @@g_c0_util@@, @@g_c01_util@@, @@g_c04_util@@ and @@g_c10_util@@% for cricket and @@xg_c0_util@@, @@xg_c01_util@@ and @@xg_c04_util@@% for GSM8K, with no consistent trend.
  <strong>Memory.</strong> Among the fixed coefficients, mean memory in use per GPU once loaded is lowest at the largest coefficient of each task: @@g_c0_mem_gib@@, @@g_c01_mem_gib@@, @@g_c04_mem_gib@@ and @@g_c10_mem_gib@@ GiB for cricket
  (c = 0, 0.1, 0.4, 1.0) and @@xg_c0_mem@@, @@xg_c01_mem@@ and @@xg_c04_mem@@ GiB for GSM8K (c = 0, 0.1, 0.4). The peak on a single GPU is the same in all @@n_tel@@ runs, @@x_all_pk_lo@@&ndash;@@x_all_pk_hi@@ GiB, that is
  @@x_all_pkp_lo@@&ndash;@@x_all_pkp_hi@@% of the @@cap_gib@@ GiB of a GPU.
  <strong>GSM8K against cricket.</strong> The GSM8K runs draw less power per GPU (mean @@x_gs_pw_mean@@ W against @@x_ck_pw_mean@@ W) and show lower utilisation (mean @@x_gs_ut_mean@@% against @@x_ck_ut_mean@@%);
  memory in use and peak memory are about the same. The data do not say why power and utilisation are lower on GSM8K.</p>
  <p style="max-width:90ch"><strong>The adaptive baselines.</strong> On cricket the accuracy-gated runs used @@xb_ck_gated_kwh@@ kWh per run (@@xb_ck_gated_kwh_lo@@&ndash;@@xb_ck_gated_kwh_hi@@) over @@xb_ck_gated_min@@ job minutes and the target-length runs @@xb_ck_lagr_kwh@@ kWh (@@xb_ck_lagr_kwh_lo@@&ndash;@@xb_ck_lagr_kwh_hi@@) over @@xb_ck_lagr_min@@ minutes,
  against @@g_c04_kwh@@ kWh (@@g_c04_kwh_lo@@&ndash;@@g_c04_kwh_hi@@) over @@g_c04_minutes@@ minutes for fixed c = 0.4 and @@g_c01_kwh@@ kWh over @@g_c01_minutes@@ minutes for fixed c = 0.1. The ranges of the baselines overlap that of fixed c = 0.4, so no difference in training energy is established.
  Every baseline run includes a spare resume job of about ten minutes that did no training (@@nostep_kwh_lo@@&ndash;@@nostep_kwh_hi@@ kWh each), which the fixed c = 0.4 runs do not have; that job also lowers the baselines' mean power
  (@@xb_ck_gated_power@@ and @@xb_ck_lagr_power@@ W against @@g_c04_power@@ W) and mean utilisation (@@xb_ck_gated_util@@ and @@xb_ck_lagr_util@@% against @@g_c04_util@@%) over all job minutes.
  Mean memory in use once loaded is @@xb_ck_gated_mem@@ and @@xb_ck_lagr_mem@@ GiB against @@g_c04_mem_gib@@ GiB. In the last ten steps a baseline step takes @@xb_ck_gated_late@@ s (gated) and @@xb_ck_lagr_late@@ s (target-length) against @@ph_c04_late_total@@ s for fixed c = 0.4, in line with their shorter answers.
  On GSM8K, with two runs per baseline, the gated runs used @@xb_gs_gated_kwh@@ kWh over @@xb_gs_gated_min@@ minutes and the target-length runs @@xb_gs_lagr_kwh@@ kWh over @@xb_gs_lagr_min@@ minutes (both target-length runs hit the time limit and were resumed),
  against @@xg_c0_kwh@@, @@xg_c01_kwh@@ and @@xg_c04_kwh@@ kWh for fixed c = 0, 0.1 and 0.4.</p>
  <p class="note">Utilisation and power are means over 16 GPUs and over whole minutes, including start-up and any spare resume job, so they understate how busy a GPU is inside a generation or training phase. Energy is the sum over job minutes of mean power per GPU &times; 16 / 60.
  Seeds per setting differ: three or five for the fixed coefficients on cricket, three on GSM8K, three per baseline on cricket and two on GSM8K.</p>
</section>

<section aria-labelledby="h-energy">
  <h2 id="h-energy">Throughput and energy</h2>
  <p class="sub">Measured during the evaluation run on one serving GPU. Bars are the mean of the seeds (three at c = 0 and 1.0, five at c = 0.1 and 0.4); dots are the individual seeds;
  the dashed line is the base model (one evaluation).</p>
  <div class="controls">
    <label for="en-sel">Metric</label>
    <select id="en-sel">
      <option value="mwh">Energy per correct answer (mWh)</option>
      <option value="aps">Answers per second</option>
      <option value="power">Average GPU power (W)</option>
    </select>
  </div>
  <div class="chart" id="ch-energy"></div>
  <p class="note">Energy is one evaluation run per adapter, with @@ps_lo@@ to @@ps_hi@@ power samples per tuned run (15 s apart), so individual values are coarse.
  Durations include NeMo Gym start-up, which understates answers per second for the short runs. Idle power with the model loaded (about 490&ndash;520 W) is included.</p>
@@ED_ENERGY@@
</section>

<section aria-labelledby="h-arch">
  <h2 id="h-arch">Three architectures, one harness</h2>
  <p class="sub">Base model versus RL-tuned adapter, all evaluated with the same NeMo Gym harness. The Nemotron adapter was trained with NeMo RL (GRPO, 100 steps, c = 0.4);
  the two Qwen adapters were trained with the project's own RLVR script, not NeMo RL.</p>
  <div class="controls">
    <div class="seg" id="ar-seg" role="group" aria-label="Metric">
      <button type="button" data-m="acc" aria-pressed="true">Accuracy</button>
      <button type="button" data-m="tok" aria-pressed="false">Output tokens</button>
      <button type="button" data-m="trunc" aria-pressed="false">Cut-off rate</button>
      <button type="button" data-m="mwh" aria-pressed="false">Energy per correct answer</button>
    </div>
  </div>
  <div class="arch" id="ch-arch"></div>
  <p class="note" id="ar-note"></p>
</section>

<section aria-labelledby="h-cost">
  <h2 id="h-cost">Training cost</h2>
  <p class="sub">Earlier runs on the same task, from the project's run tracker. <span class="flag">different scorer</span>
  Rows marked <code>eval.py</code> were scored with a different script from the NeMo Gym harness used elsewhere in this report, so they are only roughly comparable with it and with the last two rows.</p>
  <div class="tablewrap"><table id="tb-cost">
    <thead><tr><th class="l">Method</th><th class="l">Model</th><th>GPUs &times; hours</th><th class="l">GPU-hours</th>
      <th>Accuracy before &rarr; after</th><th>Tokens before &rarr; after</th><th class="l">Scored with</th></tr></thead>
    <tbody></tbody></table></div>
  <h3>Compute for this report</h3>
  <p style="max-width:90ch">All @@all_runs@@ training runs, by task. Each run is one adapter trained for 60 steps on 4 nodes (16 GPUs) and then evaluated.</p>
  <div class="tablewrap"><table>
    <thead><tr><th class="l">Task</th><th>Training runs</th><th>Of which</th><th>Training jobs</th><th>Training node-hours</th><th>Training GPU-hours</th><th>GPU energy (kWh)</th><th>Evaluation jobs</th></tr></thead>
    <tbody>
      <tr><td>Cricket</td><td><strong>@@ct_ck_runs@@</strong></td><td class="wrap" style="text-align:right">16 fixed-coefficient (c = 0, 0.1, 0.4, 1.0), 3 accuracy-gated, 3 target-length</td><td>@@ct_ck_jobs@@</td><td>@@ct_ck_node_h@@</td><td>@@ct_ck_gpu_h@@</td><td>@@ct_ck_kwh@@</td><td>22</td></tr>
      <tr><td>GSM8K</td><td><strong>@@ct_gs_runs@@</strong></td><td class="wrap" style="text-align:right">9 fixed-coefficient (c = 0, 0.1, 0.4), 2 accuracy-gated, 2 target-length, 5 control runs (3 without reward normalisation, 1 unchanged rerun, 1 format-aware reward)</td><td>@@ct_gs_jobs@@</td><td>@@ct_gs_node_h@@</td><td>@@ct_gs_gpu_h@@</td><td>@@ct_gs_kwh@@</td><td>14 (includes the base model)</td></tr>
      <tr><td><strong>All</strong></td><td><strong>@@all_runs@@</strong></td><td></td><td>@@ct_all_jobs@@</td><td>@@ct_all_node_h@@</td><td><strong>@@ct_all_gpu_h@@</strong></td><td><strong>@@x_all_kwh@@</strong></td><td>@@all_eval_jobs@@</td></tr>
    </tbody></table></div>
  <p class="note">Training figures are from the GPU logs of each run's jobs (job minutes &times; 4 nodes &times; 4 GPUs). Slurm's elapsed time gives nearly the same total: @@all_train_gpu_h@@ GPU-hours (@@all_node_h@@ node-hours) of training in @@all_train_jobs@@ jobs, and @@all_eval_gpu_h@@ GPU-hours of evaluation (one GPU serves the model in each evaluation job).
  The runs were submitted in three batches: the first cricket sweep (12 runs, @@train_gpu_h@@ GPU-hours), the first GSM8K runs (6 runs, @@gs_train_gpu_h@@ GPU-hours), and the extra seeds and baselines on both tasks (@@mt_runs@@ runs, @@mt_gpu_h@@ GPU-hours).
  Not counted: the GSM8K download job, @@mt_smoke@@ single-node smoke tests of the training script (@@mt_smoke_h@@ node-hours) and @@mt_probe@@ single-node raw-text diagnostic jobs (@@mt_probe_h@@ node-hours).</p>
  <p class="note">GPU-hours for the earlier runs are as recorded in the tracker (GPUs &times; wall-clock hours, rounded). The sweep row is the mean per run from Slurm elapsed time:
  @@train_gpu_h@@ GPU-hours over 12 runs = @@gpuh_per_run@@ GPU-hours per run; its accuracy and token ranges are across the four coefficients.</p>
@@ED_COST@@
</section>

<section aria-labelledby="h-table">
  <h2 id="h-table">All @@n_ck@@ fixed-coefficient cricket runs</h2>
  <p class="sub">Select a column header to sort; select it again to reverse the order.</p>
  <div class="tablewrap"><table id="tb-runs">
    <thead><tr></tr></thead><tbody></tbody></table></div>
  <p class="note">Accuracy, cut-off and per-type columns are percentages of 2,400 (overall) or 800 (per type) sampled answers. Power is the mean of the serving GPU during the evaluation.
  "Doubled" is the number of wrong answers whose parsed number is the correct number written two or three times in a row; "If doubled counted" is an estimate of the accuracy with those answers counted as correct, not a measurement.</p>
</section>


<section aria-labelledby="h-gsm">
  <h2 id="h-gsm">Second task: GSM8K</h2>
  <p class="sub">The same model and training recipe on GSM8K, with c = 0, 0.1 and 0.4 and three seeds each. Each point is one evaluation of 5,276 answers
  (1,319 test problems &times; 4). Base model: @@gs_base_acc@@% accuracy, @@gs_base_tok@@ mean output tokens, @@gs_base_trunc@@% of answers cut off.</p>
  <h3>Accuracy versus answer length</h3>
  <div class="controls">
    <label><input type="checkbox" id="gs-means"> Show per-coefficient means with min&ndash;max whiskers</label>
    <label><input type="checkbox" id="gs-zoom"> Zoom to 91&ndash;97% (hides the two harness scores below 91%)</label>
  </div>
  <div class="legend" id="gs-legend" role="group" aria-label="Series shown in the GSM8K scatter plot"></div>
  <div class="chart" id="ch-gscatter"></div>
  <p class="note">The token axis is logarithmic. Filled markers are harness scores. Two seed-3 runs, <code>gsm8k-c0.1-s3</code> (@@rp_q01_acc@@%) and <code>gsm8k-c0.4-s3</code> (@@rp_q04_acc@@%), repeat their answer;
  for them a hollow marker joined by a dashed line shows the estimate if doubled answers were counted as correct (@@rp_q01_adj@@% and @@rp_q04_adj@@%). The estimate is computed from counts and is not a measurement.
  The other @@gs_n_clean@@ tuned runs lie between @@gs_acc_lo@@% and @@gs_acc_hi@@%; the zoomed view does not start at zero. With the means shown, the filled mean is the harness mean and the hollow mean the estimate.
  The five control runs of 2026-11-30 are drawn as yellow squares (no reward normalisation) and red diamonds (unchanged rerun and format-aware reward); they are not part of the means.</p>
  <h3>Throughput and energy</h3>
  <div class="controls">
    <label for="gen-sel">Metric</label>
    <select id="gen-sel">
      <option value="mwh">Energy per correct answer (mWh)</option>
      <option value="aps">Answers per second</option>
      <option value="power">Average GPU power (W)</option>
    </select>
  </div>
  <div class="chart" id="ch-genergy"></div>
  <p class="note">Bars are the mean of three seeds; dots are the seeds; the dashed line is the base model. One evaluation run per adapter; the same measurement caveats as for cricket apply.
  Energy per correct answer uses the harness count of correct answers, so it is higher for the two runs that repeat their answer (the highest dots at c = 0.1 and c = 0.4).</p>
  <h3>Training curves</h3>
  <div class="controls">
    <label for="gtrain-sel">Metric</label>
    <select id="gtrain-sel">
      <option value="1">Average reward per step</option>
      <option value="2">Mean answer length (tokens)</option>
      <option value="3">Step time (seconds)</option>
    </select>
    <span id="gtrain-checks" role="group" aria-label="Settings shown" style="display:inline-flex;flex-wrap:wrap;gap:6px 14px"></span>
  </div>
  <div class="chart" id="ch-gtrain"></div>
  <p class="note" id="gtrain-note"></p>
  <h3>All GSM8K evaluations</h3>
  <div class="tablewrap"><table id="tb-gsm">
    <thead><tr><th class="l">Run</th><th>Coefficient</th><th>Seed</th><th>Accuracy % (harness)</th><th>Doubled of wrong</th><th>If doubled counted % (estimate)</th><th>Gain over base (points)</th><th>Tokens</th><th>Cut-off %</th>
      <th>Answers/s</th><th>GPU power W</th><th>mWh/correct</th></tr></thead><tbody></tbody></table></div>
  <p class="note">@@gs_n_timeout@@ of the first training jobs hit the time limit; those runs (@@gs_resumed_runs@@) were finished by a second job, and each step shows the value from the later log.
  @@gs_unattr@@
  The evaluations of the resumed runs were made after their resume jobs finished, on the step-60 adapters: the evaluation jobs were submitted earlier (hence the lower job ids) but were re-chained to wait for the resume jobs, and Slurm's start times confirm the order (for example, resume job 172714 ran 16:27 to 16:49 and evaluation 172142 started at 16:50 on 2026-11-28).</p>
  <h3>Cricket and GSM8K on the same axes</h3>
  <p class="sub">Change relative to each task's own base model, per coefficient (means of seeds: three or five for cricket, three for GSM8K). GSM8K was not run at c = 1.0.
  GSM8K is shown twice: with the harness scores, and with the estimate in which doubled answers are counted as correct.</p>
  <div class="controls">
    <div class="seg" id="cmp-seg" role="group" aria-label="Comparison metric">
      <button type="button" data-r="gain" aria-pressed="true">Accuracy gain (points)</button>
      <button type="button" data-r="tokred" aria-pressed="false">Token reduction (%)</button>
      <button type="button" data-r="efac" aria-pressed="false">Energy reduction factor</button>
    </div>
  </div>
  <div class="arch" id="ch-cmp"></div>
  <p class="note" id="cmp-note"></p>
  <p style="max-width:90ch"><strong>What the data shows.</strong> With the harness scores, the mean change against the base model is @@gs_c0_gain@@ points at c = 0, @@gs_c01_gain@@ at c = 0.1 and @@gs_c04_gain@@ at c = 0.4;
  the two negative values come from the two seed-3 runs that repeat their answer. With doubled answers counted as correct (an estimate) the changes are @@gs_c0_gain_adj@@, @@gs_c01_gain_adj@@ and @@gs_c04_gain_adj@@ points.
  In the @@gs_n_clean@@ runs without the defect the gain is @@gs_rgain_lo@@ to @@gs_rgain_hi@@ points, smaller than on cricket (+@@ck_c0_gain@@, +@@ck_c01_gain@@ and +@@ck_c04_gain@@ points), where the base model starts lower (@@base_acc2@@% against @@gs_base_acc@@% on GSM8K).
  Answers shorten on both tasks at every coefficient, including c = 0. The energy per correct answer falls by a factor of @@gs_c0_efac@@, @@gs_c01_efac@@ and @@gs_c04_efac@@ on GSM8K with the harness counts
  (@@gs_c0_efac_adj@@, @@gs_c01_efac_adj@@ and @@gs_c04_efac_adj@@ with the estimate) against @@ck_c0_efac@@, @@ck_c01_efac@@ and @@ck_c04_efac@@ on cricket.</p>
@@ED_NORM@@
</section>


<section aria-labelledby="h-bl">
  <h2 id="h-bl">Adaptive baselines</h2>
  <p class="sub">Two published ideas for setting the length penalty during training, run with the same model, data, reward environment and evaluation harness as the fixed coefficients.
  Both are our re-implementations inside our reward environment, not the authors' code, and their thresholds were chosen by us and not tuned.</p>
  <ul>
    <li><strong>Accuracy-gated length term</strong> (runs <code>gated-c0.4-s1..3</code>; in the style of Short-RL, arXiv 2505.12284, and AALC, arXiv 2506.20160): the coefficient 0.4 is applied only while the accuracy of the last training step (512 answers) is at least 95%; otherwise the coefficient is 0.</li>
    <li><strong>Target-length controller</strong> (runs <code>lagr-c0-s1..3</code>; in the style of LEASH, ACL 2026): the coefficient starts at 0 and after every step moves by 0.02 &times; (mean tokens of correct answers &minus; 256) / 256, clipped to the range 0 to 2.</li>
  </ul>
  <h3>Accuracy versus answer length on cricket</h3>
  <div class="controls">
    <label><input type="checkbox" id="bs-means"> Show per-method means with min&ndash;max whiskers</label>
  </div>
  <div class="legend" id="bs-legend" role="group" aria-label="Methods shown in the baseline scatter plot"></div>
  <div class="chart" id="ch-bscatter"></div>
  <p class="note">Each point is one evaluation of 2,400 answers; filled markers are harness scores. The accuracy axis starts at 94.5%, not at zero. For the two runs that repeat their answer (<code>sweep-c0.4-s2</code>, <code>gated-c0.4-s3</code>)
  a hollow marker joined by a dashed line shows the estimate if doubled answers were counted as correct.</p>
  <h3>Results per run</h3>
  <div class="tablewrap"><table id="tb-bl">
    <thead><tr><th class="l">Method</th><th class="l">Run</th><th>Accuracy % (harness)</th><th>If doubled counted % (estimate)</th><th>Tokens</th><th>Answers/s</th><th>mWh/correct</th><th>Doubled of wrong</th></tr></thead>
    <tbody></tbody></table></div>
  <h3>Controller history during training</h3>
  <p class="sub">What each baseline did step by step. Lines are revealed up to the selected step; the selected run is drawn strongly, the others faintly.</p>
  <div class="controls">
    <label for="ct-run">Run</label><select id="ct-run"></select>
    <label for="ct-met">Metric</label>
    <select id="ct-met">
      <option value="3">Length coefficient after the update</option>
      <option value="1">Accuracy of the step's 512 answers (%)</option>
      <option value="2">Mean tokens of the step's correct answers</option>
    </select>
  </div>
  <div class="player">
    <button type="button" id="ct-play" aria-pressed="false">Play</button>
    <input type="range" id="ct-step" min="1" max="60" step="1" value="60" aria-label="Training step">
    <output id="ct-out" for="ct-step"></output>
  </div>
  <div class="chart" id="ch-ctrl"></div>
  <p class="note" id="ct-info"></p>
  <p style="max-width:90ch"><strong>What the data shows.</strong>
  On cricket the accuracy-gated runs reach @@bg_acc@@% (@@bg_acc_lo@@&ndash;@@bg_acc_hi@@) at @@bg_tok@@ tokens (@@bg_tok_lo@@&ndash;@@bg_tok_hi@@) and the target-length runs @@bl_acc@@% (@@bl_acc_lo@@&ndash;@@bl_acc_hi@@) at @@bl_tok@@ tokens (@@bl_tok_lo@@&ndash;@@bl_tok_hi@@), three seeds each.
  Fixed c = 0.4 reaches @@c04_acc@@% (@@c04_acc_lo@@&ndash;@@c04_acc_hi@@) at @@c04_tok@@ tokens (@@c04_tok_lo@@&ndash;@@c04_tok_hi@@) and fixed c = 0.1 @@c01_acc@@% (@@c01_acc_lo@@&ndash;@@c01_acc_hi@@) at @@c01_tok@@ tokens, five seeds each.
  So both adaptive methods have a lower mean token count and a higher mean harness accuracy than fixed c = 0.4, but every range overlaps that of fixed c = 0.4, and with three seeds the difference is not established.
  Part of the accuracy difference is answer repetition: counting doubled answers as correct (an estimate), fixed c = 0.4 would be at @@c04_adj@@% and the gated runs at @@bg_adj@@%.
  Energy per correct answer is @@bg_mwh@@ mWh (gated) and @@bl_mwh@@ mWh (target-length) against @@c04_mwh@@ mWh for fixed c = 0.4.</p>
  <p style="max-width:90ch"><strong>The gate was open most of the time.</strong> The accuracy of a training step first reached 95% at step @@g_on_lo@@&ndash;@@g_on_hi@@, and the coefficient was 0.4 for @@g_steps_lo@@&ndash;@@g_steps_hi@@ of the 60 steps,
  so these runs behaved much like fixed c = 0.4 with a delayed start. One of the three (<code>gated-c0.4-s3</code>) shows answer repetition (@@rp_g3_dbl@@ of @@rp_g3_wrong@@ wrong answers).</p>
  <p style="max-width:90ch"><strong>The target-length controller ended well below its target.</strong> The mean length of correct answers fell below 256 tokens at step @@l_cross_lo@@&ndash;@@l_cross_hi@@, when the coefficient had already risen to its peak of @@l_peak_lo@@&ndash;@@l_peak_hi@@.
  From there the coefficient can only fall by 0.02 &times; (256 &minus; tokens) / 256 per step: about @@l_dec@@ per step at the @@l_l10_mean@@ tokens of the last ten steps, so it would need about @@l_steps_zero@@ more steps to return to zero.
  At step 60 it was still @@l_final_lo@@&ndash;@@l_final_hi@@, the correct answers of the last ten training steps averaged @@l_l10_lo@@&ndash;@@l_l10_hi@@ tokens, and the held-out answers @@l_ev_tok_lo@@&ndash;@@l_ev_tok_hi@@ tokens, against a target of 256.
  None of the three target-length runs shows answer repetition.</p>
  <p style="max-width:90ch"><strong>GSM8K.</strong> Two runs of each method. Accuracy-gated: 95.32% at 189 tokens and 95.32% at 110 tokens. Target-length controller: 95.53% at 189 tokens, and 92.04% at 507 tokens with 4.28% of answers cut off. For comparison, the fixed-coefficient GSM8K runs without answer repetition score about 95&ndash;96%, and the base model 91.91% at 776 tokens. On GSM8K the controller behaved differently from cricket: answers were already near the 256-token target, so the coefficient peaked at about 0.2 and fell back towards zero; in the second run the answers then grew longer again and the result is close to the base model's accuracy. With two runs per method this shows no advantage of either adaptive method over a small fixed coefficient on GSM8K.</p>
</section>

<section aria-labelledby="h-rep">
  <h2 id="h-rep">Answer repetition: an output-format failure under a length term</h2>
  <p class="sub">Found on 2026-11-29. Some adapters trained with a length term repeat the closing reasoning marker and the answer. The arithmetic is right, but the served answer is scored wrong.</p>
  <h3>The mechanism</h3>
  <div class="player"><button type="button" id="rp-play" aria-pressed="false">Play</button><span class="note" style="margin:0">Steps through the four stages</span></div>
  <ol class="flow rep" id="rp-flow">
    <li><b>Raw model output</b><span class="ds">the adapter closes its reasoning, answers, then does both again</span><code>...&lt;/think&gt;3
Final answer: 3&lt;/think&gt;3
Final answer: 3</code></li>
    <li><b>The evaluation server removes the markers</b><span class="ds">its reasoning parser strips <code style="display:inline;padding:1px 4px">&lt;/think&gt;</code> and what precedes it</span><code>3
Final answer: 33
Final answer: 3</code></li>
    <li><b>The copies run together</b><span class="ds">the first "Final answer" line now carries the number twice</span><code>Final answer: 33</code></li>
    <li><b>The exact check fails</b><span class="ds">the parsed number is not the correct number</span><code>33 &ne; 3  &rarr;  wrong</code></li>
  </ol>
  <p class="note">The first box is the example recorded for this defect. The second and third boxes are a schematic of the merge described in the diagnosis, not a captured server output: what is established is that the markers are removed,
  the copies run together into "Final answer: 33", and the exact check marks the answer wrong. The training reward did not penalise the repetition: the training-side parser scored these answers as correct.</p>
  <h3>How many answers are affected</h3>
  <p class="sub">Wrong answers per affected run, as a share of that run's evaluated answers. "Doubled" means the parsed number is the correct number written two or three times in a row (for example 88 for 8).</p>
  <div class="legend" aria-hidden="true"><span style="display:inline-flex;align-items:center;font-size:.88rem;margin-right:14px"><span class="chip cv-dbl"></span>wrong, doubled correct number</span>
    <span style="display:inline-flex;align-items:center;font-size:.88rem"><span class="chip cv-oth"></span>wrong for another reason</span></div>
  <div id="rp-bars"></div>
  <p class="note" id="rp-zero"></p>
  <h3>Harness score, estimate and raw-text check</h3>
  <div class="tablewrap"><table>
    <thead><tr><th class="l">Run</th><th>Answers</th><th>Wrong</th><th>Doubled</th><th>Harness accuracy % (4 answers per question)</th><th>If doubled counted % (estimate)</th><th>Raw-text check % (1 answer per question)</th></tr></thead>
    <tbody>
      <tr><td><code>sweep-c0.4-s2</code> (cricket, fixed 0.4)</td><td>@@rp_s2_n@@</td><td>@@rp_s2_wrong@@</td><td>@@rp_s2_dbl@@</td><td>@@rp_s2_acc@@</td><td>@@rp_s2_adj@@</td><td>@@raw_s2@@ of @@raw_s2_n@@</td></tr>
      <tr><td><code>gated-c0.4-s3</code> (cricket, gated 0.4)</td><td>@@rp_g3_n@@</td><td>@@rp_g3_wrong@@</td><td>@@rp_g3_dbl@@</td><td>@@rp_g3_acc@@</td><td>@@rp_g3_adj@@</td><td>not run</td></tr>
      <tr><td><code>gsm8k-c0.1-s3</code> (GSM8K, fixed 0.1)</td><td>@@rp_q01_n@@</td><td>@@rp_q01_wrong@@</td><td>@@rp_q01_dbl@@</td><td>@@rp_q01_acc@@</td><td>@@rp_q01_adj@@</td><td>not run</td></tr>
      <tr><td><code>gsm8k-c0.4-s3</code> (GSM8K, fixed 0.4)</td><td>@@rp_q04_n@@</td><td>@@rp_q04_wrong@@</td><td>@@rp_q04_dbl@@</td><td>@@rp_q04_acc@@</td><td>@@rp_q04_adj@@</td><td>@@raw_q04@@ of @@raw_q04_n@@</td></tr>
    </tbody></table></div>
  <p class="note">The harness accuracy is the measured score and stays the primary number in this report. "If doubled counted" = (answers &minus; wrong + doubled) / answers; it is an estimate, not a measurement.
  The raw-text check scores the model's text without the server's reasoning parser, with one answer per question (diagnostic jobs 179185 and 179186), so it is not directly comparable with the four-sample harness score.
  In the raw text of <code>gsm8k-c0.4-s3</code>, @@raw_multi@@ of @@raw_multi_of@@ answers contain "Final answer" more than once.</p>
  <h3>What it means</h3>
  <ul>
    <li><strong>A reward that checks only the final number lets a format defect through.</strong> During training these answers were scored as correct, so nothing pushed against the repetition, and the length term may even favour ending quickly over ending cleanly. The data do not show the cause.</li>
    <li><strong>A different serving parser turns the defect into wrong answers.</strong> The same adapter is right in training and wrong in evaluation because the two sides parse the output differently.</li>
    <li><strong>A user would still see repeated text</strong>, even where a tolerant parser recovers the number. Counting the doubled answers as correct therefore overstates the quality of these adapters.</li>
    <li><strong>It appeared only with a length term, and not always.</strong> @@n_affected@@ of @@n_adapters@@ evaluated adapters are affected: fixed c = 0.4 (cricket seed 2, GSM8K seed 3), fixed c = 0.1 (GSM8K seed 3) and the gated 0.4 (cricket seed 3).
      Another @@n_clean@@ adapters, including every c = 0 run and every target-length run, and the base model show none; three more (<code>gsm8k-gated-c0.4-s2</code> and the control runs <code>gsm8k-nostd-c0.1-s1</code> and <code>gsm8k-fmtfix-c0.4-s3</code>) have one or two such answers among 5,276, which can happen by chance (for example 11 for 1) and are not counted as affected.</li>
    <li><strong>Both badly affected GSM8K runs are seed 3, but the seed is not the cause.</strong> The seed fixes the adapter initialisation and the order of the training questions. An unchanged rerun of c = 0.4 with seed 3 did not repeat (see the control below).</li>
  </ul>
@@ED_REPLAY@@
  <h3>Possible fixes</h3>
  <ul>
    <li>Reject answers that contain more than one final-answer line or closing marker in the training reward. Tested above (format-aware reward): it does no harm, but the single pair of runs cannot show that it prevents repetition; that needs several runs per arm.</li>
    <li>Stop generation at the first "Final answer" line. Not tested.</li>
    <li>Use the same reasoning parser in training and in evaluation. Not tested.</li>
  </ul>
</section>

<section aria-labelledby="h-find">
  <h2 id="h-find">Findings</h2>
  <ol class="find">
    <li><strong>A plain correct/incorrect reward (c = 0) was enough to raise accuracy and shorten answers.</strong>
      Accuracy rose from about 86% to @@c0_acc@@% (mean of @@c0_n@@ seeds, range @@c0_acc_lo@@&ndash;@@c0_acc_hi@@), and answers were about @@c0_shorter@@% shorter
      (about @@base_tok@@ &rarr; @@c0_tok@@ tokens) with no length reward. Cut-offs at the token limit went from about 10% to about 0 (@@c0_trunc@@%).</li>
    <li><strong>The length term buys tokens, not accuracy.</strong>
      c = 0.1 (@@c01_n@@ seeds): @@c01_acc@@% (@@c01_acc_lo@@&ndash;@@c01_acc_hi@@) at @@c01_tok@@ tokens (@@c01_tok_lo@@&ndash;@@c01_tok_hi@@);
      c = 0.4 (@@c04_n@@ seeds): @@c04_acc@@% (@@c04_acc_lo@@&ndash;@@c04_acc_hi@@) at @@c04_tok@@ tokens (@@c04_tok_lo@@&ndash;@@c04_tok_hi@@);
      c = 1.0 (@@c10_n@@ seeds): @@c10_acc@@% (@@c10_acc_lo@@&ndash;@@c10_acc_hi@@) at @@c10_tok@@ tokens (@@c10_tok_lo@@&ndash;@@c10_tok_hi@@).
      No setting with a length term had a higher mean accuracy than c = 0.</li>
    <li><strong>Seed-to-seed spread is larger with a length term.</strong>
      The min&ndash;max range of accuracy across seeds was @@c0_acc_spread@@ points at c = 0, @@c01_acc_spread@@ at c = 0.1, @@c04_acc_spread@@ at c = 0.4 and @@c10_acc_spread@@ at c = 1.0;
      it grows from 0 to 0.4 and is smaller again at 1.0, though with three to five seeds the last two cannot be ranked.
      One seed at c = 0.4 (<code>sweep-c0.4-s2</code>) fell to @@s2_mile@@% on milestone questions while staying above 99% on the other two types. This was not a per-category loss of ability but answer repetition (see "Answer repetition"): @@rp_s2_dbl@@ of its @@rp_s2_wrong@@ wrong answers are the correct number written two or three times in a row.
      With those counted as correct, the c = 0.4 mean would be @@c04_adj@@% instead of @@c04_acc@@% (an estimate).</li>
    <li><strong>Energy per correct answer falls with answer length.</strong>
      Base model: @@base_mwh@@ mWh per correct answer. Means over seeds: @@c0_mwh@@ mWh at c = 0, @@c01_mwh@@ at c = 0.1, @@c04_mwh@@ at c = 0.4, @@c10_mwh@@ at c = 1.0.</li>
    <li><strong>Training gets faster as answers shorten.</strong>
      Step time drops during every run as answers shorten, and drops sooner and further with a larger coefficient (see the step-time curves and the figures under them).</li>
    <li><strong>Late in training, fixed costs dominate the step.</strong>
      Generation falls from @@gen_early_lo@@&ndash;@@gen_early_hi@@ s per step (steps 2&ndash;10) to @@ph_c10_late_gen@@ s at c = 1.0 (steps 51&ndash;60), while the refit of the vLLM engines stays at
      @@refit_lo@@&ndash;@@refit_hi@@ s and becomes the largest phase (@@ph_c10_late_refitp@@% of the step). In the same steps the engines are busy only @@eng_c10_late_busy@@% of the generation phase.
      Training energy per run falls from @@g_c0_kwh@@ kWh (c = 0) to @@g_c10_kwh@@ kWh (c = 1.0), because the run is shorter, not because the GPUs draw less power.</li>
    <li><strong>The same recipe worked on three architectures.</strong>
      Same harness: Nemotron (hybrid Mamba-Transformer, mixture of experts) @@b1_acc@@% &rarr; @@o1_acc@@%, @@b1_tok@@ &rarr; @@o1_tok@@ tokens;
      Qwen3.8-27B (hybrid attention, dense feed-forward) @@q38_acc0@@% &rarr; @@q38_acc1@@%, @@q38_tok0@@ &rarr; @@q38_tok1@@ tokens;
      Qwen3.6-35B-A3B (mixture of experts) @@q36_acc0@@% &rarr; @@q36_acc1@@%, @@q36_tok0@@ &rarr; @@q36_tok1@@ tokens,
      with its milestone accuracy going down from @@q36_mile0@@% to @@q36_mile1@@%.</li>
  </ol>
  <h3>Second task (GSM8K, three seeds per setting)</h3>
  <ol class="find" start="8">
    <li><strong>The recipe carries over, with a smaller gain.</strong> From a base of @@gs_base_acc@@%, the three c = 0 seeds reach @@gs_c0_accs@@% (mean @@gs_c0_acc@@%, @@gs_c0_gain@@ points).
      The @@gs_n_lenclean@@ runs with a length term that do not repeat their answer reach @@gs_len_clean_lo@@&ndash;@@gs_len_clean_hi@@%.</li>
    <li><strong>c = 0 again shortens answers without a length term, by very different amounts.</strong> The three seeds end at @@gs_c0_toks@@ tokens (base: @@gs_base_tok@@).</li>
    <li><strong>With a length term, the harness means are pulled down by answer repetition in the two seed-3 runs.</strong>
      c = 0.1: @@gs_c01_accs@@% (harness mean @@gs_c01_acc@@%; @@gs_c01_adj@@% if doubled answers are counted as correct) at @@gs_c01_tok@@ tokens, @@gs_c01_ratio@@&times; fewer than the base model.
      c = 0.4: @@gs_c04_accs@@% (harness mean @@gs_c04_acc@@%; @@gs_c04_adj@@% with the same estimate) at @@gs_c04_tok@@ tokens, @@gs_c04_ratio@@&times; fewer.
      The harness scores are the measurements; the adjusted figures are estimates from answer counts.</li>
    <li><strong>The accuracy differences between coefficients on GSM8K are not established.</strong> Setting the repetition aside (estimates), the three means lie within @@gs_adj_spread@@ points of each other
      (@@gs_c0_adj@@, @@gs_c01_adj@@ and @@gs_c04_adj@@%). With three seeds per setting no significance is claimed.</li>
    <li><strong>In the runs without repetition, the remaining errors are not explained by cut-offs.</strong> @@gs_err_lo@@&ndash;@@gs_err_hi@@% of their answers are still wrong, while the cut-off rate after training is at most @@gs_trunc_max@@% in any GSM8K run (base: @@gs_base_trunc@@%).</li>
    <li><strong>Energy per correct answer falls with answer length on GSM8K as well.</strong> Base: @@gs_base_mwh@@ mWh; c = 0: @@gs_c0_clean_mwhs@@ mWh; c = 0.1: @@gs_c01_clean_mwhs@@ mWh; c = 0.4: @@gs_c04_clean_mwhs@@ mWh
      (runs without repetition; the two affected runs are higher because fewer of their answers count as correct).</li>
  </ol>
  <h3>Adaptive baselines and answer repetition</h3>
  <ol class="find" start="14">
    <li><strong>The two adaptive baselines land near fixed c = 0.4, and the ranges overlap.</strong> On cricket, three seeds each: accuracy-gated @@bg_acc@@% (@@bg_acc_lo@@&ndash;@@bg_acc_hi@@) at @@bg_tok@@ tokens (@@bg_tok_lo@@&ndash;@@bg_tok_hi@@);
      target-length controller @@bl_acc@@% (@@bl_acc_lo@@&ndash;@@bl_acc_hi@@) at @@bl_tok@@ tokens (@@bl_tok_lo@@&ndash;@@bl_tok_hi@@); fixed c = 0.4, five seeds, @@c04_acc@@% (@@c04_acc_lo@@&ndash;@@c04_acc_hi@@) at @@c04_tok@@ tokens (@@c04_tok_lo@@&ndash;@@c04_tok_hi@@).
      Both baselines are our re-implementations of published ideas with thresholds that were not tuned, so this is not a verdict on the published methods.</li>
    <li><strong>A length term can produce answer repetition, which the training reward did not catch.</strong> @@n_affected@@ of @@n_adapters@@ evaluated adapters repeat the closing reasoning marker and the answer; the evaluation server merges the copies and the exact check fails.
      All four were trained with a length term (fixed 0.1 or 0.4, or the gated 0.4); none of the c = 0 or target-length adapters shows it, and nor does the base model. The largest effect is <code>gsm8k-c0.1-s3</code>: @@rp_q01_acc@@% in the harness, @@rp_q01_adj@@% if doubled answers were counted as correct.</li>
  </ol>
  <h3>Controls (2026-11-30)</h3>
  <ol class="find" start="16">
    <li><strong>On GSM8K the accuracy gain is a token-budget effect; on cricket about 4 points remain.</strong> Given 32,768 output tokens the base model reaches 95.85% on GSM8K, the same as the c = 0 adapters at 4,096 tokens (95.73%), but with 3.4 times the tokens. On cricket it reaches 95.83%, still 4.0 points below the c = 0 adapters (99.85%). A concise prompt alone cuts tokens by about 15%.</li>
    <li><strong>The coefficient depends on the reward normalisation.</strong> The sweep divides each advantage by the reward spread of its question group. Without that division (GSM8K, seed 1), c = 0.4 gives 215 tokens instead of 88 and loses no accuracy against c = 0. One seed per setting.</li>
    <li><strong>The training reward could not see answer repetition.</strong> On identical raw outputs the parser used in training scores the repeating adapters at 92&ndash;95% (GSM8K) and above 99% (cricket), while the evaluation parser gives 2&ndash;99% depending on the checkpoint.</li>
    <li><strong>Repetition does not follow the seed.</strong> An unchanged rerun of GSM8K c = 0.4 seed 3 did not repeat (94.33% against 79.28%). A format-aware reward scored 94.62%: it does no harm, but this pair cannot show that it prevents repetition.</li>
    <li><strong>Energy per answer depends on the serving load.</strong> It falls by a factor of 2 to 3 between 16 and 128 concurrent requests; the order of the settings stays the same.</li>
  </ol>
  <p class="note">Details: <a href="#h-ctrl-base">token budget and concise prompt</a>, <a href="#h-ctrl-norm">reward normalisation</a>, <a href="#h-ctrl-replay">parser replay</a>, <a href="#h-ctrl-rerun">rerun and format-aware reward</a>, <a href="#h-ctrl-energy">energy at other concurrencies</a>, <a href="#h-ctrl-cost">training cost with and without spare jobs</a>.</p>
  <h3>Related negative result</h3>
  <p style="max-width:90ch">Speculative decoding (tried on 2026-11-23 on the RLVR-tuned Qwen3.8-27B) was slower than the target model alone:
  @@sd_alone@@ tokens/s alone versus @@sd_lo@@&ndash;@@sd_hi@@ tokens/s with a draft model (best @@sd_ratio@@&times;).</p>
</section>

<section aria-labelledby="h-notm">
  <h2 id="h-notm">What was not measured</h2>
  <p style="max-width:90ch">No network, CPU, disk or host-memory telemetry was collected for these jobs. The only system data are the <code>nvidia-smi</code> GPU metrics
  (utilisation, memory, power, temperature), the per-phase timings in the training log and the Ray driver's memory lines. This report therefore has no network metrics,
  and it cannot say how much of the refit or of the engines' idle time is network transfer.</p>
</section>

<section aria-labelledby="h-cav">
  <h2 id="h-cav">Caveats</h2>
  <ul>
    <li>Three to five seeds per setting on cricket (three at c = 0 and 1.0, five at c = 0.1 and 0.4, three per baseline) and three on GSM8K. Means and min&ndash;max ranges are shown; no significance test is claimed.</li>
    <li>The accuracy ranges of c = 0.4 (@@c04_acc_lo@@&ndash;@@c04_acc_hi@@%) and c = 1.0 (@@c10_acc_lo@@&ndash;@@c10_acc_hi@@%) overlap, so the order of those two settings is not established. The ranges of both adaptive baselines overlap those of fixed c = 0.4 as well.</li>
    <li>Two tasks, both with a single numeric answer that is checked exactly. GSM8K was not run at c = 1.0.</li>
    <li>Harness accuracy is the primary number throughout. In four runs it is lowered by answer repetition, an output-format defect. The "if doubled counted" figures are estimates from answer counts, not measurements; a raw-text check exists for two of the four runs only, with one answer per question instead of four.</li>
    <li>Both badly affected GSM8K runs are seed 3 (the seed fixes the order of the training questions). Whether the seed is the cause is not verified.</li>
    <li>The adaptive baselines are re-implementations inside our reward environment, not the authors' code, and their thresholds (95% accuracy, 256 tokens, step 0.02) were chosen by us and not tuned. On GSM8K each baseline has only two runs.</li>
    <li>GPU telemetry and per-phase timings cover all @@n_tel@@ runs. @@n_nostep@@ runs include a spare resume job that did no training; its minutes and energy are counted in the run, which lowers that run's mean power and utilisation slightly.</li>
    <li>Energy is one evaluation run per adapter with few power samples (@@ps_lo@@ to @@ps_hi@@ for the tuned sweep runs). Durations include harness start-up.</li>
    <li>Training reward includes the length term, so it is not comparable across coefficients. Use held-out accuracy for comparisons.</li>
    <li>The sweep runs were 60 steps; the earlier 100-step run used a different seed (42) and step count, so it is shown for context, not as a fourth seed of c = 0.4.</li>
    <li>The two Qwen models were trained with a different RL implementation (the project's RLVR script). The training-cost table mixes two scoring scripts and is marked accordingly.</li>
  </ul>
</section>

<section aria-labelledby="h-value">
  <h2 id="h-value">Benefits and value of these experiments</h2>
  <p style="max-width:90ch">What the runs make possible, with the measured numbers behind each point. All figures are from the held-out evaluations in this report.</p>
  <ul>
    <li><strong>Higher accuracy from a small adapter.</strong> A rank-32 LoRA adapter of about 95 MB, trained in @@v_gpuh_lo@@ to @@v_gpuh_hi@@ GPU-hours (means per coefficient), raised cricket accuracy from @@base_acc@@% to between @@v_ck_lo@@% and @@v_ck_hi@@% (means per coefficient), and GSM8K accuracy from @@gs_base_acc1@@% to @@gs_acc_lo@@&ndash;@@gs_acc_hi@@% in the @@gs_n_clean@@ runs without answer repetition. The base model's weights are unchanged.</li>
    <li><strong>No more answers lost to the token limit.</strong> The base model lost about 10% of cricket answers and 6% of GSM8K answers at the 4,096-token limit. After training the cut-off rate was at most @@v_trunc_max@@% in every evaluated run.</li>
    <li><strong>Lower cost per answer at inference.</strong> Energy per correct answer on cricket fell from @@base_mwh@@ mWh to @@c0_mwh@@, @@c01_mwh@@, @@c04_mwh@@ and @@c10_mwh@@ mWh at c = 0, 0.1, 0.4 and 1.0, and answers per second on one GPU rose from @@base_aps@@ to between @@v_aps_lo@@ and @@v_aps_hi@@. On GSM8K energy per correct answer fell from @@gs_base_mwh@@ mWh to @@gs_c0_mwh@@ mWh at c = 0 and, in the runs without answer repetition, to @@gs_c01_clean_mwh@@ and @@gs_c04_clean_mwh@@ mWh at c = 0.1 and 0.4.</li>
    <li><strong>A dial, with its price marked.</strong> The length coefficient lets an operator choose a point on a measured curve: c = 0.1 keeps mean accuracy within @@c01_gap@@ points of the best setting on cricket with @@v_c01_ratio@@ times fewer tokens than c = 0; c = 0.4 and c = 1.0 cut tokens further at a mean cost of @@c04_gap@@ and @@c10_gap@@ points and vary more between seeds.</li>
    <li><strong>A control that separates two effects.</strong> The c = 0 runs show that plain correct/incorrect reward already gives the accuracy gain and removes cut-offs, and shortens answers by about @@c0_shorter@@% on cricket and @@gs_c0_tokred@@% on GSM8K. The length term adds token and energy savings, not accuracy.</li>
    <li><strong>A failure mode found before deployment.</strong> @@n_affected@@ of @@n_adapters@@ adapters, all trained with a length term, repeat their final answer. On cricket this first showed as one seed at @@s2_mile@@% on one question type while staying above 99% on the other two; on GSM8K it gave harness scores of @@rp_q01_acc@@% and @@rp_q04_acc@@%. The arithmetic was right; the output format was not. Per-category evaluation, several seeds and a look at raw outputs are needed before a length-penalised adapter is deployed.</li>
    <li><strong>Published alternatives checked in the same harness.</strong> Two adaptive schemes re-implemented from published ideas gave @@bg_acc@@% at @@bg_tok@@ tokens and @@bl_acc@@% at @@bl_tok@@ tokens on cricket, close to fixed c = 0.4 (@@c04_acc@@% at @@c04_tok@@ tokens) with overlapping ranges, so a fixed coefficient is not shown to be worse or better.</li>
    <li><strong>Cheaper training as a side effect.</strong> Runs with shorter answers finished sooner: about @@c10_gpuh@@ GPU-hours and @@g_c10_kwh@@ kWh per run at c = 1.0 against about @@c0_gpuh@@ GPU-hours and @@g_c0_kwh@@ kWh at c = 0.</li>
    <li><strong>Engineering guidance for the training system.</strong> The per-step timings show the weight push to the generation engines staying at @@refit_lo@@ to @@refit_hi@@ s while generation shrinks, so it becomes the largest fixed cost in late steps; GPU utilisation averaged @@v_util_lo@@&ndash;@@v_util_hi@@% (means per fixed coefficient on cricket). Both point to where the system can be made faster.</li>
    <li><strong>Evidence beyond one model and one task.</strong> The same recipe improved three architectures on cricket (see the models table after the Introduction) and one model on a second, public task, all scored with one harness.</li>
  </ul>
</section>

<section aria-labelledby="h-pos">
  <h2 id="h-pos">What these runs add</h2>
  <p style="max-width:90ch"><strong>The contribution is empirical:</strong></p>
  <ul>
    <li>a measured accuracy&ndash;tokens&ndash;energy curve with seed spread on a hybrid Mamba mixture-of-experts model;</li>
    <li>the c = 0 control, which separates the effect of the correctness reward from the effect of the length term;</li>
    <li>results on three architectures with the same evaluation harness;</li>
    <li>measured GPU power on Vera Rubin;</li>
    <li>a training-cost comparison with LoRA on distilled traces;</li>
    <li>two adaptive length-penalty schemes, re-implemented from published ideas with untuned thresholds, run in the same harness next to fixed coefficients;</li>
    <li>a documented failure mode of length-penalised training, answer repetition, with counts per run and a raw-text check.</li>
  </ul>
</section>

<section aria-labelledby="h-next">
  <h2 id="h-next">Possible next steps</h2>
  <p style="max-width:90ch">All runs submitted for this report have finished and are included above. The rest of this section is suggestions, not results.</p>
  <ul>
    <li><strong>Fix the reward and rerun the affected seeds.</strong> Reject answers with more than one "Final answer" in the reward, then retrain <code>gsm8k-c0.1-s3</code>, <code>gsm8k-c0.4-s3</code>, <code>sweep-c0.4-s2</code> and <code>gated-c0.4-s3</code> to see whether the repetition and the accuracy loss disappear.</li>
    <li><strong>Raw-text re-evaluation with four samples per question.</strong> The raw-text check used one answer per question and covers two runs; repeating it with four samples for all four affected runs would replace the estimates with measurements.</li>
    <li><strong>Tune the baselines' thresholds.</strong> The gate at 95% accuracy and the 256-token target with step 0.02 were chosen once. The controller ended well below its target, so a faster-falling coefficient or a different target is the first thing to try.</li>
    <li><strong>More seeds.</strong> Three to five seeds do not rank c = 0.4, c = 1.0 and the two baselines against each other on cricket, and three seeds do not rank the coefficients on GSM8K.</li>
    <li><strong>Cleaner energy measurements.</strong> Longer evaluation runs, with start-up time excluded and repeated per adapter, would give more power samples and tighter throughput and energy figures.</li>
    <li><strong>Network and CPU telemetry.</strong> None was collected, so the report cannot say what the refit and the engines' idle time consist of.</li>
  </ul>
</section>

<section aria-labelledby="h-concl">
  <h2 id="h-concl">Conclusion</h2>
  <p style="max-width:90ch">Reinforcement learning with a verifiable reward and a small LoRA adapter made Nemotron 3.5 Lightning 30B both more accurate and much cheaper to run on two tasks with exact numeric answers. Most of the accuracy gain came from the correct/incorrect reward itself: with no length term, cricket accuracy rose from @@base_acc@@% to @@c0_acc@@% and GSM8K accuracy from @@gs_base_acc1@@% to @@gs_c0_acc@@%, answers that ran into the token limit almost disappeared, and answers became about half as long (@@c0_shorter@@% and @@gs_c0_tokred@@% shorter).</p>
  <p style="max-width:90ch">Adding a length term to the reward is a trade, not a free gain. On cricket a small coefficient (c = 0.1, five seeds) kept mean accuracy within @@c01_gap@@ points of the best setting while cutting output tokens @@v_c01_base_ratio@@ times and energy per correct answer @@v_c01_efac@@ times against the base model. Larger coefficients cut tokens and energy further at a mean cost of @@c04_gap@@ points (c = 0.4, five seeds) and @@c10_gap@@ points (c = 1.0, three seeds), with more variation between seeds. Two adaptive schemes from the literature, re-implemented with untuned thresholds, ended close to fixed c = 0.4 with overlapping ranges.</p>
  <p style="max-width:90ch">The length term also brought a failure that the training reward did not see. @@n_affected@@ of @@n_adapters@@ adapters, all trained with a length term, repeat their final answer; the evaluation server merges the copies and the answer is scored wrong. On GSM8K this took two of the six length-penalised runs to @@rp_q01_acc@@% and @@rp_q04_acc@@% in the harness, while the other four stayed at @@gs_len_clean_lo@@&ndash;@@gs_len_clean_hi@@% with @@gs_c01_clean_ratio@@ times (c = 0.1) and @@gs_c04_clean_ratio@@ times (c = 0.4) fewer tokens than the base model. If the doubled answers were counted as correct the two runs would be at about @@rp_q01_adj@@% and @@rp_q04_adj@@%, but that is an estimate, and a user would still see repeated text.</p>
  <p style="max-width:90ch">For practical use the results suggest: train with plain correctness reward when accuracy matters most; use a small length coefficient when inference cost matters, make the reward reject repeated answers, and check raw outputs and accuracy per question category across several seeds; and treat the largest coefficients as a choice for cost-critical uses only. These conclusions rest on two tasks, one model for the sweep, three to five seeds per setting and single energy measurements per adapter, so the size of each effect, more than its direction, is still uncertain.</p>
  <h3>Value found in this research</h3>
  <ul>
    <li><strong>The same GPU serves about three times as many answers.</strong> With the c = 0.1 adapters one GPU answered @@c01_aps1@@ cricket questions per second against @@base_aps@@ for the base model (@@v_aps_x@@ times), at higher accuracy (@@c01_acc1@@% against @@base_acc@@%). For a fixed workload that is about @@v_hw_share@@% of the serving hardware. On GSM8K the same setting gave @@gs_c01_aps@@ against @@gs_base_aps@@ answers per second.</li>
    <li><strong>Energy per correct answer falls by a factor of @@v_c01_efac@@ to @@v_c10_efac@@ on cricket.</strong> A million correct cricket answers cost about @@v_kwh_base@@ kWh of GPU energy with the base model, about @@v_kwh_c01@@ kWh with c = 0.1 and about @@v_kwh_c10@@ kWh with c = 1.0. On GSM8K the figures are about @@v_gkwh_base@@, @@v_gkwh_c01@@ and @@v_gkwh_c04@@ kWh (base, c = 0.1, c = 0.4; runs without answer repetition).</li>
    <li><strong>Training pays for itself quickly.</strong> A c = 0.1 training run used about @@v_kwh01@@ kWh of GPU energy (mean of the @@v_kwh01_n@@ runs) and saves about @@v_save@@ mWh per correct cricket answer, so its energy is recovered after roughly @@v_payback@@ answers, about @@v_payback_h@@ hours of serving on a single GPU at the measured rate. This is an estimate from GPU energy only.</li>
    <li><strong>Answers stop being lost.</strong> About one answer in @@v_cut_ck@@ on cricket and one in @@v_cut_gs@@ on GSM8K was cut off by the token limit before training and almost none after. That work was previously paid for and thrown away.</li>
    <li><strong>The cheapest improvement needs no tuning.</strong> Plain correct/incorrect reward gave the largest and most repeatable accuracy gain. Teams that only want accuracy can skip the length term and its risks, including answer repetition, which appeared in none of the c = 0 runs.</li>
    <li><strong>The cost of going further is now known.</strong> The measured curve shows what each step toward shorter answers costs in accuracy and stability, so the coefficient can be chosen for a given budget instead of guessed.</li>
    <li><strong>A cheap asset to deploy.</strong> The result is a 95 MB adapter that loads on top of the unchanged base model in vLLM or PEFT, so one copy of the base model can serve several adapters tuned to different cost targets.</li>
    <li><strong>A reusable way to measure.</strong> One harness now reports accuracy, tokens, cut-offs, throughput and energy for any model and adapter, and the training logs show where the training system loses time. Both carry over to other tasks with checkable answers.</li>
  </ul>
  <p class="note" style="max-width:90ch">The per-million and break-even figures are scaled from single evaluation runs of 2,400 or 5,276 answers on one GPU at 64 concurrent requests; they include idle power and exclude CPU, cooling and other system power.</p>
</section>

<footer>Generated by <code>build_report.py</code> from the files in <code>data/</code>. Run numbers are computed from those files; set-up facts, earlier runs and the list of published work are recorded in the builder.</footer>
</main>
<div id="tip" role="tooltip"></div>

<script id="data" type="application/json">@@DATA@@</script>
<script>
(function(){
"use strict";
var D = JSON.parse(document.getElementById('data').textContent);
var NS = 'http://www.w3.org/2000/svg';
var CK = {'0':'c0','0.1':'c01','0.4':'c04','1.0':'c10'};
var SHAPE = {'0':'circle','0.1':'square','0.4':'triangle','1.0':'diamond','base':'plus','orig':'triangle','gated':'diamond','lagr':'circle','nostd':'square','repfix':'diamond'};
var TYPE_LABEL = {overall:'Overall',run_rate:'Run rate',chase_rate:'Chase rate',milestone:'Milestone'};
/* settings: the fixed coefficients, the two adaptive baselines and the two groups of control runs (GSM8K, 2026-11-30) */
var SETS=['0','0.1','0.4','1.0','gated','lagr','nostd','repfix'];
var SETCLS={'0':'c0','0.1':'c01','0.4':'c04','1.0':'c10','gated':'gated','lagr':'lagr','nostd':'nostd','repfix':'repfix'};
var SETNAME={'0':'c = 0','0.1':'c = 0.1','0.4':'c = 0.4','1.0':'c = 1.0','gated':'accuracy-gated 0.4','lagr':'target-length controller',
  'nostd':'control: no reward normalisation (c = 0, 0.1, 0.4)','repfix':'control: rerun and format-aware reward (c = 0.4)'};
var SETSHORT={'0':'c = 0','0.1':'c = 0.1','0.4':'c = 0.4','1.0':'c = 1.0','gated':'gated','lagr':'target','nostd':'no norm.','repfix':'rerun / format'};
var SETLETTER={'gated':'G','lagr':'T','nostd':'N','repfix':'R'};
/* the per-step and per-minute data is embedded once, keyed by run name */
[D.sweep,D.ck,D.bl.gated,D.bl.lagr,D.G.runs,D.G.ev,D.G.bl,D.G.ctl].forEach(function(L){ L.forEach(function(r){ var t=D.tel[r.run]; if(t){ r.st=t.st; r.gpu=t.gpu; r.gs=t.gs; } }); });
var CKALL=D.ck.concat(D.bl.gated,D.bl.lagr), GSALL=D.G.ev.concat(D.G.bl,D.G.ctl);
function taskName(r){ return r.task==='gsm8k'?'GSM8K':'Cricket'; }
function runOptions(sel,runs){
  [['cricket','fixed','Cricket, fixed coefficient'],['cricket','gated','Cricket, accuracy-gated 0.4'],['cricket','lagr','Cricket, target-length controller'],
   ['gsm8k','fixed','GSM8K, fixed coefficient'],['gsm8k','gated','GSM8K, accuracy-gated 0.4'],['gsm8k','lagr','GSM8K, target-length controller'],
   ['gsm8k','nostd','GSM8K, control: no reward normalisation'],['gsm8k','repfix','GSM8K, control: rerun and format-aware reward']].forEach(function(g){
    var og=null;
    runs.forEach(function(r,i){ if(r.task!==g[0]||r.kind!==g[1]) return; if(!og){ og=document.createElement('optgroup'); og.label=g[2]; sel.appendChild(og); }
      el('option',{value:i},og,r.run+(r.kind==='fixed'||r.kind==='nostd'?' (c = '+r.c+', seed '+r.seed+')':r.kind==='repfix'?' ('+r.variant+', seed '+r.seed+')':' (seed '+r.seed+')')); });
  });
}

/* Round like the builder (Python): exact ties such as 95.125 go to the even digit, so that a number in a
   chart, table or tooltip always matches the same number in the text. */
function pyRound(x,d){
  var a=Math.abs(x), s=a.toFixed(20), i=s.indexOf('.'), v=+a.toFixed(d);
  if(/^50*$/.test(s.slice(i+1+d))){
    var cut=d?s.slice(0,i+1+d):s.slice(0,i), last=+cut.charAt(cut.length-1);
    v=+cut+(last%2?Math.pow(10,-d):0); v=+v.toFixed(d);
  }
  return x<0?-v:v;
}
function fmt(x,d){ d=d||0; return (x==null||!isFinite(x)) ? 'n/a' : pyRound(x,d).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}); }
function el(tag,attrs,parent,text){
  var e=document.createElement(tag); if(attrs) for(var k in attrs) e.setAttribute(k,attrs[k]);
  if(text!=null) e.textContent=text; if(parent) parent.appendChild(e); return e;
}
function S(tag,attrs,parent,text){
  var e=document.createElementNS(NS,tag); if(attrs) for(var k in attrs) e.setAttribute(k,attrs[k]);
  if(text!=null) e.textContent=text; if(parent) parent.appendChild(e); return e;
}
function lin(d0,d1,r0,r1){ var f=function(v){return r0+(v-d0)/(d1-d0)*(r1-r0);}; f.inv=function(p){return d0+(p-r0)/(r1-r0)*(d1-d0);}; return f; }
function logs(d0,d1,r0,r1){ var a=Math.log(d0),b=Math.log(d1); return function(v){return r0+(Math.log(v)-a)/(b-a)*(r1-r0);}; }
function niceMax(v){ var p=Math.pow(10,Math.floor(Math.log10(v))); var m=v/p; var s=[1,1.2,1.5,2,2.5,3,4,5,6,8,10]; for(var i=0;i<s.length;i++) if(m<=s[i]) return s[i]*p; return 10*p; }
function ticks(max,nn){ var step=max/nn, out=[]; for(var i=0;i<=nn;i++) out.push(+(i*step).toPrecision(6)); return out; }
function shapePath(shape,x,y,r){
  if(shape==='circle') return 'M'+(x-r)+','+y+'a'+r+','+r+' 0 1,0 '+(2*r)+',0a'+r+','+r+' 0 1,0 '+(-2*r)+',0z';
  if(shape==='square'){ var s=r*0.9; return 'M'+(x-s)+','+(y-s)+'h'+(2*s)+'v'+(2*s)+'h'+(-2*s)+'z'; }
  if(shape==='triangle'){ var t=r*1.15; return 'M'+x+','+(y-t)+'L'+(x+t)+','+(y+t*0.8)+'L'+(x-t)+','+(y+t*0.8)+'z'; }
  if(shape==='diamond'){ var q=r*1.25; return 'M'+x+','+(y-q)+'L'+(x+q)+','+y+'L'+x+','+(y+q)+'L'+(x-q)+','+y+'z'; }
  var a=r*1.15,b=r*0.42; /* plus */
  return 'M'+(x-b)+','+(y-a)+'h'+(2*b)+'v'+(a-b)+'h'+(a-b)+'v'+(2*b)+'h'+(-(a-b))+'v'+(a-b)+'h'+(-2*b)+'v'+(-(a-b))+'h'+(-(a-b))+'v'+(-2*b)+'h'+(a-b)+'z';
}
function swatch(key,hollow){
  var s=S('svg',{viewBox:'0 0 16 16','class':'sw cv-'+(CK[key]||key),'aria-hidden':'true'});
  var p=S('path',{d:shapePath(SHAPE[key],8,8,5.5)},s);
  if(hollow){ p.setAttribute('fill','none'); p.setAttribute('class','strokec'); p.setAttribute('stroke-width','2'); }
  else p.setAttribute('class','fillc');
  return s;
}

/* ---------- tooltip ---------- */
var tip=document.getElementById('tip');
function tipRows(title,rows){
  var h='<b>'+title+'</b>';
  rows.forEach(function(r){ h+='<div class="tr"><span>'+r[0]+'</span><span>'+r[1]+'</span></div>'; });
  return h;
}
function showTip(html,x,y){
  tip.innerHTML=html; tip.style.display='block';
  var w=tip.offsetWidth,h=tip.offsetHeight,vw=document.documentElement.clientWidth,vh=window.innerHeight;
  var left=x+14; if(left+w>vw-6) left=x-w-14; if(left<6) left=6;
  var top=y+14; if(top+h>vh-6) top=y-h-14; if(top<6) top=6;
  tip.style.left=left+'px'; tip.style.top=top+'px';
}
function hideTip(){ tip.style.display='none'; }
function bindTip(node,htmlFn){
  node.addEventListener('pointerenter',function(e){ showTip(htmlFn(),e.clientX,e.clientY); });
  node.addEventListener('pointermove',function(e){ showTip(htmlFn(),e.clientX,e.clientY); });
  node.addEventListener('pointerleave',hideTip);
  node.addEventListener('focus',function(){ var r=node.getBoundingClientRect(); showTip(htmlFn(),r.left+r.width/2,r.top+r.height/2); });
  node.addEventListener('blur',hideTip);
}
window.addEventListener('scroll',hideTip,{passive:true});

/* ---------- chart frame ---------- */
function frame(host,label,hRatio,hMin,hMax){
  host.textContent='';
  var w=Math.max(280,Math.round(host.clientWidth||700));
  var h=Math.round(Math.max(hMin||280,Math.min(hMax||430,w*(hRatio||0.55))));
  var svg=S('svg',{viewBox:'0 0 '+w+' '+h,role:'img','aria-label':label,preserveAspectRatio:'xMidYMid meet'},host);
  return {svg:svg,w:w,h:h,narrow:w<520};
}
function yAxis(f,m,sc,tk,fm,label){
  tk.forEach(function(t){
    var y=sc(t);
    S('line',{x1:m.l,x2:f.w-m.r,y1:y,y2:y,'class':'grid'},f.svg);
    S('text',{x:m.l-8,y:y+4,'text-anchor':'end'},f.svg,fm(t));
  });
  S('text',{x:14,y:(m.t+f.h-m.b)/2,'text-anchor':'middle',transform:'rotate(-90 14 '+((m.t+f.h-m.b)/2)+')','class':'axl'},f.svg,label);
}
function xAxis(f,m,sc,tk,fm,label){
  S('line',{x1:m.l,x2:f.w-m.r,y1:f.h-m.b,y2:f.h-m.b,'class':'axis'},f.svg);
  tk.forEach(function(t){
    var x=sc(t);
    S('line',{x1:x,x2:x,y1:f.h-m.b,y2:f.h-m.b+5,'class':'axis'},f.svg);
    S('text',{x:x,y:f.h-m.b+19,'text-anchor':'middle'},f.svg,fm(t));
  });
  S('text',{x:(m.l+f.w-m.r)/2,y:f.h-6,'text-anchor':'middle','class':'axl'},f.svg,label);
}
function evalRows(s,en){
  var o=s.overall, r=[['Accuracy',fmt(o.acc,2)+'%'],['Mean output tokens',fmt(o.tok,0)],['Cut off at limit',fmt(o.trunc,2)+'%'],
    ['Run rate / chase / milestone',fmt(s.run_rate.acc,1)+' / '+fmt(s.chase_rate.acc,1)+' / '+fmt(s.milestone.acc,1)+'%']];
  if(en){ r.push(['Answers per second',fmt(en.aps,1)]); r.push(['Energy per correct',fmt(en.mwh,1)+' mWh']); }
  return r;
}

/* ---------- answer repetition helpers ---------- */
function repRows(r){
  if(!r.doubled) return [['Doubled answers','0 of '+fmt(r.wrong,0)+' wrong']];
  return [['Doubled answers',fmt(r.doubled,0)+' of '+fmt(r.wrong,0)+' wrong'],['If doubled counted (estimate)',fmt(r.adj,2)+'%']];
}
/* hollow marker at the estimate, joined to the harness score by a dashed line */
function adjMark(svg,x,y0,y1,shape,cls,rad,r,dim){
  var g=S('g',{'class':'cv-'+cls},svg);
  if(dim) g.setAttribute('opacity','0.45');
  S('line',{x1:x,x2:x,y1:y0,y2:y1,'class':'adjl'},g);
  var p=S('path',{d:shapePath(shape,x,y1,rad),'class':'adjm pt',tabindex:'0','aria-label':r.run+': '+fmt(r.adj,2)+'% if doubled answers were counted as correct (estimate)'},g);
  bindTip(p,function(){ return tipRows(r.run+' (estimate)',[['If doubled counted as correct',fmt(r.adj,2)+'%'],['Harness accuracy',fmt(r.sum.overall.acc,2)+'%'],
    ['Doubled answers',fmt(r.doubled,0)+' of '+fmt(r.wrong,0)+' wrong'],['Note','computed from counts, not measured']]); });
}

/* ---------- 2. scatter ---------- */
var scHidden={}, scMeans=false;
var SC_KEYS=[['base','Base model (2 evaluations)'],['0','c = 0'],['0.1','c = 0.1'],['0.4','c = 0.4'],['1.0','c = 1.0'],['orig','100-step run, c = 0.4 (2 evaluations)']];
(function(){
  var lg=document.getElementById('sc-legend');
  SC_KEYS.forEach(function(k){
    var b=el('button',{type:'button','aria-pressed':'true'},lg);
    b.appendChild(swatch(k[0],k[0]==='orig')); b.appendChild(document.createTextNode(k[1]));
    b.addEventListener('click',function(){
      scHidden[k[0]]=!scHidden[k[0]]; b.setAttribute('aria-pressed',scHidden[k[0]]?'false':'true'); drawScatter();
    });
  });
  document.getElementById('sc-means').addEventListener('change',function(e){ scMeans=e.target.checked; drawScatter(); });
})();
function drawScatter(){
  var f=frame(document.getElementById('ch-scatter'),'Scatter plot of held-out accuracy against mean output tokens for each run',0.56,300,460);
  var m={l:58,r:18,t:14,b:46};
  var x=logs(50,2600,m.l,f.w-m.r), y=lin(85,100.6,f.h-m.b,m.t);
  yAxis(f,m,y,[86,88,90,92,94,96,98,100],function(t){return t+'%';},'Held-out accuracy (%)');
  xAxis(f,m,x,f.narrow?[50,100,200,500,1000,2000]:[50,70,100,200,300,500,700,1000,2000],function(t){return fmt(t,0);},'Mean output tokens per answer (log scale)');
  var r=f.narrow?5:6;
  function point(key,cls,s,en,title,extra,hollow,dim){
    var o=s.overall;
    var p=S('path',{d:shapePath(SHAPE[key],x(o.tok),y(o.acc),r),'class':'pt ring cv-'+cls+(hollow?'':' fillc'),tabindex:'0',
      'aria-label':title+': '+fmt(o.acc,2)+'% accuracy, '+fmt(o.tok,0)+' tokens'},f.svg);
    if(hollow){ p.setAttribute('fill','var(--surface)'); p.setAttribute('class','pt strokec cv-'+cls); p.setAttribute('stroke-width','2.2'); }
    if(dim) p.setAttribute('opacity','0.45');
    bindTip(p,function(){ return tipRows(title,(extra||[]).concat(evalRows(s,en))); });
  }
  if(!scHidden.base){
    D.baseEvals.forEach(function(b){ point('base','base',b.sum,b.en,b.label,[]); });
    S('text',{x:x(D.base.tok),y:y(D.base.acc)+22,'text-anchor':'middle','class':'dl'},f.svg,'base model');
  }
  if(!scHidden.orig){
    D.origEvals.forEach(function(b){ point('orig','orig',b.sum,b.en,b.label,[['Training steps','100']],true); });
  }
  D.coefs.forEach(function(c){
    if(scHidden[c]) return;
    D.ck.filter(function(q){return q.c===c;}).forEach(function(q){
      if(q.doubled) adjMark(f.svg,x(q.sum.overall.tok),y(q.sum.overall.acc),y(q.adj),SHAPE[c],CK[c],r,q,scMeans);
      point(c,CK[c],q.sum,q.en,q.run,[['Coefficient / seed','c = '+c+' / '+q.seed]].concat(repRows(q)),false,scMeans);
    });
  });
  if(scMeans) D.coefs.forEach(function(c){
    if(scHidden[c]) return;
    var s=D.coef[c], cx=x(s.tok.mean), cy=y(s.acc.mean), g=S('g',{'class':'cv-'+CK[c]},f.svg), cap=4;
    S('path',{'class':'whisk strokec',d:'M'+x(s.tok.min)+','+cy+'H'+x(s.tok.max)+'M'+x(s.tok.min)+','+(cy-cap)+'v'+(2*cap)+'M'+x(s.tok.max)+','+(cy-cap)+'v'+(2*cap)+
      'M'+cx+','+y(s.acc.min)+'V'+y(s.acc.max)+'M'+(cx-cap)+','+y(s.acc.min)+'h'+(2*cap)+'M'+(cx-cap)+','+y(s.acc.max)+'h'+(2*cap)},g);
    var p=S('path',{d:shapePath(SHAPE[c],cx,cy,r+3),'class':'pt ring fillc',tabindex:'0','aria-label':'Mean of '+s.n+' seeds, c = '+c+': '+fmt(s.acc.mean,2)+'% accuracy, '+fmt(s.tok.mean,0)+' tokens'},g);
    bindTip(p,function(){ return tipRows('c = '+c+', mean of '+s.n+' seeds',[['Accuracy',fmt(s.acc.mean,2)+'%'],['Accuracy min–max',fmt(s.acc.min,2)+'–'+fmt(s.acc.max,2)+'%'],
      ['Mean output tokens',fmt(s.tok.mean,0)],['Tokens min–max',fmt(s.tok.min,0)+'–'+fmt(s.tok.max,0)],['Energy per correct',fmt(s.mwh.mean,1)+' mWh']]); });
    S('text',{x:cx,y:y(s.acc.min)+17,'text-anchor':'middle','class':'dl'},f.svg,'c = '+c);
  });
}

/* ---------- 3. per type dot plot ---------- */
var tySel=document.getElementById('ty-sel');
tySel.addEventListener('change',drawType);
function drawType(){
  var t=tySel.value;
  var f=frame(document.getElementById('ch-type'),'Dot plot of held-out accuracy per run by length coefficient, question type '+TYPE_LABEL[t],0.5,280,400);
  var m={l:58,r:18,t:14,b:46};
  var y=lin(85,100.6,f.h-m.b,m.t), bw=(f.w-m.l-m.r)/4;
  yAxis(f,m,y,[86,88,90,92,94,96,98,100],function(v){return v+'%';},'Held-out accuracy (%)');
  S('line',{x1:m.l,x2:f.w-m.r,y1:f.h-m.b,y2:f.h-m.b,'class':'axis'},f.svg);
  S('text',{x:(m.l+f.w-m.r)/2,y:f.h-6,'text-anchor':'middle','class':'axl'},f.svg,'Length coefficient c (dimensionless)');
  var by=y(D.base.types[t]);
  S('line',{x1:m.l,x2:f.w-m.r,y1:by,y2:by,'class':'ref'},f.svg);
  S('text',{x:f.w-m.r-4,y:by+(D.base.types[t]>97?16:-6),'text-anchor':'end','class':'dl'},f.svg,'base model '+fmt(D.base.types[t],2)+'%');
  var off=Math.min(26,bw/5), r=f.narrow?5:6;
  D.coefs.forEach(function(c,i){
    var cx=m.l+bw*(i+0.5), runs=D.ck.filter(function(r){return r.c===c;}), off2=Math.min(off,bw*0.72/runs.length);
    var vals=runs.map(function(r){return r.sum[t].acc;}), mean=vals.reduce(function(a,b){return a+b;},0)/vals.length;
    S('text',{x:cx,y:f.h-m.b+19,'text-anchor':'middle'},f.svg,'c = '+c);
    var g=S('g',{'class':'cv-'+CK[c]},f.svg);
    S('line',{x1:cx-off*1.7,x2:cx+off*1.7,y1:y(mean),y2:y(mean),'class':'strokec','stroke-width':3,'stroke-linecap':'round',opacity:0.55},g);
    runs.forEach(function(run,j){
      var p=S('path',{d:shapePath(SHAPE[c],cx+(j-(runs.length-1)/2)*off2,y(run.sum[t].acc),r),'class':'pt ring fillc',tabindex:'0',
        'aria-label':run.run+', '+TYPE_LABEL[t]+': '+fmt(run.sum[t].acc,2)+'%'},g);
      bindTip(p,function(){ var o=run.sum[t]; return tipRows(run.run,[['Question type',TYPE_LABEL[t]],['Accuracy',fmt(o.acc,2)+'%'],
        ['Seed',run.seed],['Mean output tokens',fmt(o.tok,0)],['Cut off at limit',fmt(o.trunc,2)+'%'],['Mean of '+runs.length+' seeds',fmt(mean,2)+'%']]); });
    });
    S('text',{x:cx,y:Math.min(y(Math.min.apply(null,vals))+20,f.h-m.b-4),'text-anchor':'middle','class':'dl'},f.svg,fmt(mean,2)+'%');
  });
}

/* ---------- shared: line-chart panel (metric select + coefficient checkboxes) ---------- */
var redraws=[];
var ALLR=CKALL.concat(GSALL);
var RM=!!(window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches);
var IX={}; D.ST.forEach(function(k,i){ IX[k]=i; });
function $(id){ return document.getElementById(id); }
function symlog(v){ return (v<0?-1:1)*Math.log10(1+Math.abs(v)/0.01); }
function segGroup(id,cb){
  var g=$(id);
  g.addEventListener('click',function(e){
    var b=e.target.closest('button'); if(!b) return;
    g.querySelectorAll('button').forEach(function(x){ x.setAttribute('aria-pressed',x===b?'true':'false'); });
    cb(b.getAttribute('data-r'));
  });
}
function curvePanel(P){
  var sel=$(P.id+'-sel'), host=$(P.id+'-checks'), show={};
  var tsel=P.tasks?$(P.id+'-task'):null;
  if(tsel) tsel.addEventListener('change',function(){ draw(); });
  (P.groups||D.coefs).forEach(function(c){
    show[c]=true;
    var l=el('label',null,host), cb=el('input',{type:'checkbox'},l); cb.checked=true;
    l.appendChild(swatch(c)); l.appendChild(document.createTextNode(SETSHORT[c]));
    cb.addEventListener('change',function(){ show[c]=cb.checked; draw(); });
  });
  function draw(){
    var M=P.metrics[sel.value];
    $(P.id+'-note').textContent=M.note;
    var f=frame($('ch-'+P.id),'Line chart of '+M.name+' against training step, one line per run',0.52,300,440);
    var m={l:66,r:18,t:14,b:46};
    var all=(tsel?P.tasks[tsel.value]:(P.runs||D.sweep)).map(function(r){ return {r:r,pts:M.get(r)}; });
    var runs=all.filter(function(q){ return show[q.r.set]; });
    var x=lin(1,60,m.l,f.w-m.r), y, tk, fm;
    if(M.scale==='log'){ y=logs(M.dom[0],M.dom[1],f.h-m.b,m.t); tk=M.ticks; fm=function(v){return fmt(v,0);}; }
    else if(M.scale==='sym'){ var l0=lin(symlog(M.dom[0]),symlog(M.dom[1]),f.h-m.b,m.t); y=function(v){return l0(symlog(v));}; tk=M.ticks; fm=function(v){return String(v);}; }
    else { var mx=M.dom?M.dom[1]:0;
      if(!M.dom){ all.forEach(function(q){ q.pts.forEach(function(p){ if(p[1]>mx) mx=p[1]; }); }); mx=niceMax(mx); }
      y=lin(0,mx,f.h-m.b,m.t); tk=ticks(mx,5); fm=function(v){return fmt(v,M.td||0);}; }
    yAxis(f,m,y,tk,fm,M.label);
    xAxis(f,m,x,[1,10,20,30,40,50,60],function(v){return v;},'Training step');
    var paths=[];
    runs.forEach(function(q){
      var d=''; q.pts.forEach(function(p,i){ d+=(i?'L':'M')+x(p[0]).toFixed(1)+','+y(p[1]).toFixed(1); });
      paths.push(S('path',{d:d,'class':'line strokec cv-'+SETCLS[q.r.set]},f.svg));
    });
    if(!runs.length){ S('text',{x:f.w/2,y:f.h/2,'text-anchor':'middle'},f.svg,'No setting selected, or none of the selected settings was run on this task'); return; }
    var cross=S('line',{y1:m.t,y2:f.h-m.b,'class':'axis',visibility:'hidden'},f.svg);
    var dot=S('circle',{r:5,'class':'ring',visibility:'hidden'},f.svg);
    var hit=S('rect',{x:m.l,y:m.t,width:f.w-m.l-m.r,height:f.h-m.t-m.b,fill:'transparent'},f.svg);
    function move(e){
      var bb=f.svg.getBoundingClientRect(), sx=f.w/bb.width, px=(e.clientX-bb.left)*sx, py=(e.clientY-bb.top)*sx;
      var step=Math.max(1,Math.min(60,Math.round(x.inv(px)))), best=-1, bd=1e9;
      runs.forEach(function(q,i){ var p=q.pts[step-1]; if(!p) return; var dd=Math.abs(y(p[1])-py); if(dd<bd){bd=dd;best=i;} });
      if(best<0) return;
      var q=runs[best], p=q.pts[step-1];
      paths.forEach(function(pa,i){ pa.setAttribute('opacity',i===best?1:0.25); pa.setAttribute('stroke-width',i===best?3:2); });
      cross.setAttribute('x1',x(step)); cross.setAttribute('x2',x(step)); cross.setAttribute('visibility','visible');
      dot.setAttribute('cx',x(step)); dot.setAttribute('cy',y(p[1])); dot.setAttribute('class','ring fillc cv-'+SETCLS[q.r.set]); dot.setAttribute('visibility','visible');
      var rows=[['Setting / seed',SETNAME[q.r.set]+' / '+q.r.seed],['Step',step],[M.name,fmt(p[1],M.d)+M.unit]];
      if(q.r.st&&q.r.st[step-1][IX.warm]) rows.push(['Note',step===1?'first step (warm-up)':'first step after resume']);
      showTip(tipRows(q.r.run,rows),e.clientX,e.clientY);
    }
    function leave(){ paths.forEach(function(pa){ pa.removeAttribute('opacity'); pa.setAttribute('stroke-width',2); });
      cross.setAttribute('visibility','hidden'); dot.setAttribute('visibility','hidden'); hideTip(); }
    hit.addEventListener('pointermove',move); hit.addEventListener('pointerdown',move); hit.addEventListener('pointerleave',leave);
  }
  sel.addEventListener('change',draw); redraws.push(draw);
}
function trainCol(k){ return function(r){ return r.train.map(function(p){ return [p[0],p[k]]; }); }; }
function stCol(k){ return function(r){ return r.st.map(function(p){ return [p[0],p[IX[k]]]; }); }; }

/* ---------- 4. training curves ---------- */
curvePanel({id:'train',runs:CKALL,groups:SETS,metrics:{
  '1':{label:'Average reward per step (0–1)',name:'Average reward',d:3,unit:'',dom:[0,1],td:1,get:trainCol(1),
       note:'Reward is not comparable across coefficients: it includes the length term, so the same answers score lower at a larger c. Compare coefficients on held-out accuracy instead.'},
  '2':{label:'Mean answer length (output tokens, log scale)',name:'Mean answer tokens',d:0,unit:' tokens',scale:'log',dom:[40,3000],ticks:[50,100,200,500,1000,2000],get:trainCol(2),
       note:'Mean output tokens of the 512 answers sampled in each training step (64 questions × 8 answers).'},
  '3':{label:'Step time (seconds)',name:'Step time',d:0,unit:' s',get:trainCol(3),
       note:'Wall-clock seconds per training step on 16 GPUs. The first step of a job, and the first step after a resume, is slower because of warm-up.'}
}});

/* ---------- C. vLLM engines ---------- */
curvePanel({id:'eng',tasks:{c:CKALL,g:GSALL},groups:SETS,metrics:{
  busy:{label:'Busy share of the generation phase (%)',name:'Busy share',d:0,unit:'%',dom:[0,100],
        get:function(r){ return r.st.map(function(p){ return [p[0],p[IX.active]/(p[IX.active]+p[IX.idle])*100]; }); },
        note:'Mean active time divided by mean active plus mean idle time of the 16 vLLM engines during the generation phase of the step.'},
  active:{label:'Mean active time per engine (seconds)',name:'Mean active time',d:1,unit:' s',get:stCol('active'),note:'Average time the 16 vLLM engines spent busy during the generation phase of the step.'},
  idle:{label:'Mean idle time per engine (seconds)',name:'Mean idle time',d:1,unit:' s',get:stCol('idle'),note:'Average time the 16 vLLM engines spent idle during the generation phase of the step.'},
  inflight:{label:'Requests in flight on one engine (count)',name:'Largest number in flight',d:0,unit:'',get:stCol('inflight'),note:'Largest number of requests in flight on a single vLLM engine during the step. It varies widely from step to step.'}
}});

/* ---------- D. training health ---------- */
curvePanel({id:'health',tasks:{c:CKALL,g:GSALL},groups:SETS,metrics:{
  kl:{label:'Generation KL error (as logged)',name:'Generation KL error',d:4,unit:'',td:4,get:stCol('kl'),note:'Mismatch between the log-probabilities of the vLLM sampler and of the trainer for the sampled answers. Small and flat means the weight sync is working.'},
  loss:{label:'Loss (symmetric log scale)',name:'Loss',d:4,unit:'',scale:'sym',dom:[-0.1,200],ticks:[-0.1,0,0.1,1,10,100],get:stCol('loss'),
        note:'Loss per step on a symmetric log scale (linear near zero), because it spans from slightly negative values to above 100. Not comparable across coefficients.'}
}});

/* ---------- A. where the time goes ---------- */
var PH=[['gen','Generation'],['refit','Refit (merge LoRA, push weights to vLLM)'],['logp','Log-probabilities'],['train','Policy training'],['misc','Checkpointing and other']];
function phaseOf(x){
  var p={gen:x[IX.gen],refit:x[IX.refit],logp:x[IX.lpprep]+x[IX.logp],train:x[IX.train]+x[IX.tprep],misc:(x[IX.ckpt]||0)+x[IX.other]};
  p.total=p.gen+p.refit+p.logp+p.train+p.misc; return p;
}
(function(){
  var runSel=$('ph-run'), play=$('ph-play'), rng=$('ph-step'), out=$('ph-out'), bar=$('ph-bar'), leg=$('ph-leg'), info=$('ph-info');
  runOptions(runSel,ALLR);
  runSel.value=String(ALLR.findIndex(function(r){ return r.run==='sweep-c1.0-s1'; }));
  var segs=[], vals=[], step=1, timer=null, cur=null, xs=null, mxT=1;
  PH.forEach(function(p){
    segs.push(el('i',{'class':'pv-'+p[0]},bar));
    var li=el('li',null,leg); el('span',{'class':'chip pv-'+p[0]},li); li.appendChild(document.createTextNode(p[1]+': ')); vals.push(el('b',null,li));
  });
  function run(){ return ALLR[+runSel.value]; }
  function setStep(sv){
    step=sv; rng.value=sv;
    var r=run(), x=r.st[sv-1], p=phaseOf(x);
    out.textContent='Step '+sv+' of 60';
    PH.forEach(function(q,i){ segs[i].style.width=(p[q[0]]/mxT*100)+'%'; vals[i].textContent=fmt(p[q[0]],1)+' s ('+fmt(p[q[0]]/p.total*100,0)+'%)'; });
    info.textContent='Step '+sv+': '+fmt(x[IX.total],1)+' s in total; mean answer length '+fmt(r.train[sv-1][2],0)+' tokens'+
      (x[IX.warm]?(sv===1?'. First step of the job: slower because of warm-up.':'. First step after the resume from a checkpoint: slower because of warm-up.'):'.');
    if(cur&&xs){ cur.setAttribute('x1',xs(sv)); cur.setAttribute('x2',xs(sv)); }
  }
  function stop(){ if(timer) clearInterval(timer); timer=null; play.textContent='Play'; play.setAttribute('aria-pressed','false'); }
  function draw(){
    var r=run(), ph=r.st.map(phaseOf);
    mxT=0; ph.forEach(function(p){ if(p.total>mxT) mxT=p.total; });
    var f=frame($('ch-phase'),'Stacked area chart of seconds per phase against training step for '+r.run,0.42,260,360);
    var m={l:58,r:18,t:14,b:46}, top=niceMax(mxT);
    var x=lin(1,60,m.l,f.w-m.r), y=lin(0,top,f.h-m.b,m.t);
    yAxis(f,m,y,ticks(top,5),function(v){return fmt(v,0);},'Seconds per step');
    xAxis(f,m,x,[1,10,20,30,40,50,60],function(v){return v;},'Training step');
    var base=ph.map(function(){return 0;});
    PH.forEach(function(q){
      var up='', dn='';
      ph.forEach(function(p,i){ var t=base[i]+p[q[0]]; up+=(i?'L':'M')+x(i+1).toFixed(1)+','+y(t).toFixed(1); dn='L'+x(i+1).toFixed(1)+','+y(base[i]).toFixed(1)+dn; base[i]=t; });
      S('path',{d:up+dn+'z','class':'fillc pv-'+q[0],stroke:'var(--surface)','stroke-width':1},f.svg);
    });
    cur=S('line',{y1:m.t,y2:f.h-m.b,stroke:'var(--ink)','stroke-width':1.5},f.svg); xs=x;
    var hit=S('rect',{x:m.l,y:m.t,width:f.w-m.l-m.r,height:f.h-m.t-m.b,fill:'transparent',style:'cursor:pointer'},f.svg);
    function at(e){ var bb=f.svg.getBoundingClientRect(); return Math.max(1,Math.min(60,Math.round(x.inv((e.clientX-bb.left)*f.w/bb.width)))); }
    hit.addEventListener('pointermove',function(e){
      var sv=at(e), p=ph[sv-1];
      showTip(tipRows(r.run+', step '+sv,PH.map(function(q){ return [q[1],fmt(p[q[0]],1)+' s']; }).concat([['Step total',fmt(r.st[sv-1][IX.total],1)+' s']])),e.clientX,e.clientY);
    });
    hit.addEventListener('pointerleave',hideTip);
    hit.addEventListener('pointerdown',function(e){ stop(); setStep(at(e)); });
    setStep(step);
  }
  play.addEventListener('click',function(){
    if(timer){ stop(); return; }
    if(step>=60) setStep(1);
    play.textContent='Pause'; play.setAttribute('aria-pressed','true');
    timer=setInterval(function(){ if(step>=60){ stop(); return; } setStep(step+1); },RM?700:230);
  });
  rng.addEventListener('input',function(){ stop(); setStep(+rng.value); });
  runSel.addEventListener('change',function(){ stop(); draw(); });
  redraws.push(draw);

  /* per-coefficient share */
  var host=$('ph-sum'), rows=[], R='all';
  D.tset.forEach(function(q){
    var row=el('div',{'class':'srow'},host); var sl=el('div',{'class':'sl'},row); el('span',{'class':'chip cv-'+SETCLS[q.set]},sl);
    sl.appendChild(document.createTextNode((q.task==='gsm8k'?'GSM8K':'Cricket')+', '+SETSHORT[q.set]+' ('+q.n+' runs)'));
    var st=el('div',{'class':'stack',role:'img'},row), is=PH.map(function(z){ return el('i',{'class':'pv-'+z[0]},st); });
    rows.push({q:q,c:(q.task==='gsm8k'?'GSM8K':'Cricket')+', '+SETSHORT[q.set],is:is,st:st,tx:el('div',{'class':'st2'},row)});
  });
  function upd(){
    rows.forEach(function(w){
      var p=w.q.phase[R], sum=p.gen+p.refit+p.logp+p.train+p.misc;
      function pc(k){ return fmt(p[k]/sum*100,0)+'%'; }
      PH.forEach(function(q,i){ w.is[i].style.width=(p[q[0]]/sum*100)+'%'; w.is[i].title=q[1]+': '+fmt(p[q[0]],1)+' s ('+pc(q[0])+')'; });
      var t=fmt(p.total,1)+' s per step: generation '+pc('gen')+' ('+fmt(p.gen,1)+' s), refit '+pc('refit')+' ('+fmt(p.refit,1)+' s), log-probabilities '+pc('logp')+
        ', policy training '+pc('train')+', checkpointing and other '+pc('misc');
      w.tx.textContent=t; w.st.setAttribute('aria-label',w.c+': '+t);
    });
  }
  segGroup('ph-seg',function(v){ R=v; upd(); });
  upd();
})();

/* ---------- B. GPU telemetry ---------- */
(function(){
  var CAP=D.memMiB/1024;
  var GM={ util:{i:0,label:'GPU utilisation, mean of 16 GPUs (%)',name:'Utilisation',d:1,unit:'%',max:100},
           mem:{i:1,label:'Memory in use per GPU, mean of 16 (GiB)',name:'Memory in use (mean)',d:1,unit:' GiB',max:CAP,k:1/1024,cap:true},
           peak:{i:2,label:'Highest single-GPU memory (GiB)',name:'Highest single GPU',d:1,unit:' GiB',max:CAP,k:1/1024,cap:true},
           power:{i:3,label:'Power per GPU, mean of 16 (W)',name:'Power per GPU',d:0,unit:' W',max:800},
           temp:{i:4,label:'Temperature, mean of 16 GPUs (°C)',name:'Temperature (mean)',d:1,unit:' °C',max:40},
           tmax:{i:5,label:'Temperature of the hottest GPU (°C)',name:'Hottest GPU',d:0,unit:' °C',max:40} };
  function gv(row,k){ var M=GM[k]; return row[M.i]*(M.k||1); }
  var tiles=$('gp-tiles');
  D.tset.forEach(function(q){
    var g=q.g, t=el('div',{'class':'gtile cv-'+SETCLS[q.set]},tiles); el('h3',null,t,(q.task==='gsm8k'?'GSM8K':'Cricket')+', '+SETSHORT[q.set]+' (mean of '+q.n+' runs)');
    var dl=el('dl',null,t);
    [['Mean utilisation',fmt(g.util,1)+'%'],['Utilisation once loaded',fmt(g.util_loaded,1)+'%'],
     ['Peak single-GPU memory',fmt(g.peak/1024,1)+' GiB ('+fmt(g.peak/D.memMiB*100,1)+'%)'],
     ['Mean memory once loaded',fmt(g.mem_loaded/1024,1)+' GiB ('+fmt(g.mem_loaded/D.memMiB*100,1)+'%)'],
     ['Mean power per GPU',fmt(g.power,0)+' W'],['Energy per run',fmt(g.kwh,1)+' kWh'],
     ['Job minutes per run',fmt(g.minutes,0)],['Highest temperature',fmt(g.tmax,0)+' °C']].forEach(function(q){ el('dt',null,dl,q[0]); el('dd',null,dl,q[1]); });
  });
  var runSel=$('gp-run'), metSel=$('gp-met'), play=$('gp-play'), rng=$('gp-min'), out=$('gp-out'), info=$('gp-info'), mh=$('gp-meters');
  runOptions(runSel,ALLR);
  runSel.value='0';
  var MET=[['util','Utilisation'],['mem','Memory in use (mean)'],['peak','Highest single GPU'],['power','Power per GPU'],['step','Step time (estimated step)']];
  var meters=MET.map(function(q,i){
    var br=el('div',{'class':'brow wide '+(i===4?'cv-tuned':'cv-base')},mh); el('span',{'class':'lab'},br,q[1]);
    var trk=el('div',{'class':'trk'},br), b=el('div',{'class':'bar'},trk); b.style.transitionDuration='.25s';
    return {bar:b,val:el('span',{'class':'val'},br)};
  });
  var GAP=8, flat=[], pos=0, timer=null, cur=null, xs=null, maxStep=1;
  function run(){ return ALLR[+runSel.value]; }
  function estStep(sg,mi){
    if(sg.off==null) return null;
    var t=(mi+0.5-sg.off)*60, i; if(t<0) return null;
    for(i=0;i<sg.secs.length;i++){ if(t<sg.secs[i]) return {step:sg.s0+i,secs:sg.secs[i]}; t-=sg.secs[i]; }
    return null;
  }
  function setPos(pv){
    pos=Math.max(0,Math.min(flat.length-1,pv)); rng.value=pos;
    var q=flat[pos], row=q.sg.rows[q.m], es=estStep(q.sg,q.m);
    out.textContent='Minute '+(q.m+1)+' of '+q.sg.rows.length;
    ['util','mem','peak','power'].forEach(function(k,i){
      var v=gv(row,k); meters[i].bar.style.width=Math.min(100,v/GM[k].max*100)+'%';
      meters[i].val.textContent=fmt(v,GM[k].d)+GM[k].unit+(GM[k].cap?' ('+fmt(v/CAP*100,0)+'%)':'');
    });
    meters[4].bar.style.width=(es?Math.min(100,es.secs/maxStep*100):0)+'%';
    meters[4].val.textContent=es?fmt(es.secs,0)+' s (step '+es.step+')':'no step';
    info.textContent='Job '+q.sg.job+', minute '+(q.m+1)+' (job started '+q.sg.t0+' PST). '+
      (es?'Estimated training step '+es.step+', which took '+fmt(es.secs,1)+' s.':(q.sg.off==null?'This job logged no training steps.':'Start-up or shut-down: no training step in progress.'))+
      ' Temperature: mean '+fmt(row[4],1)+' °C, hottest GPU '+fmt(row[5],0)+' °C.';
    if(cur&&xs){ cur.setAttribute('x1',xs(q.x)); cur.setAttribute('x2',xs(q.x)); }
  }
  function stop(){ if(timer) clearInterval(timer); timer=null; play.textContent='Play'; play.setAttribute('aria-pressed','false'); }
  function draw(){
    var r=run(), k=metSel.value, M=GM[k], xo=0;
    flat=[]; maxStep=1;
    r.gpu.forEach(function(sg){ sg.x0=xo; sg.rows.forEach(function(row,mi){ flat.push({sg:sg,m:mi,x:xo+mi}); }); xo+=sg.rows.length+GAP;
      sg.secs.forEach(function(v){ if(v>maxStep) maxStep=v; }); });
    var total=xo-GAP; rng.max=flat.length-1; if(pos>flat.length-1) pos=0;
    var f=frame($('ch-gpu'),'Line chart of '+M.name+' per minute of job time for '+r.run,0.45,280,400);
    var m={l:58,r:18,t:30,b:46};
    var mx=M.cap?280:(k==='util'?100:0);
    if(!mx){ ALLR.forEach(function(rr){ rr.gpu.forEach(function(sg){ sg.rows.forEach(function(row){ var v=gv(row,k); if(v>mx) mx=v; }); }); }); mx=niceMax(mx); }
    var x=lin(0,Math.max(total-1,1),m.l,f.w-m.r), y=lin(0,mx,f.h-m.b,m.t);
    yAxis(f,m,y,ticks(mx,M.cap?7:5),function(v){return fmt(v,0);},M.label);
    S('line',{x1:m.l,x2:f.w-m.r,y1:f.h-m.b,y2:f.h-m.b,'class':'axis'},f.svg);
    S('text',{x:(m.l+f.w-m.r)/2,y:f.h-6,'text-anchor':'middle','class':'axl'},f.svg,'Minutes of job time (each job starts at 0)');
    if(M.cap){ S('line',{x1:m.l,x2:f.w-m.r,y1:y(CAP),y2:y(CAP),'class':'ref'},f.svg);
      S('text',{x:f.w-m.r-4,y:y(CAP)+15,'text-anchor':'end','class':'dl'},f.svg,'GPU capacity '+fmt(CAP,1)+' GiB'); }
    var tstep=f.narrow?30:15;
    r.gpu.forEach(function(sg,si){
      var n=sg.rows.length, d='';
      for(var t=0;t<n;t+=tstep){ if(n-t<tstep*0.4&&t>0) break;
        S('line',{x1:x(sg.x0+t),x2:x(sg.x0+t),y1:f.h-m.b,y2:f.h-m.b+5,'class':'axis'},f.svg);
        S('text',{x:x(sg.x0+t),y:f.h-m.b+19,'text-anchor':'middle'},f.svg,t); }
      sg.rows.forEach(function(row,mi){ d+=(mi?'L':'M')+x(sg.x0+mi).toFixed(1)+','+y(gv(row,k)).toFixed(1); });
      S('path',{d:d,'class':'line strokec cv-'+SETCLS[r.set]},f.svg);
      var short=x(sg.x0+n-1)-x(sg.x0)<150;
      S('text',{x:x(sg.x0),y:m.t-12,'class':'dl'},f.svg,(short?'':'job ')+sg.job+(short?'':(si>0?(sg.off==null?' (no steps logged)':' (resumed)'):(sg.state==='TIMEOUT'?' (hit time limit)':''))));
      if(si>0) S('line',{x1:x(sg.x0-GAP/2),x2:x(sg.x0-GAP/2),y1:m.t-8,y2:f.h-m.b,'class':'grid','stroke-dasharray':'3 3'},f.svg);
    });
    cur=S('line',{y1:m.t,y2:f.h-m.b,stroke:'var(--ink)','stroke-width':1.5},f.svg); xs=x;
    var hit=S('rect',{x:m.l,y:m.t,width:f.w-m.l-m.r,height:f.h-m.t-m.b,fill:'transparent',style:'cursor:pointer'},f.svg);
    function at(e){ var bb=f.svg.getBoundingClientRect(), xv=x.inv((e.clientX-bb.left)*f.w/bb.width), best=0, bd=1e9;
      flat.forEach(function(q,i){ var dd=Math.abs(q.x-xv); if(dd<bd){bd=dd;best=i;} }); return best; }
    hit.addEventListener('pointermove',function(e){
      var i=at(e), q=flat[i], row=q.sg.rows[q.m], es=estStep(q.sg,q.m);
      cur.setAttribute('x1',x(q.x)); cur.setAttribute('x2',x(q.x));
      showTip(tipRows('Job '+q.sg.job+', minute '+(q.m+1),[['Utilisation',fmt(row[0],1)+'%'],['Memory in use (mean)',fmt(row[1]/1024,1)+' GiB'],['Highest single GPU',fmt(row[2]/1024,1)+' GiB'],
        ['Power per GPU',fmt(row[3],0)+' W'],['Power, 16 GPUs',fmt(row[3]*16/1000,2)+' kW'],['Temperature mean / hottest',fmt(row[4],1)+' / '+fmt(row[5],0)+' °C'],
        ['Estimated step',es?es.step+' ('+fmt(es.secs,0)+' s)':'none']]),e.clientX,e.clientY);
    });
    hit.addEventListener('pointerleave',function(){ hideTip(); setPos(pos); });
    hit.addEventListener('pointerdown',function(e){ stop(); setPos(at(e)); });
    setPos(pos);
  }
  play.addEventListener('click',function(){
    if(timer){ stop(); return; }
    if(pos>=flat.length-1) setPos(0);
    play.textContent='Pause'; play.setAttribute('aria-pressed','true');
    timer=setInterval(function(){ if(pos>=flat.length-1){ stop(); return; } setPos(pos+1); },RM?600:170);
  });
  rng.addEventListener('input',function(){ stop(); setPos(+rng.value); });
  runSel.addEventListener('change',function(){ stop(); pos=0; draw(); });
  metSel.addEventListener('change',draw);
  redraws.push(draw);
})();

/* ---------- E. system architecture ---------- */
(function(){
  var svg=$('arch-svg'), desc=$('arch-desc'), playBtn=$('arch-play');
  var INFO={
    slurm:['Slurm job','One training job: 4 nodes with 4 NVIDIA Vera Rubin GPUs each (16 GPUs, 286,524 MiB per GPU, aarch64). A sweep run is one such job, or two when the first hit the time limit and was resumed from a checkpoint.'],
    head:['Node 1: Ray head','Node 1 runs the Ray head, the driver script and the NeMo Gym servers, and its 4 GPUs do the same work as the GPUs of the other nodes.'],
    worker:['Nodes 2–4: Ray workers','Each of nodes 2 to 4 runs a Ray worker that hosts the vLLM engines and policy workers for its 4 GPUs.'],
    gpu:['One GPU: vLLM engine + policy worker','Every one of the 16 GPUs is shared by a vLLM generation engine (samples the answers) and a NeMo Automodel policy worker (computes log-probabilities and the LoRA gradient update). The two take turns within a step.'],
    driver:['Driver script','Runs the GRPO loop: sample 64 questions, collect 8 answers each, compute rewards and advantages, update the rank-32 LoRA on 16 GPUs, then merge and push the new weights into the vLLM engines.'],
    ray:['Ray head','Schedules the generation engines and policy workers on the 16 GPUs and carries the calls between the driver and the workers on nodes 2 to 4.'],
    gym:['NeMo Gym servers','Three servers on the head node: the agent, the resources server and the model proxy. Together they turn a question into a rollout and a reward.'],
    agent:['NeMo Gym agent','Runs each rollout: sends the question to the model through the model proxy and passes the answer to the resources server.'],
    res:['NeMo Gym resources server','Checks the final number of each answer. A finished, exactly correct answer scores 1 − c × output_tokens / 4096; anything else scores 0.'],
    proxy:['NeMo Gym model proxy','Forwards generation requests to the 16 vLLM engines and returns the sampled answers.'],
    wandb:['W&B metrics','Per-step metrics logged by the driver: reward, answer length, loss, generation KL error and the per-phase timings used in this report.'],
    ckpt:['LoRA checkpoints','The adapter (95 MB) is saved every 5 steps. A resumed job restarts from the last checkpoint and repeats the steps after it.'],
    glog:['GPU logs','nvidia-smi sampled every 15 s on each of the 4 nodes: utilisation, memory, power and temperature per GPU. No network, CPU, disk or host-memory telemetry was collected.']
  };
  var selG=null;
  function showInfo(k,g){ desc.textContent=''; el('strong',null,desc,INFO[k][0]+'. '); desc.appendChild(document.createTextNode(INFO[k][1]));
    if(selG) selG.classList.remove('sel'); selG=g; if(g) g.classList.add('sel'); }
  function bind(g,k){
    g.setAttribute('tabindex','0'); g.setAttribute('role','button'); g.setAttribute('aria-label',INFO[k][0]);
    ['pointerenter','focus','click'].forEach(function(ev){ g.addEventListener(ev,function(e){ e.stopPropagation(); showInfo(k,g); }); });
    g.addEventListener('keydown',function(e){ if(e.key==='Enter'||e.key===' '){ e.preventDefault(); showInfo(k,g); } });
  }
  function cont(k,x,y,w,h,label){ var g=S('g',{'class':'node cont'},svg); S('rect',{x:x,y:y,width:w,height:h,rx:8},g);
    var t=S('text',{x:x+10,y:y+17,'class':'cl'},g,label); bind(g,k); return g; }
  function box(k,x,y,w,h,label,sub){ var g=S('g',{'class':'node'},svg); S('rect',{x:x,y:y,width:w,height:h,rx:6},g);
    S('text',{x:x+w/2,y:y+(sub?h/2-3:h/2+4),'text-anchor':'middle','class':'nl'},g,label);
    if(sub) S('text',{x:x+w/2,y:y+h/2+13,'text-anchor':'middle','class':'ns'},g,sub); bind(g,k); return g; }
  function gpus(x0,y,h){ for(var i=0;i<4;i++){ var x=x0+i*82, g=S('g',{'class':'node'},svg);
    S('rect',{x:x,y:y,width:74,height:h,rx:5},g); S('rect',{x:x+1,y:y+1,width:72,height:h/2-1,'class':'gv'},g); S('rect',{x:x+1,y:y+h/2,width:72,height:h/2-1,'class':'gp'},g);
    S('text',{x:x+37,y:y+h/4+4,'text-anchor':'middle','class':'ns',style:'fill:var(--ink)'},g,'vLLM engine');
    S('text',{x:x+37,y:y+h*3/4+4,'text-anchor':'middle','class':'ns',style:'fill:var(--ink)'},g,'policy worker'); bind(g,'gpu'); } }
  var wires=[];
  function wire(d,cls,dur,rev){ S('path',{d:d,'class':'wire'},svg); wires.push([d,cls,dur,rev]); }
  cont('slurm',6,6,748,344,'Slurm job: 4 nodes × 4 Vera Rubin GPUs (16 GPUs)');
  cont('head',18,36,354,304,'Node 1: Ray head');
  [0,1,2].forEach(function(i){ cont('worker',392,36+i*103,350,96,'Node '+(i+2)+': Ray worker'); });
  /* wires first so that boxes cover their ends */
  wire('M303,170 V124','pk1',2.2); wire('M303,170 V124','pk1',2.2,true);
  [0,1,2].forEach(function(i){ var yy=36+i*103;
    wire('M348,197 H384 V'+(yy+52)+' H404','pk1',3+i*0.5); wire('M348,197 H384 V'+(yy+52)+' H404','pk1',3+i*0.5,true);
    wire('M358,288 H378 V'+(yy+78)+' H404','pk2',3.6+i*0.5); });
  wire('M90,250 V224','pk1',1.8); wire('M70,326 V384','pk3',2.6); wire('M150,326 V366 H380 V384','pk3',3.4); wire('M640,340 V384','pk3',2.6);
  gpus(30,62,62);
  [0,1,2].forEach(function(i){ gpus(404,60+i*103,62); });
  cont('gym',30,138,330,94,'NeMo Gym servers');
  box('agent',40,166,100,56,'Agent'); box('res',148,166,112,56,'Resources server','checks the number'); box('proxy',268,166,84,56,'Model proxy');
  box('driver',30,250,160,76,'Driver script','GRPO loop'); box('ray',200,250,160,76,'Ray head');
  box('wandb',18,384,230,66,'W&B metrics','per-step metrics'); box('ckpt',265,384,230,66,'LoRA checkpoints','95 MB adapter every 5 steps'); box('glog',512,384,230,66,'GPU logs','nvidia-smi every 15 s');
  wires.forEach(function(w,i){
    var c=S('circle',{r:4,'class':w[1]},svg), a=S('animateMotion',{dur:w[2]+'s',repeatCount:'indefinite',path:w[0],begin:(i%4)*0.4+'s'},c);
    if(w[3]){ a.setAttribute('keyPoints','1;0'); a.setAttribute('keyTimes','0;1'); a.setAttribute('calcMode','linear'); a.setAttribute('begin',(w[2]/2)+'s'); }
  });
  showInfo('slurm',null);

  /* one training step */
  var list=$('fl-list'), cSel=$('fl-c'), note=$('fl-note'), R='all', items=[], on=-1, ft=null;
  var STG=[['Sample 64 questions','from the 458,702 training questions',null],
           ['vLLM generates 8 answers each','512 answers on 16 engines','gen'],
           ['NeMo Gym verifies','the resources server checks the final number',null],
           ['Rewards','1 − c × tokens / 4096 if correct, otherwise 0',null],
           ['GRPO advantages','log-probabilities of the answers; leave-one-out baseline','logp'],
           ['LoRA update on 16 GPUs','rank-32 adapter, gradient update','train'],
           ['Merge and push weights to vLLM','the refit; then the next step starts','refit']];
  STG.forEach(function(q){ var li=el('li',null,list); el('b',null,li,q[0]); el('span',{'class':'ds'},li,q[1]); items.push({li:li,tm:el('span',{'class':'tm'},li),k:q[2]}); });
  function updFlow(){
    var p=D.phase[cSel.value][R];
    items.forEach(function(it){ it.tm.textContent=it.k?fmt(p[it.k],1)+' s ('+fmt(p[it.k]/p.total*100,0)+'% of the step)':'not timed separately'; });
    note.textContent='Mean seconds over the '+D.coef[cSel.value].n+' cricket runs with fixed c = '+cSel.value+'; mean step time '+fmt(p.total,1)+' s. Checkpointing and time not covered by a logged phase add '+fmt(p.misc,1)+
      ' s. Of the refit, '+fmt(p.transfer,1)+' s is the weight transfer itself. Sampling the questions, verification and the reward are not timed separately in the training log.';
  }
  function tick(){
    if(on>=0) items[on].li.classList.remove('on');
    on=(on+1)%items.length; items[on].li.classList.add('on');
    var p=D.phase[cSel.value][R], k=items[on].k;
    ft=setTimeout(tick,700+(k?3200*p[k]/p.total:0));
  }
  var playing=false;
  function setPlaying(v){
    playing=v; playBtn.textContent=v?'Pause':'Play'; playBtn.setAttribute('aria-pressed',v?'true':'false');
    if(v){ if(svg.unpauseAnimations) svg.unpauseAnimations(); if(!ft) tick(); }
    else { if(svg.pauseAnimations) svg.pauseAnimations(); clearTimeout(ft); ft=null; }
  }
  playBtn.addEventListener('click',function(){ setPlaying(!playing); });
  cSel.value='1.0'; cSel.addEventListener('change',updFlow);
  segGroup('fl-seg',function(v){ R=v; updFlow(); });
  updFlow(); setPlaying(!RM);
  if(RM){ items[0].li.classList.add('on'); on=0; }
})();

/* ---------- GPU telemetry across runs ---------- */
(function(){
  var CAP=D.memMiB/1024;
  var RUNS=CKALL.map(function(r){ return {r:r,task:'Cricket',tk:'c'}; }).concat(GSALL.map(function(r){ return {r:r,task:'GSM8K',tk:'g'}; }));
  function jobsOf(r){ return r.jobs.join(', '); }

  /* 1. per-run bars */
  var XM={ power:{label:'Mean power per GPU (W)',d:0,unit:' W',get:function(g){return g.power;},note:'Mean over all job minutes and all 16 GPUs.'},
           kw:{label:'Mean total power of the 16 GPUs (kW)',d:2,unit:' kW',get:function(g){return g.power*16/1000;},note:'Mean power per GPU × 16.'},
           kwh:{label:'Training energy per run (kWh)',d:1,unit:' kWh',get:function(g){return g.kwh;},note:'Sum over job minutes of mean power per GPU × 16 / 60. Includes start-up and, for resumed runs, the second job.'},
           util:{label:'Mean GPU utilisation (%)',d:1,unit:'%',get:function(g){return g.util;},note:'Mean over all job minutes and all 16 GPUs, including start-up.'},
           mem:{label:'Mean memory per GPU once loaded (GiB)',d:1,unit:' GiB',get:function(g){return g.mem_loaded/1024;},note:'Mean over the minutes in which mean memory in use per GPU is at least 10,000 MiB.'},
           peak:{label:'Peak single-GPU memory (GiB)',d:1,unit:' GiB',get:function(g){return g.peak/1024;},cap:true,note:'Highest value on any single GPU in any minute of the run. The dashed line is the capacity of one GPU.'},
           minutes:{label:'Job minutes',d:0,unit:' min',get:function(g){return g.minutes;},note:'Minutes of GPU log over all jobs of the run.'} };
  var metSel=$('xb-met'), sortCb=$('xb-sort'), lg=$('xb-legend');
  SETS.forEach(function(c){ var sp=el('span',{style:'display:inline-flex;align-items:center;gap:6px;font-size:.88rem;margin-right:10px'},lg); el('span',{'class':'chip cv-'+SETCLS[c]},sp); sp.appendChild(document.createTextNode(SETNAME[c])); });
  el('span',{style:'font-size:.88rem;color:var(--muted)'},lg,'filled: cricket; outlined: GSM8K; dashed outline: adaptive baseline');
  var st=null;
  function drawBars(){
    var f=frame($('ch-xbars'),'Bar chart comparing one GPU metric across all cricket and GSM8K runs',0.42,300,400);
    var m={l:58,r:12,t:24,b:66}, ph=f.h-m.t-m.b;
    st={f:f,m:m,ph:ph,axis:S('g',null,f.svg),lab:S('g',null,f.svg),bars:[],vals:[]};
    S('line',{x1:m.l,x2:f.w-m.r,y1:f.h-m.b,y2:f.h-m.b,'class':'axis'},f.svg);
    RUNS.forEach(function(q){
      var b=S('rect',{x:0,y:m.t,width:10,height:ph,'class':'xbar cv-'+SETCLS[q.r.set]+(q.tk==='g'?' gsm':'')+(q.r.kind==='fixed'?'':' blb'),tabindex:'0'},f.svg);
      bindTip(b,function(){ var M=XM[metSel.value], g=q.r.gs; return tipRows(q.r.run,[['Task',q.task],['Setting / seed',SETNAME[q.r.set]+' / '+q.r.seed],[M.label,fmt(M.get(g),M.d)],
        ['Job ids',jobsOf(q.r)],['Job minutes',g.minutes],['Energy',fmt(g.kwh,1)+' kWh'],['Power per GPU',fmt(g.power,0)+' W']]); });
      st.bars.push(b);
      st.vals.push(S('text',{x:0,y:0,'text-anchor':'middle','class':'dl xval',style:'font-size:10.5px'},f.svg,''));
    });
    updBars();
  }
  function updBars(){
    if(!st) return;
    var f=st.f, m=st.m, M=XM[metSel.value], sorted=sortCb.checked, pw=f.w-m.l-m.r;
    var vals=RUNS.map(function(q){ return M.get(q.r.gs); }), mx=M.cap?300:niceMax(Math.max.apply(null,vals)*1.08);
    var y=lin(0,mx,f.h-m.b,m.t);
    st.axis.textContent=''; st.lab.textContent='';
    var hold={svg:st.axis,w:f.w,h:f.h};
    yAxis(hold,m,y,ticks(mx,5),function(v){return fmt(v,mx<20?1:0);},M.label);
    if(M.cap){ S('line',{x1:m.l,x2:f.w-m.r,y1:y(CAP),y2:y(CAP),'class':'ref'},st.axis);
      S('text',{x:f.w-m.r-4,y:y(CAP)-6,'text-anchor':'end','class':'dl'},st.axis,'capacity of one GPU '+fmt(CAP,1)+' GiB'); }
    /* slot positions */
    var xs=[], order=RUNS.map(function(q,i){return i;}), groups=[], tasks=[];
    if(sorted){
      order.sort(function(a,b){ return vals[b]-vals[a]; });
      var sw=pw/RUNS.length; order.forEach(function(i,rank){ xs[i]=m.l+sw*(rank+0.5); });
      var slot=sw;
    } else {
      var u=0, pos=[];
      RUNS.forEach(function(q,i){
        if(i>0){ var pq=RUNS[i-1]; if(pq.tk!==q.tk) u+=1.5; else if(pq.r.set!==q.r.set) u+=0.5; }
        pos[i]=u; u+=1;
      });
      var slot=pw/u; RUNS.forEach(function(q,i){ xs[i]=m.l+slot*(pos[i]+0.5); });
      RUNS.forEach(function(q,i){
        var g=groups[groups.length-1]; if(!g||g.tk!==q.tk||g.c!==q.r.set){ g={tk:q.tk,c:q.r.set,a:xs[i],b:xs[i]}; groups.push(g); } else g.b=xs[i];
        var t=tasks[tasks.length-1]; if(!t||t.tk!==q.tk){ t={tk:q.tk,name:q.task,a:xs[i],b:xs[i],n:1}; tasks.push(t); } else { t.b=xs[i]; t.n+=1; }
      });
    }
    var bw=Math.max(3,Math.min(34,slot*0.72)), showVals=slot>=36;
    RUNS.forEach(function(q,i){
      var b=st.bars[i], v=vals[i];
      b.setAttribute('width',bw);
      b.style.transform='translate('+(xs[i]-bw/2).toFixed(1)+'px,0px) scaleY('+Math.max(0.001,v/mx).toFixed(4)+')';
      b.setAttribute('aria-label',q.r.run+': '+fmt(v,M.d)+M.unit+'; jobs '+jobsOf(q.r));
      st.vals[i].textContent=showVals?fmt(v,M.d):'';
      st.vals[i].style.transform='translate('+xs[i].toFixed(1)+'px,'+(y(v)-5).toFixed(1)+'px)';
      if(!sorted&&slot>=17) S('text',{x:xs[i],y:f.h-m.b+15,'text-anchor':'middle',style:'font-size:10.5px'},st.lab,'s'+q.r.seed);
    });
    if(sorted){
      S('text',{x:(m.l+f.w-m.r)/2,y:f.h-m.b+30,'text-anchor':'middle','class':'axl'},st.lab,'Runs sorted by value, highest first (hover or focus a bar for the run)');
    } else {
      groups.forEach(function(g){ var fixed=!SETLETTER[g.c];
        S('text',{x:(g.a+g.b)/2,y:f.h-m.b+31,'text-anchor':'middle',style:'font-size:11px'},st.lab,fixed?((slot>=20?'c = ':'')+g.c):(slot>=14?SETSHORT[g.c]:SETLETTER[g.c])); });
      tasks.forEach(function(t){
        S('line',{x1:t.a-bw/2,x2:t.b+bw/2,y1:f.h-m.b+40,y2:f.h-m.b+40,'class':'axis'},st.lab);
        S('text',{x:(t.a+t.b)/2,y:f.h-m.b+56,'text-anchor':'middle','class':'dl'},st.lab,t.name+(f.w<640?'':' ('+t.n+' runs)'));
      });
    }
    $('xb-note').textContent=M.note;
  }
  metSel.addEventListener('change',updBars); sortCb.addEventListener('change',updBars);
  redraws.push(drawBars);

  /* 2. overlay time series */
  var OM={ power:{i:3,k:1,label:'Power per GPU, mean of 16 (W)',d:0,unit:' W'}, util:{i:0,k:1,label:'GPU utilisation, mean of 16 GPUs (%)',d:1,unit:'%'},
           mem:{i:1,k:1/1024,label:'Memory in use per GPU, mean of 16 (GiB)',d:1,unit:' GiB',cap:true}, peak:{i:2,k:1/1024,label:'Highest single-GPU memory (GiB)',d:1,unit:' GiB',cap:true} };
  var taskSel=$('xo-task'), omSel=$('xo-met'), smooth=$('xo-smooth'), oshow={};
  SETS.forEach(function(c){
    oshow[c]=true; var l=el('label',null,$('xo-checks')), cb=el('input',{type:'checkbox'},l); cb.checked=true;
    l.appendChild(swatch(c)); l.appendChild(document.createTextNode(SETSHORT[c]));
    cb.addEventListener('change',function(){ oshow[c]=cb.checked; drawOver(); });
  });
  function series(r,M,sm){
    var out=[];
    r.gpu.forEach(function(sg){
      var v=sg.rows.map(function(row){ return row[M.i]*M.k; });
      v.forEach(function(x,i){
        var val=x;
        if(sm){ var a=Math.max(0,i-2), b=Math.min(v.length-1,i+2), t=0; for(var j=a;j<=b;j++) t+=v[j]; val=t/(b-a+1); }
        out.push({v:val,start:i===0,job:sg.job,m:i});
      });
    });
    return out;
  }
  function drawOver(){
    var M=OM[omSel.value], tk=taskSel.value, sm=smooth.checked;
    var all=RUNS.filter(function(q){ return q.tk===tk; }), vis=all.filter(function(q){ return oshow[q.r.set]; });
    var f=frame($('ch-xover'),'Line chart of '+M.label+' per minute of job time, one line per run',0.48,300,440);
    var m={l:58,r:18,t:14,b:46}, n=1, mx=0;
    var ser=vis.map(function(q){ return {q:q,pts:series(q.r,M,sm)}; });
    RUNS.forEach(function(q){ var c=0; q.r.gpu.forEach(function(sg){ c+=sg.rows.length; sg.rows.forEach(function(row){ var v=row[M.i]*M.k; if(v>mx) mx=v; }); }); if(q.tk===tk&&c>n) n=c; });
    mx=M.cap?280:(omSel.value==='util'?niceMax(mx):niceMax(mx));
    var x=lin(0,n-1,m.l,f.w-m.r), y=lin(0,mx,f.h-m.b,m.t), tk2=[], stepx=f.narrow?30:15;
    for(var t=0;t<n;t+=stepx) tk2.push(t);
    yAxis(f,m,y,ticks(mx,M.cap?7:5),function(v){return fmt(v,0);},M.label);
    xAxis(f,m,x,tk2,function(v){return v;},'Minutes of job time (gaps between jobs removed)');
    if(M.cap){ S('line',{x1:m.l,x2:f.w-m.r,y1:y(CAP),y2:y(CAP),'class':'ref'},f.svg);
      S('text',{x:f.w-m.r-4,y:y(CAP)+15,'text-anchor':'end','class':'dl'},f.svg,'capacity of one GPU '+fmt(CAP,1)+' GiB'); }
    if(!ser.length){ S('text',{x:f.w/2,y:f.h/2,'text-anchor':'middle'},f.svg,'No setting selected'); return; }
    var paths=ser.map(function(sr){
      var d=''; sr.pts.forEach(function(p,i){ d+=(i===0||p.start?'M':'L')+x(i).toFixed(1)+','+y(Math.min(p.v,mx)).toFixed(1); });
      return S('path',{d:d,'class':'line strokec cv-'+SETCLS[sr.q.r.set],'stroke-width':1.6},f.svg);
    });
    var cross=S('line',{y1:m.t,y2:f.h-m.b,stroke:'var(--ink)','stroke-width':1.2,visibility:'hidden'},f.svg);
    var hit=S('rect',{x:m.l,y:m.t,width:f.w-m.l-m.r,height:f.h-m.t-m.b,fill:'transparent'},f.svg);
    function move(e){
      var bb=f.svg.getBoundingClientRect(), i=Math.max(0,Math.min(n-1,Math.round(x.inv((e.clientX-bb.left)*f.w/bb.width))));
      cross.setAttribute('x1',x(i)); cross.setAttribute('x2',x(i)); cross.setAttribute('visibility','visible');
      showTip(tipRows('Minute '+(i+1)+' of job time'+(sm?' (5-minute average)':''),ser.map(function(sr){ var p=sr.pts[i]; return [sr.q.r.run,p?fmt(p.v,M.d)+M.unit:'finished']; })),e.clientX,e.clientY);
    }
    hit.addEventListener('pointermove',move); hit.addEventListener('pointerdown',move);
    hit.addEventListener('pointerleave',function(){ cross.setAttribute('visibility','hidden'); hideTip(); });
  }
  [taskSel,omSel,smooth].forEach(function(n){ n.addEventListener('change',drawOver); });
  redraws.push(drawOver);

  /* 3. small multiples of power per GPU with a sweep cursor */
  var grid=$('xs-grid'), play=$('xs-play'), rng=$('xs-min'), out=$('xs-out'), cells=[], maxN=1, maxP=0, timer=null, pos=0, VW=160, VH=64;
  RUNS.forEach(function(q){ var p=[]; q.r.gpu.forEach(function(sg){ sg.rows.forEach(function(row,i){ p.push({v:row[3],start:i===0}); if(row[3]>maxP) maxP=row[3]; }); }); q.pw=p; if(p.length>maxN) maxN=p.length; });
  maxP=niceMax(maxP);
  var sx=lin(0,maxN-1,1,VW-1), sy=lin(0,maxP,VH-1,2);
  RUNS.forEach(function(q){
    var cell=el('div',{'class':'xcell cv-'+SETCLS[q.r.set]},grid), hd=el('div',{'class':'hd'},cell);
    el('span',{'class':'chip'},hd); hd.appendChild(document.createTextNode(q.r.run)); hd.title=q.r.run+' (jobs '+jobsOf(q.r)+')';
    var sv=S('svg',{viewBox:'0 0 '+VW+' '+VH,role:'img','aria-label':'Power per GPU over job time for '+q.r.run+': mean '+fmt(q.r.gs.power,0)+' W over '+q.r.gs.minutes+' minutes'},cell);
    [0,maxP/2,maxP].forEach(function(v){ S('line',{x1:0,x2:VW,y1:sy(v),y2:sy(v),'class':'grid'},sv); });
    var d=''; q.pw.forEach(function(p,i){ d+=(i===0||p.start?'M':'L')+sx(i).toFixed(1)+','+sy(p.v).toFixed(1); });
    S('path',{d:d,'class':'ln'},sv);
    cells.push({q:q,cu:S('line',{y1:0,y2:VH,'class':'cu'},sv),rd:el('div',{'class':'rd'},cell)});
  });
  rng.max=maxN-1;
  $('xs-note').textContent='Every panel has the same axes: power per GPU from 0 to '+fmt(maxP,0)+' W (grid lines at 0, '+fmt(maxP/2,0)+' and '+fmt(maxP,0)+' W) against minutes of job time from 0 to '+maxN+
    ', with the gaps between jobs removed. A panel whose line ends early is a shorter run. The cursor shows the same minute of job time in every run, not the same wall-clock time.';
  function setPos(v){
    pos=Math.max(0,Math.min(maxN-1,v)); rng.value=pos; out.textContent='Minute '+(pos+1)+' of '+maxN;
    cells.forEach(function(c){
      var p=c.q.pw[pos];
      c.cu.setAttribute('x1',sx(pos)); c.cu.setAttribute('x2',sx(pos)); c.cu.setAttribute('visibility',p?'visible':'hidden');
      c.rd.textContent=p?fmt(p.v,0)+' W per GPU':'finished after '+c.q.pw.length+' min';
    });
  }
  function stop(){ if(timer) clearInterval(timer); timer=null; play.textContent='Play'; play.setAttribute('aria-pressed','false'); }
  play.addEventListener('click',function(){
    if(timer){ stop(); return; }
    if(pos>=maxN-1) setPos(0);
    play.textContent='Pause'; play.setAttribute('aria-pressed','true');
    timer=setInterval(function(){ if(pos>=maxN-1){ stop(); return; } setPos(pos+1); },RM?600:130);
  });
  rng.addEventListener('input',function(){ stop(); setPos(+rng.value); });
  setPos(0);
})();

/* ---------- 5. throughput and energy ---------- */
var enSel=document.getElementById('en-sel');
var EN={ mwh:{label:'Energy per correct answer (mWh)',d:1,unit:' mWh'}, aps:{label:'Answers per second',d:1,unit:' /s'}, power:{label:'Average GPU power (W)',d:0,unit:' W'} };
enSel.addEventListener('change',drawEnergy);
function drawEnergy(){ energyBars('ch-energy',enSel.value,{coefs:D.coefs,coef:D.coef,runs:D.ck,baseEn:D.base.en}); }
function energyBars(hostId,k,src){
  var M=EN[k], nc=src.coefs.length;
  var f=frame(document.getElementById(hostId),'Bar chart of '+M.label+' by length coefficient with the base model as a reference line',0.5,280,400);
  var m={l:58,r:18,t:20,b:46};
  var mx=src.baseEn[k]; src.runs.forEach(function(r){ if(r.en[k]>mx) mx=r.en[k]; }); mx=niceMax(mx*1.05);
  var y=lin(0,mx,f.h-m.b,m.t), bw=(f.w-m.l-m.r)/nc, w=Math.min(64,bw*0.5);
  yAxis(f,m,y,ticks(mx,5),function(v){return fmt(v,mx<20?1:0);},M.label);
  S('text',{x:(m.l+f.w-m.r)/2,y:f.h-6,'text-anchor':'middle','class':'axl'},f.svg,'Length coefficient c (dimensionless)');
  if(k==='power'){
    S('rect',{x:m.l,y:y(520),width:f.w-m.l-m.r,height:y(490)-y(520),fill:'var(--axis)',opacity:0.3},f.svg);
    S('text',{x:m.l+6,y:y(490)+14,'class':'axl'},f.svg,'idle with model loaded, about 490–520 W');
  }
  src.coefs.forEach(function(c,i){
    var s=src.coef[c][k], cx=m.l+bw*(i+0.5), y0=y(0), y1=y(s.mean), g=S('g',{'class':'cv-'+CK[c]},f.svg), rr=Math.min(4,(y0-y1)/2);
    var bar=S('path',{'class':'fillc pt',tabindex:'0','aria-label':'c = '+c+', mean of '+src.coef[c].n+' seeds: '+fmt(s.mean,M.d)+M.unit,
      d:'M'+(cx-w/2)+','+y0+'V'+(y1+rr)+'q0,'+(-rr)+' '+rr+','+(-rr)+'H'+(cx+w/2-rr)+'q'+rr+',0 '+rr+','+rr+'V'+y0+'z'},g);
    bindTip(bar,function(){ return tipRows('c = '+c+', mean of '+src.coef[c].n+' seeds',[[M.label,fmt(s.mean,M.d)],['Min–max',fmt(s.min,M.d)+'–'+fmt(s.max,M.d)],
      ['Base model',fmt(src.baseEn[k],M.d)],['Relative to base',fmt(s.mean/src.baseEn[k],2)+'×']]); });
    S('text',{x:cx,y:f.h-m.b+19,'text-anchor':'middle'},f.svg,'c = '+c);
    var runs=src.runs.filter(function(r){return r.c===c;}), top=y1;
    runs.forEach(function(run,j){
      var py=y(run.en[k]); if(py<top) top=py;
      var p=S('circle',{cx:cx+(j-(runs.length-1)/2)*Math.min(14,w/4),cy:py,r:4.5,fill:'var(--ink)','class':'ring pt',tabindex:'0','aria-label':run.run+': '+fmt(run.en[k],M.d)+M.unit},f.svg);
      bindTip(p,function(){ return tipRows(run.run,[[M.label,fmt(run.en[k],M.d)],['Evaluation duration',fmt(run.en.seconds,0)+' s'],['Power samples',run.en.samples],
        ['Output tokens per second',fmt(run.en.tps,0)]]); });
    });
    S('text',{x:cx,y:top-9,'text-anchor':'middle','class':'dl'},f.svg,fmt(s.mean,M.d));
  });
  S('line',{x1:m.l,x2:f.w-m.r,y1:f.h-m.b,y2:f.h-m.b,'class':'axis'},f.svg);
  var by=y(src.baseEn[k]);
  S('line',{x1:m.l,x2:f.w-m.r,y1:by,y2:by,'class':'ref'},f.svg);
  S('text',{x:k==='aps'?m.l+6:f.w-m.r-4,y:k==='aps'?by-6:by+16,'text-anchor':k==='aps'?'start':'end','class':'dl'},f.svg,'base model '+fmt(src.baseEn[k],M.d)+M.unit);
}

/* ---------- 6. architectures ---------- */
var AR={ acc:{get:function(s,e){return s.overall.acc;},d:2,unit:'%',max:100,note:'Held-out accuracy over 2,400 sampled answers. Bars start at 0%.'},
         tok:{get:function(s,e){return s.overall.tok;},d:0,unit:' tokens',note:'Mean output tokens per answer.'},
         trunc:{get:function(s,e){return s.overall.trunc;},d:2,unit:'%',note:'Share of answers that reached the 4,096-token limit before finishing. All three tuned adapters had none.'},
         mwh:{get:function(s,e){return e.mwh;},d:1,unit:' mWh',note:'Energy per correct answer, serving GPU, idle power included. For Nemotron the energy figures come from the re-evaluation two days after the first evaluation; the other three metrics use the first evaluation.'} };
var arM='acc', arBuilt=false;
function drawArch(animate){
  var host=document.getElementById('ch-arch'), M=AR[arM];
  if(!arBuilt){
    D.archs.forEach(function(a){
      var row=el('div',{'class':'m'},host), left=el('div',null,row);
      el('div',{'class':'nm'},left,a.name); el('div',{'class':'kd'},left,a.kind); el('div',{'class':'kd'},left,a.method);
      var right=el('div',null,row);
      ['base','tuned'].forEach(function(tag){
        var br=el('div',{'class':'brow cv-'+tag},right); el('span',{'class':'lab'},br,tag==='base'?'Base':'Tuned');
        var trk=el('div',{'class':'trk'},br); el('div',{'class':'bar'},trk); el('span',{'class':'val'},br);
      });
    });
    arBuilt=true;
  }
  var mx=M.max||0;
  if(!M.max) D.archs.forEach(function(a){ mx=Math.max(mx,M.get(a.base,a.base_en),M.get(a.tuned,a.tuned_en)); });
  var rows=host.querySelectorAll('.brow');
  D.archs.forEach(function(a,i){
    ['base','tuned'].forEach(function(tag,j){
      var v=M.get(a[tag],a[tag+'_en']), br=rows[i*2+j];
      br.querySelector('.bar').style.width=(mx>0?Math.max(v/mx*100,v>0?0.5:0):0)+'%';
      br.querySelector('.val').textContent=fmt(v,M.d)+M.unit;
      br.setAttribute('aria-label',a.name+', '+tag+': '+fmt(v,M.d)+M.unit);
    });
  });
  document.getElementById('ar-note').textContent=M.note;
}
document.getElementById('ar-seg').addEventListener('click',function(e){
  var b=e.target.closest('button'); if(!b) return;
  arM=b.getAttribute('data-m');
  this.querySelectorAll('button').forEach(function(x){ x.setAttribute('aria-pressed',x===b?'true':'false'); });
  drawArch();
});

/* ---------- 7. training cost ---------- */
(function(){
  var tb=document.querySelector('#tb-cost tbody'), mx=0;
  D.earlier.forEach(function(r){ if(r.gpuh>mx) mx=r.gpuh; });
  function row(method,model,gh,gpuh,gpuhText,acc,tok,scorer){
    var tr=el('tr',null,tb);
    el('td',{'class':'l wrap'},tr,method); el('td',{'class':'l'},tr,model); el('td',null,tr,gh);
    var td=el('td',{'class':'l'},tr); var b=el('span',{'class':'gbar'},td); b.style.width=Math.round(gpuh/mx*90)+'px'; td.appendChild(document.createTextNode(gpuhText));
    el('td',null,tr,acc); el('td',null,tr,tok);
    var s=el('td',{'class':'l'},tr); if(scorer==='eval.py'){ el('span',{'class':'flag'},s,'eval.py'); } else s.textContent=scorer;
  }
  D.earlier.forEach(function(r){
    row(r.method,r.model,r.gpus+' × '+(r.hours_approx?'~':'')+fmt(r.hours,2)+' h',r.gpuh,'≈ '+r.gpuh,
      fmt(r.acc0,2)+'% → '+fmt(r.acc1,2)+'%',fmt(r.tok0,0)+' → '+fmt(r.tok1,0),r.scorer);
  });
  var per=D.totals.train_gpu_h/D.sweep.length, a=D.coefs.map(function(c){return D.coef[c].acc.mean;}), t=D.coefs.map(function(c){return D.coef[c].tok.mean;});
  row('NeMo RL (GRPO), 60 steps, this sweep (GPU-hours: mean of the first 12 runs)','Nemotron-3.5-Lightning-30B-A3B','16 × '+fmt(per/16,2)+' h',per,fmt(per,1),
    fmt(D.base.acc,2)+'% → '+fmt(Math.min.apply(null,a),2)+'–'+fmt(Math.max.apply(null,a),2)+'%',
    fmt(D.base.tok,0)+' → '+fmt(Math.min.apply(null,t),0)+'–'+fmt(Math.max.apply(null,t),0),'NeMo Gym');
})();

/* ---------- 8. sortable table ---------- */
(function(){
  var cols=[
    ['Coefficient',function(r){return +r.c;},function(r){return r.c;}],
    ['Seed',function(r){return r.seed;},function(r){return r.seed;}],
    ['Accuracy %',function(r){return r.sum.overall.acc;},2],
    ['Tokens',function(r){return r.sum.overall.tok;},0],
    ['Cut-off %',function(r){return r.sum.overall.trunc;},2],
    ['Run rate %',function(r){return r.sum.run_rate.acc;},2],
    ['Chase rate %',function(r){return r.sum.chase_rate.acc;},2],
    ['Milestone %',function(r){return r.sum.milestone.acc;},2],
    ['Answers/s',function(r){return r.en.aps;},1],
    ['GPU power W',function(r){return r.en.power;},0],
    ['mWh/correct',function(r){return r.en.mwh;},1],
    ['Doubled',function(r){return r.doubled;},0],
    ['If doubled counted %',function(r){return r.adj;},2]
  ];
  var head=document.querySelector('#tb-runs thead tr'), body=document.querySelector('#tb-runs tbody'), sortCol=-1, dir=1, ths=[];
  cols.forEach(function(c,i){
    var th=el('th',{scope:'col','aria-sort':'none'},head), b=el('button',{type:'button'},th);
    b.appendChild(document.createTextNode(c[0])); el('span',{'class':'ar','aria-hidden':'true'},b,'');
    b.addEventListener('click',function(){ if(sortCol===i) dir=-dir; else { sortCol=i; dir=i<2?1:-1; } render(); });
    ths.push(th);
  });
  function render(){
    var rows=D.ck.slice();
    if(sortCol>=0) rows.sort(function(a,b){ var d=cols[sortCol][1](a)-cols[sortCol][1](b); return d?d*dir:(+a.c-+b.c)||(a.seed-b.seed); });
    ths.forEach(function(th,i){ th.setAttribute('aria-sort',i===sortCol?(dir>0?'ascending':'descending'):'none');
      th.querySelector('.ar').textContent=i===sortCol?(dir>0?'▲':'▼'):''; });
    body.textContent='';
    rows.forEach(function(r){
      var tr=el('tr',null,body);
      cols.forEach(function(c,i){
        var v=typeof c[2]==='function'?c[2](r):fmt(c[1](r),c[2]);
        var td=el('td',null,tr);
        if(i===0){ el('span',{'class':'chip cv-'+CK[r.c]},td); td.appendChild(document.createTextNode('c = '+v)); } else td.textContent=v;
      });
    });
  }
  render();
})();

/* ---------- GSM8K ---------- */
var G=D.G, gHidden={}, gMeans=false;
(function(){
  var lg=$('gs-legend');
  [['base','Base model']].concat(G.coefs.map(function(c){ return [c,'c = '+c]; })).forEach(function(q){
    var b=el('button',{type:'button','aria-pressed':'true'},lg);
    b.appendChild(swatch(q[0])); b.appendChild(document.createTextNode(q[1]));
    b.addEventListener('click',function(){ gHidden[q[0]]=!gHidden[q[0]]; b.setAttribute('aria-pressed',gHidden[q[0]]?'false':'true'); drawGScatter(); });
  });
  $('gs-means').addEventListener('change',function(e){ gMeans=e.target.checked; drawGScatter(); });
  $('gs-zoom').addEventListener('change',drawGScatter);
})();
function drawGScatter(){
  var f=frame($('ch-gscatter'),'Scatter plot of GSM8K test accuracy against mean output tokens for each run',0.5,280,420);
  var m={l:58,r:18,t:14,b:46};
  var zoom=$('gs-zoom').checked, ylo=zoom?91:45, yhi=zoom?97:100;
  var x=logs(60,1100,m.l,f.w-m.r), y=lin(ylo,yhi+(zoom?0:1.5),f.h-m.b,m.t), r=f.narrow?5:6, bo=G.base.sum.overall;
  yAxis(f,m,y,zoom?[91,92,93,94,95,96,97]:[50,60,70,80,90,100],function(t){return t+'%';},'Test accuracy (%)');
  xAxis(f,m,x,f.narrow?[100,200,500,1000]:[70,100,200,300,500,700,1000],function(t){return fmt(t,0);},'Mean output tokens per answer (log scale)');
  function rows(o,en){ return [['Accuracy',fmt(o.acc,2)+'%'],['Gain over base',(o.acc-bo.acc>=0?'+':'')+fmt(o.acc-bo.acc,2)+' points'],['Mean output tokens',fmt(o.tok,0)],
    ['Cut off at limit',fmt(o.trunc,2)+'%'],['Answers per second',fmt(en.aps,1)],['Energy per correct',fmt(en.mwh,1)+' mWh']]; }
  function point(key,cls,o,en,title,extra,dim){
    var p=S('path',{d:shapePath(SHAPE[key],x(o.tok),y(o.acc),r),'class':'pt ring fillc cv-'+cls,tabindex:'0','aria-label':title+': '+fmt(o.acc,2)+'% accuracy, '+fmt(o.tok,0)+' tokens'},f.svg);
    if(dim) p.setAttribute('opacity','0.45');
    bindTip(p,function(){ return tipRows(title,extra.concat(rows(o,en))); });
  }
  if(!gHidden.base){
    S('line',{x1:m.l,x2:f.w-m.r,y1:y(bo.acc),y2:y(bo.acc),'class':'ref'},f.svg);
    point('base','base',bo,G.base.en,'GSM8K base model',[]);
    S('text',{x:x(bo.tok),y:y(bo.acc)-12,'text-anchor':'middle','class':'dl'},f.svg,'base model '+fmt(bo.acc,2)+'%');
  }
  G.coefs.forEach(function(c){
    if(gHidden[c]) return;
    G.ev.filter(function(q){return q.c===c;}).forEach(function(q){
      var o=q.sum.overall, inside=o.acc>=ylo;
      if(q.doubled) adjMark(f.svg,x(o.tok),inside?y(o.acc):f.h-m.b,y(q.adj),SHAPE[c],CK[c],r,q,gMeans);
      if(inside) point(c,CK[c],o,q.en,q.run,[['Coefficient / seed','c = '+c+' / '+q.seed]].concat(repRows(q)),gMeans);
    });
  });
  /* control runs of 2026-11-30: one marker each, never part of the per-coefficient means */
  G.ctl.forEach(function(q){ var o=q.sum.overall; if(o.acc<ylo) return;
    point(q.set,SETCLS[q.set],o,q.en,q.run,[['Control',q.variant],['Coefficient / seed','c = '+q.c+' / '+q.seed]].concat(repRows(q)),gMeans); });
  if(gMeans) G.coefs.forEach(function(c){
    if(gHidden[c]) return;
    var s=G.coef[c], cx=x(s.tok.mean), cy=y(Math.max(ylo,s.acc.mean)), g=S('g',{'class':'cv-'+CK[c]},f.svg), cap=4;
    function yc(v){ return y(Math.max(ylo,v)); }
    if(s.n_doubled){ S('line',{x1:cx,x2:cx,y1:cy,y2:y(s.adj.mean),'class':'adjl'},g); S('path',{d:shapePath(SHAPE[c],cx,y(s.adj.mean),r+3),'class':'adjm'},g); }
    S('path',{'class':'whisk strokec',d:'M'+x(s.tok.min)+','+cy+'H'+x(s.tok.max)+'M'+x(s.tok.min)+','+(cy-cap)+'v'+(2*cap)+'M'+x(s.tok.max)+','+(cy-cap)+'v'+(2*cap)+
      'M'+cx+','+yc(s.acc.min)+'V'+yc(s.acc.max)+'M'+(cx-cap)+','+yc(s.acc.min)+'h'+(2*cap)+'M'+(cx-cap)+','+yc(s.acc.max)+'h'+(2*cap)},g);
    var p=S('path',{d:shapePath(SHAPE[c],cx,cy,r+3),'class':'pt ring fillc',tabindex:'0','aria-label':'Mean of '+s.n+' seeds (harness), c = '+c+': '+fmt(s.acc.mean,2)+'% accuracy, '+fmt(s.tok.mean,0)+' tokens'},g);
    bindTip(p,function(){ return tipRows('c = '+c+', mean of '+s.n+' seeds',[['Accuracy (harness)',fmt(s.acc.mean,2)+'%'],['If doubled counted (estimate)',fmt(s.adj.mean,2)+'%'],['Accuracy min–max',fmt(s.acc.min,2)+'–'+fmt(s.acc.max,2)+'%'],
      ['Mean output tokens',fmt(s.tok.mean,0)],['Tokens min–max',fmt(s.tok.min,0)+'–'+fmt(s.tok.max,0)],['Energy per correct',fmt(s.mwh.mean,1)+' mWh']]); });
    S('text',{x:cx,y:Math.min(yc(s.acc.min)+19,f.h-m.b-4),'text-anchor':'middle','class':'dl'},f.svg,'c = '+c);
  });
}
var genSel=$('gen-sel');
function drawGEnergy(){ energyBars('ch-genergy',genSel.value,{coefs:G.coefs,coef:G.coef,runs:G.ev,baseEn:G.base.en}); }
genSel.addEventListener('change',drawGEnergy);
curvePanel({id:'gtrain',runs:GSALL,groups:['0','0.1','0.4','gated','lagr','nostd','repfix'],metrics:{
  '1':{label:'Average reward per step (0–1)',name:'Average reward',d:3,unit:'',dom:[0,1],td:1,get:trainCol(1),
       note:'Reward is not comparable across coefficients: it includes the length term. Compare coefficients on test accuracy instead.'},
  '2':{label:'Mean answer length (output tokens, log scale)',name:'Mean answer tokens',d:0,unit:' tokens',scale:'log',dom:[40,3000],ticks:[50,100,200,500,1000,2000],get:trainCol(2),
       note:'Mean output tokens of the 512 answers sampled in each training step (64 questions × 8 answers).'},
  '3':{label:'Step time (seconds)',name:'Step time',d:0,unit:' s',get:trainCol(3),
       note:'Wall-clock seconds per training step on 16 GPUs. The first step of a job, and the first step after a resume, is slower because of warm-up.'}
}});
(function(){
  var tb=document.querySelector('#tb-gsm tbody'), bo=G.base.sum.overall;
  function row(run,c,seed,o,en,q){
    var tr=el('tr',null,tb), td=el('td',{'class':'l'},tr);
    el('span',{'class':'chip cv-'+(c==null?'base':CK[c])},td); td.appendChild(document.createTextNode(run));
    [c==null?'–':c, seed==null?'–':seed, fmt(o.acc,2), q?fmt(q.doubled,0)+' of '+fmt(q.wrong,0):'0', q?fmt(q.adj,2):fmt(o.acc,2), c==null?'–':((o.acc-bo.acc>=0?'+':'')+fmt(o.acc-bo.acc,2)), fmt(o.tok,0), fmt(o.trunc,2), fmt(en.aps,1), fmt(en.power,0), fmt(en.mwh,1)]
      .forEach(function(v){ el('td',null,tr,v); });
  }
  row('gsm8k-base (no training)',null,null,bo,G.base.en);
  G.ev.forEach(function(q){ row(q.run,q.c,q.seed,q.sum.overall,q.en,q); });

  /* cricket and GSM8K on the same axes */
  var CM={ gain:{d:2,unit:' points',pre:'+',note:'Accuracy of the tuned adapters (mean of seeds) minus the accuracy of the task’s base model, in percentage points.'},
           tokred:{d:1,unit:'%',pre:'',max:100,note:'Reduction of mean output tokens per answer relative to the task’s base model. Bars are on a 0–100% scale.'},
           efac:{d:2,unit:'×',pre:'',note:'Energy per correct answer of the base model divided by that of the tuned adapters (mean of seeds). 1× would mean no change.'} };
  var host=$('ch-cmp'), cm='gain', rows=[];
  D.coefs.forEach(function(c){
    var row=el('div',{'class':'m'},host), left=el('div',null,row), nm=el('div',{'class':'nm'},left);
    el('span',{'class':'chip cv-'+CK[c]},nm); nm.appendChild(document.createTextNode('c = '+c));
    var right=el('div',null,row);
    [['cricket','Cricket','t1'],['gsm8k','GSM8K harness','t2'],['gsm8k_adj','GSM8K estimate','t3']].forEach(function(t){
      var br=el('div',{'class':'brow t cv-'+t[2]},right); el('span',{'class':'lab'},br,t[1]);
      var trk=el('div',{'class':'trk'},br);
      rows.push({c:c,task:t[0],name:t[1],br:br,bar:el('div',{'class':'bar'},trk),val:el('span',{'class':'val'},br)});
    });
  });
  function upd(){
    var M=CM[cm], mx=M.max||0;
    if(!M.max) rows.forEach(function(w){ var v=G.cmp[w.task][w.c]; if(v&&v[cm]>mx) mx=v[cm]; });
    rows.forEach(function(w){
      var v=G.cmp[w.task][w.c];
      w.bar.style.width=v?Math.max(0,v[cm]/mx*100)+'%':'0';
      w.val.textContent=v?(M.pre&&v[cm]<0?'−':M.pre)+fmt(Math.abs(v[cm]),M.d)+M.unit:'not run';
      w.br.setAttribute('aria-label',w.name+', c = '+w.c+': '+w.val.textContent);
    });
    $('cmp-note').textContent=M.note;
  }
  segGroup('cmp-seg',function(v){ cm=v; upd(); });
  upd();
})();

/* ---------- adaptive baselines ---------- */
var BG=[['0.1','Fixed c = 0.1','fixed01',CK['0.1']],['0.4','Fixed c = 0.4','fixed04',CK['0.4']],['gated','Accuracy-gated 0.4','gated','gated'],['lagr','Target-length controller','lagr','lagr']];
function blRuns(key){ return key==='gated'||key==='lagr'?D.bl[key]:D.ck.filter(function(r){ return r.c===key; }); }
var bHidden={}, bMeans=false;
(function(){
  var lg=$('bs-legend');
  BG.forEach(function(q){
    var b=el('button',{type:'button','aria-pressed':'true'},lg);
    b.appendChild(swatch(q[0])); b.appendChild(document.createTextNode(q[1]+' ('+blRuns(q[0]).length+' seeds)'));
    b.addEventListener('click',function(){ bHidden[q[0]]=!bHidden[q[0]]; b.setAttribute('aria-pressed',bHidden[q[0]]?'false':'true'); drawBScatter(); });
  });
  $('bs-means').addEventListener('change',function(e){ bMeans=e.target.checked; drawBScatter(); });
})();
function drawBScatter(){
  var f=frame($('ch-bscatter'),'Scatter plot of held-out cricket accuracy against mean output tokens for fixed coefficients 0.1 and 0.4 and the two adaptive baselines',0.5,300,430);
  var m={l:58,r:18,t:14,b:46};
  var x=logs(60,420,m.l,f.w-m.r), y=lin(94.5,100.3,f.h-m.b,m.t), r=f.narrow?5:6;
  yAxis(f,m,y,[95,96,97,98,99,100],function(t){return t+'%';},'Held-out accuracy (%)');
  xAxis(f,m,x,f.narrow?[70,100,200,400]:[70,100,150,200,300,400],function(t){return fmt(t,0);},'Mean output tokens per answer (log scale)');
  BG.forEach(function(q){
    if(bHidden[q[0]]) return;
    blRuns(q[0]).forEach(function(run){
      var o=run.sum.overall;
      if(run.doubled) adjMark(f.svg,x(o.tok),y(o.acc),y(run.adj),SHAPE[q[0]],q[3],r,run,bMeans);
      var p=S('path',{d:shapePath(SHAPE[q[0]],x(o.tok),y(o.acc),r),'class':'pt ring fillc cv-'+q[3],tabindex:'0','aria-label':run.run+' ('+q[1]+'): '+fmt(o.acc,2)+'% accuracy, '+fmt(o.tok,0)+' tokens'},f.svg);
      if(bMeans) p.setAttribute('opacity','0.45');
      bindTip(p,function(){ return tipRows(run.run,[['Method',q[1]],['Seed',run.seed],['Accuracy (harness)',fmt(o.acc,2)+'%'],['Mean output tokens',fmt(o.tok,0)],
        ['Answers per second',fmt(run.en.aps,1)],['Energy per correct',fmt(run.en.mwh,1)+' mWh']].concat(repRows(run))); });
    });
  });
  if(bMeans) BG.forEach(function(q){
    if(bHidden[q[0]]) return;
    var s=D.blstat[q[2]], cx=x(s.tok.mean), cy=y(s.acc.mean), g=S('g',{'class':'cv-'+q[3]},f.svg), cap=4;
    S('path',{'class':'whisk strokec',d:'M'+x(s.tok.min)+','+cy+'H'+x(s.tok.max)+'M'+x(s.tok.min)+','+(cy-cap)+'v'+(2*cap)+'M'+x(s.tok.max)+','+(cy-cap)+'v'+(2*cap)+
      'M'+cx+','+y(s.acc.min)+'V'+y(s.acc.max)+'M'+(cx-cap)+','+y(s.acc.min)+'h'+(2*cap)+'M'+(cx-cap)+','+y(s.acc.max)+'h'+(2*cap)},g);
    var p=S('path',{d:shapePath(SHAPE[q[0]],cx,cy,r+3),'class':'pt ring fillc',tabindex:'0','aria-label':q[1]+', mean of '+s.n+' seeds: '+fmt(s.acc.mean,2)+'% accuracy, '+fmt(s.tok.mean,0)+' tokens'},g);
    bindTip(p,function(){ return tipRows(q[1]+', mean of '+s.n+' seeds',[['Accuracy (harness)',fmt(s.acc.mean,2)+'%'],['Accuracy min–max',fmt(s.acc.min,2)+'–'+fmt(s.acc.max,2)+'%'],
      ['If doubled counted (estimate)',fmt(s.adj.mean,2)+'%'],['Mean output tokens',fmt(s.tok.mean,0)],['Tokens min–max',fmt(s.tok.min,0)+'–'+fmt(s.tok.max,0)],['Energy per correct',fmt(s.mwh.mean,1)+' mWh']]); });
  });
}
(function(){
  /* results table */
  var tb=document.querySelector('#tb-bl tbody');
  function cells(tr,vals){ vals.forEach(function(v){ el('td',null,tr,v); }); }
  function grp(text){ var tr=el('tr',{'class':'grp'},tb); el('td',{colspan:'8'},tr,text); }
  grp('Cricket (2,400 answers per evaluation)');
  BG.forEach(function(q){
    blRuns(q[0]).forEach(function(run){
      var tr=el('tr',null,tb), td=el('td',{'class':'l'},tr), o=run.sum.overall;
      el('span',{'class':'chip cv-'+q[3]},td); td.appendChild(document.createTextNode(q[1]));
      el('td',{'class':'l'},tr,run.run);
      cells(tr,[fmt(o.acc,2),fmt(run.adj,2),fmt(o.tok,0),fmt(run.en.aps,1),fmt(run.en.mwh,1),fmt(run.doubled,0)+' of '+fmt(run.wrong,0)]);
    });
    var s=D.blstat[q[2]], tr=el('tr',{'class':'mean'},tb);
    el('td',{'class':'l'},tr,q[1]); el('td',{'class':'l'},tr,'mean of '+s.n+' seeds (min–max)');
    cells(tr,[fmt(s.acc.mean,2)+' ('+fmt(s.acc.min,2)+'–'+fmt(s.acc.max,2)+')',fmt(s.adj.mean,2),fmt(s.tok.mean,0)+' ('+fmt(s.tok.min,0)+'–'+fmt(s.tok.max,0)+')',
      fmt(s.aps.mean,1),fmt(s.mwh.mean,1),s.n_doubled+' of '+s.n+' runs affected']);
  });
  grp('GSM8K baselines (5,276 answers per evaluation)');
  var KN={gated:'Accuracy-gated 0.4',lagr:'Target-length controller'};
  D.G.bl.forEach(function(run){
    var tr=el('tr',null,tb), td=el('td',{'class':'l'},tr), o=run.sum.overall;
    el('span',{'class':'chip cv-'+run.kind},td); td.appendChild(document.createTextNode(KN[run.kind]));
    el('td',{'class':'l'},tr,run.run);
    cells(tr,[fmt(o.acc,2),fmt(run.adj,2),fmt(o.tok,0),fmt(run.en.aps,1),fmt(run.en.mwh,1),fmt(run.doubled,0)+' of '+fmt(run.wrong,0)]);
  });
  D.G.running.forEach(function(run){
    var tr=el('tr',null,tb), td=el('td',{'class':'l'},tr);
    el('span',{'class':'chip cv-'+run.kind},td); td.appendChild(document.createTextNode(KN[run.kind]));
    el('td',{'class':'l'},tr,run.run); el('td',{colspan:'6',style:'text-align:center;font-style:italic'},tr,'still running: no evaluation yet');
  });

  /* controller history */
  var CR=D.bl.gated.concat(D.bl.lagr, D.G.bl), runSel=$('ct-run'), metSel=$('ct-met'), play=$('ct-play'), rng=$('ct-step'), out=$('ct-out'), info=$('ct-info');
  CR.forEach(function(r,i){ el('option',{value:i},runSel,r.run+' ('+KN[r.kind]+(r.task==='gsm8k'?', GSM8K':', cricket')+')'); });
  runSel.value='3';
  var CM2={ '3':{label:'Length coefficient after the update',name:'Coefficient',d:3,unit:''},
            '1':{label:'Accuracy of the step’s 512 answers (%)',name:'Step accuracy',d:2,unit:'%'},
            '2':{label:'Mean tokens of correct answers (log scale)',name:'Mean tokens of correct answers',d:0,unit:' tokens'} };
  var step=60, timer=null, cfg=D.ctrlCfg;
  function draw(){
    var k=+metSel.value, M=CM2[metSel.value], sel=CR[+runSel.value];
    var f=frame($('ch-ctrl'),'Line chart of '+M.name+' per training step for the baseline runs, shown up to step '+step,0.48,300,420);
    var m={l:62,r:18,t:16,b:46}, x=lin(1,60,m.l,f.w-m.r), y, tk, fm, ref=null;
    if(k===3){ var mx=0; CR.forEach(function(r){ r.ctrl.forEach(function(p){ if(p[3]>mx) mx=p[3]; }); }); mx=niceMax(mx); y=lin(0,mx,f.h-m.b,m.t); tk=ticks(mx,5); fm=function(v){return fmt(v,1);};
      ref=[cfg.gateCoef,'gated value '+cfg.gateCoef]; }
    else if(k===1){ y=lin(60,100,f.h-m.b,m.t); tk=[60,70,80,90,100]; fm=function(v){return v+'%';}; ref=[cfg.gateAcc,'gate threshold '+cfg.gateAcc+'%']; }
    else { y=logs(40,3000,f.h-m.b,m.t); tk=[50,100,200,500,1000,2000]; fm=function(v){return fmt(v,0);}; ref=[cfg.target,'target '+cfg.target+' tokens']; }
    yAxis(f,m,y,tk,fm,M.label);
    xAxis(f,m,x,[1,10,20,30,40,50,60],function(v){return v;},'Training step');
    S('line',{x1:m.l,x2:f.w-m.r,y1:y(ref[0]),y2:y(ref[0]),'class':'grid','stroke-dasharray':'6 4',style:'stroke:var(--axis)'},f.svg);
    S('text',{x:f.w-m.r-4,y:y(ref[0])-6,'text-anchor':'end','class':'axl'},f.svg,ref[1]);
    CR.forEach(function(r){
      var d='', on=r===sel;
      r.ctrl.forEach(function(p,i){ if(p[0]>step) return; d+=(d?'L':'M')+x(p[0]).toFixed(1)+','+y(Math.max(k===1?60:(k===2?40:0),p[k])).toFixed(1); });
      var pa=S('path',{d:d,'class':'line strokec cv-'+r.kind,'stroke-width':on?3:1.6},f.svg); if(!on) pa.setAttribute('opacity','0.35');
    });
    var p=sel.ctrl[step-1];
    S('circle',{cx:x(step),cy:y(Math.max(k===1?60:(k===2?40:0),p[k])),r:5.5,'class':'ring fillc cv-'+sel.kind},f.svg);
    S('line',{x1:x(step),x2:x(step),y1:m.t,y2:f.h-m.b,'class':'axis','stroke-dasharray':'2 3'},f.svg);
    out.textContent='Step '+step+' of 60';
    info.textContent=sel.run+', step '+step+': coefficient after the update '+fmt(p[3],3)+'; accuracy of the step’s 512 answers '+fmt(p[1],2)+'%; mean tokens of its correct answers '+fmt(p[2],0)+
      '. Teal lines are the accuracy-gated runs, dark lines the target-length runs; one gated run is on GSM8K.';
    var hit=S('rect',{x:m.l,y:m.t,width:f.w-m.l-m.r,height:f.h-m.t-m.b,fill:'transparent',style:'cursor:pointer'},f.svg);
    function at(e){ var bb=f.svg.getBoundingClientRect(); return Math.max(1,Math.min(60,Math.round(x.inv((e.clientX-bb.left)*f.w/bb.width)))); }
    hit.addEventListener('pointermove',function(e){ var sv=at(e);
      showTip(tipRows('Step '+sv+': '+M.name,CR.map(function(r){ return [r.run,fmt(r.ctrl[sv-1][k],M.d)+M.unit]; })),e.clientX,e.clientY); });
    hit.addEventListener('pointerleave',hideTip);
    hit.addEventListener('pointerdown',function(e){ stop(); step=at(e); rng.value=step; draw(); });
  }
  function stop(){ if(timer) clearInterval(timer); timer=null; play.textContent='Play'; play.setAttribute('aria-pressed','false'); }
  play.addEventListener('click',function(){
    if(timer){ stop(); return; }
    if(step>=60) step=1;
    play.textContent='Pause'; play.setAttribute('aria-pressed','true'); rng.value=step; draw();
    timer=setInterval(function(){ if(step>=60){ stop(); return; } step+=1; rng.value=step; draw(); },RM?600:170);
  });
  rng.addEventListener('input',function(){ stop(); step=+rng.value; draw(); });
  runSel.addEventListener('change',draw); metSel.addEventListener('change',draw);
  redraws.push(draw);
})();

/* ---------- answer repetition ---------- */
(function(){
  var every=D.ck.concat(D.bl.gated, D.bl.lagr, D.G.ev, D.G.bl, D.G.ctl), host=$('rp-bars');
  var aff=every.filter(function(r){ return r.doubled>=5; }), mx=0;
  aff.forEach(function(r){ if(r.wrong/r.answers>mx) mx=r.wrong/r.answers; });
  aff.sort(function(a,b){ return b.doubled/b.answers-a.doubled/a.answers; });
  aff.forEach(function(r){
    var row=el('div',{'class':'rprow'},host); el('div',{'class':'nm'},row,r.run);
    var st=el('div',{'class':'stack',role:'img'},row), a=el('i',{'class':'cv-dbl'},st), b=el('i',{'class':'cv-oth'},st);
    var tx=fmt(r.doubled,0)+' doubled of '+fmt(r.wrong,0)+' wrong, out of '+fmt(r.answers,0)+' answers ('+fmt(r.wrong/r.answers*100,1)+'% wrong); harness '+fmt(r.sum.overall.acc,2)+'%, estimate '+fmt(r.adj,2)+'%';
    st.setAttribute('aria-label',r.run+': '+tx); el('div',{'class':'tx'},row,tx);
    a.title='Doubled: '+fmt(r.doubled,0); b.title='Other wrong answers: '+fmt(r.wrong-r.doubled,0);
    setTimeout(function(){ a.style.width=(r.doubled/r.answers/mx*100)+'%'; b.style.width=((r.wrong-r.doubled)/r.answers/mx*100)+'%'; },30);
  });
  $('rp-zero').textContent='Bar length is the share of the run’s answers that are wrong; the longest bar is '+fmt(mx*100,1)+'%. The other '+D.rep.n_clean+' of '+D.rep.n_adapters+
    ' evaluated adapters have no doubled answers, and neither has the base model. Counts for the 18 original runs were checked separately; the rest are in the data file.';
  var items=$('rp-flow').querySelectorAll('li'), play=$('rp-play'), on=-1, timer=null;
  function tick(){ if(on>=0) items[on].classList.remove('on'); on=(on+1)%items.length; items[on].classList.add('on'); }
  function setPlaying(v){
    play.textContent=v?'Pause':'Play'; play.setAttribute('aria-pressed',v?'true':'false');
    if(v){ tick(); timer=setInterval(tick,RM?2600:1700); } else { clearInterval(timer); timer=null; }
  }
  play.addEventListener('click',function(){ setPlaying(!timer); });
  if(RM){ tick(); } else setPlaying(true);
})();

/* ---------- draw + resize ---------- */
function drawAll(){ drawScatter(); drawType(); drawEnergy(); drawGScatter(); drawGEnergy(); drawBScatter(); redraws.forEach(function(fn){ fn(); }); }
drawAll(); drawArch();
if('IntersectionObserver' in window && !RM){
  /* animate the architecture bars from zero when the section first scrolls into view */
  var archHost=$('ch-arch'), archBars=archHost.querySelectorAll('.bar');
  archBars.forEach(function(b){ b.style.transition='none'; b.style.width='0'; });
  var io=new IntersectionObserver(function(es){
    if(es[0].isIntersecting){ archBars.forEach(function(b){ b.style.transition=''; }); drawArch(); io.disconnect(); }
  },{threshold:0.25});
  io.observe(archHost);
}
var lastW=window.innerWidth, timer=null;
window.addEventListener('resize',function(){
  if(window.innerWidth===lastW) return; lastW=window.innerWidth;
  clearTimeout(timer); timer=setTimeout(drawAll,120);
});
})();
</script>
</body>
</html>
"""


import editorial_section  # noqa: E402


def main():
    D = build_data()
    keys = tokens_for(D)
    # The page gets one copy of the heavy per-step and per-minute data, keyed by run name under
    # "tel"; every run list is slimmed and the page re-attaches st / gpu / gs when it loads.
    every = D["ck"] + D["bl"]["gated"] + D["bl"]["lagr"] + D["G"]["ev"] + D["G"]["bl"] + D["G"]["ctl"]

    def slim(r):
        return {k_: v for k_, v in r.items() if k_ not in ("st", "gpu", "gs")}

    def slims(rs):
        return [slim(r) for r in rs]

    P = dict(D, tel={r["run"]: {"st": r["st"], "gpu": r["gpu"], "gs": r["gs"]} for r in every},
             sweep=slims(D["sweep"]), ck=slims(D["ck"]), bl={k_: slims(v) for k_, v in D["bl"].items()},
             G=dict(D["G"], runs=slims(D["G"]["runs"]), ev=slims(D["G"]["ev"]), bl=slims(D["G"]["bl"]), ctl=slims(D["G"]["ctl"])))
    payload = json.dumps(P, separators=(",", ":"), ensure_ascii=True).replace("</", "<\\/")

    def sub(m):
        k = m.group(1)
        if k == "DATA":
            return payload
        if k.startswith("ED_"):   # control results of 2026-11-30, built from paper/editorial/results
            return ED[k]
        if k not in keys:
            raise KeyError(f"template token @@{k}@@ has no value")
        return keys[k]

    ED = editorial_section.parts()
    html = re.sub(r"@@(\w+)@@", sub, TEMPLATE)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(html)

    print(f"wrote {OUT} ({len(html.encode('utf-8')):,} bytes)")
    print("coef  acc% (min-max)            tokens (min-max)      answers/s  power W  mWh/correct  train GPU-h/run")
    for c in COEFS:
        s = D["coef"][c]
        print(f"{c:>4}  {s['acc']['mean']:6.2f} ({s['acc']['min']:.2f}-{s['acc']['max']:.2f})   "
              f"{s['tok']['mean']:7.1f} ({s['tok']['min']:.0f}-{s['tok']['max']:.0f})   "
              f"{s['aps']['mean']:8.2f}  {s['power']['mean']:7.1f}  {s['mwh']['mean']:10.2f}  {s['train_gpuh']['mean']:8.1f}")
    b = D["base"]
    print(f"base  {b['acc']:6.2f}  tokens {b['tok']:.1f}  cut-off {b['trunc']:.2f}%  "
          f"answers/s {b['en']['aps']:.2f}  power {b['en']['power']:.1f} W  mWh/correct {b['en']['mwh']:.2f}")
    print("phase seconds per step, steps 2-60 (share of step) | steps 51-60")
    for c in COEFS:
        a, l = D["phase"][c]["all"], D["phase"][c]["late"]
        print(f"{c:>4}  total {a['total']:.1f}s  gen {a['gen']:.1f} ({a['gen']/a['total']*100:.0f}%)  refit {a['refit']:.1f} ({a['refit']/a['total']*100:.0f}%)  "
              f"logp {a['logp']:.1f}  train {a['train']:.1f} ({a['train']/a['total']*100:.0f}%)  misc {a['misc']:.1f} | "
              f"late total {l['total']:.1f}s  gen {l['gen']:.1f} ({l['gen']/l['total']*100:.0f}%)  refit {l['refit']:.1f} ({l['refit']/l['total']*100:.0f}%)  train {l['train']:.1f}")
    print("GPU telemetry per run, mean of seeds: util% (loaded) | mem GiB loaded | peak GiB (% of capacity) | W per GPU | kWh per run (min-max) | max temp | engine busy% early->late")
    for c in COEFS:
        g, e = D["gcoef"][c], D["eng"][c]
        print(f"{c:>4}  {g['util']:.1f} ({g['util_loaded']:.1f}) | {g['mem_loaded']/1024:.1f} | {g['peak']/1024:.1f} ({g['peak']/D['memMiB']*100:.1f}%) | "
              f"{g['power']:.0f} | {g['kwh']:.2f} ({g['kwh_min']:.2f}-{g['kwh_max']:.2f}) | {g['tmax']:.0f} C | {e['early']['busy']:.0f}->{e['late']['busy']:.0f}")
    print("GPU telemetry per run: jobs | minutes | W per GPU | kW (16 GPUs) | kWh | util % (once loaded) | mem GiB once loaded | peak GiB (% of capacity)")
    for r in D["ck"] + D["bl"]["gated"] + D["bl"]["lagr"] + D["G"]["ev"] + D["G"]["bl"]:
        g = r["gs"]
        print(f"  {r['run']:14s} {','.join(str(j) for j in r['jobs']):14s} | {g['minutes']:4d} | {g['power']:6.1f} | {g['power']*16/1000:5.2f} | {g['kwh']:6.2f} | "
              f"{g['util']:5.1f} ({g['util_loaded']:5.1f}) | {g['mem_loaded']/1024:6.1f} | {g['peak']/1024:6.1f} ({g['peak']/D['memMiB']*100:.1f}%)")
    print(f"power before anything is loaded: cricket {D['emptyPower']:.0f} W, GSM8K {D['G']['emptyPower']:.0f} W per GPU")
    print("telemetry per setting: runs | job min | W per GPU | util % | mem GiB loaded | kWh per run (min-max) | step s (2-60) | step s (51-60) | engine busy % late")
    for q in D["tset"]:
        g = q["g"]
        print(f"  {q['task']:8s} {q['set']:6s} {q['n']} | {g['minutes']:6.1f} | {g['power']:6.1f} | {g['util']:5.1f} | {g['mem_loaded']/1024:6.1f} | "
              f"{g['kwh']:6.2f} ({g['kwh_min']:.2f}-{g['kwh_max']:.2f}) | {q['phase']['all']['total']:6.1f} | {q['phase']['late']['total']:6.1f} | {q['eng']['late']['busy']:.0f}")
    al = D["ck"] + D["bl"]["gated"] + D["bl"]["lagr"] + D["G"]["ev"] + D["G"]["bl"]
    for name, rs in (("cricket", [r for r in al if r["task"] == "cricket"]), ("gsm8k", [r for r in al if r["task"] == "gsm8k"]), ("all", al)):
        print(f"  totals {name}: {len(rs)} runs, {sum(r['gs']['minutes'] for r in rs)} job min, "
              f"{sum(r['gs']['minutes'] for r in rs) * 16 / 60:.1f} GPU-h (GPU log), {sum(r['gs']['kwh'] for r in rs):.1f} kWh")
    print("  short jobs with no training steps:", D["telsum"]["nostep"])
    t = D["totals"]
    print(f"training: {t['n_train_jobs']} jobs ({t['n_timeout']} TIMEOUT), {t['train_node_h']:.2f} node-h, {t['train_gpu_h']:.2f} GPU-h")
    print(f"evaluation: {t['n_eval_jobs']} jobs, {t['eval_node_h']:.2f} node-h = {t['eval_gpu_h']:.2f} GPU-h (1 GPU serving)")
    G = D["G"]
    gb = G["base"]
    print("GSM8K  acc% (seeds)  tokens (seeds)  answers/s  power W  mWh/correct | gain pts  token reduction %  energy factor")
    print(f"  base  {gb['sum']['overall']['acc']:.2f}  {gb['sum']['overall']['tok']:.1f}  cut-off {gb['sum']['overall']['trunc']:.2f}%  "
          f"{gb['en']['aps']:.2f}  {gb['en']['power']:.0f}  {gb['en']['mwh']:.2f}")
    for c in G["coefs"]:
        st, cm = G["coef"][c], G["cmp"]["gsm8k"][c]
        rs = [r for r in G["ev"] if r["c"] == c]
        accs = ", ".join("%.2f" % r["sum"]["overall"]["acc"] for r in rs)
        toks = ", ".join("%.0f" % r["sum"]["overall"]["tok"] for r in rs)
        mwhs = ", ".join("%.2f" % r["en"]["mwh"] for r in rs)
        cuts = ", ".join("%.2f" % r["sum"]["overall"]["trunc"] for r in rs)
        print(f"  {c:>4}  {st['acc']['mean']:.2f} ({accs})  {st['tok']['mean']:.1f} ({toks})  {st['aps']['mean']:.2f}  {st['power']['mean']:.0f}  "
              f"{st['mwh']['mean']:.2f} ({mwhs}) | {cm['gain']:+.2f}  {cm['tokred']:.1f}  {cm['efac']:.2f}x  cut-off {cuts}%")
    print("cricket gain pts / token reduction % / energy factor:",
          "; ".join(f"c={c}: +{v['gain']:.2f} / {v['tokred']:.1f} / {v['efac']:.2f}x" for c, v in G["cmp"]["cricket"].items()))
    gt = G["totals"]
    print(f"GSM8K training: {gt['n_train_jobs']} jobs ({gt['n_timeout']} TIMEOUT), {gt['train_node_h']:.2f} node-h, {gt['train_gpu_h']:.2f} GPU-h; "
          f"evaluation: {gt['n_eval_jobs']} jobs, {gt['eval_gpu_h']:.2f} GPU-h; other: {gt['n_other_jobs']} job, {gt['other_node_h']*60:.1f} node-min; "
          f"training jobs not in a training log: {gt['unattributed_train_jobs']}")
    def st(x, d=2):
        return f"{x['mean']:.{d}f} ({x['min']:.{d}f}-{x['max']:.{d}f})"
    print("WITH EXTRA SEEDS  n | harness acc% | if doubled counted (estimate) | tokens | answers/s | mWh/correct")
    for c in COEFS:
        q = D["coef"][c]
        print(f"  cricket c={c:>3}  {q['n']} | {st(q['acc'])} | {st(q['adj'])} | {st(q['tok'], 1)} | {st(q['aps'])} | {st(q['mwh'])}")
    for c in G["coefs"]:
        q = G["coef"][c]
        print(f"  gsm8k   c={c:>3}  {q['n']} | {st(q['acc'])} | {st(q['adj'])} | {st(q['tok'], 1)} | {st(q['aps'])} | {st(q['mwh'])} | "
              f"clean runs {q['clean']['n']}: {st(q['clean']['acc'])}")
    for key in ("fixed01", "fixed04", "gated", "lagr"):
        q = D["blstat"][key]
        print(f"  baseline cmp {key:8s} {q['n']} | {st(q['acc'])} | {st(q['adj'])} | {st(q['tok'], 1)} | {st(q['aps'])} | {st(q['mwh'])}")
    for r in G["bl"]:
        print(f"  {r['run']}: {r['sum']['overall']['acc']:.2f}%  {r['sum']['overall']['tok']:.1f} tokens  {r['en']['mwh']:.2f} mWh/correct  doubled {r['doubled']}")
    print("  still running:", ", ".join(r["run"] for r in G["running"]))
    print("  doubled answers:", "; ".join(f"{r['run']} {r['doubled']} of {r['wrong']} wrong (harness {r['sum']['overall']['acc']:.2f}%, estimate {r['adj']:.2f}%)"
                                         for r in D["ck"] + D["bl"]["gated"] + D["bl"]["lagr"] + G["ev"] + G["bl"] if r["doubled"]),
          f"| {D['rep']['n_clean']} of {D['rep']['n_adapters']} adapters: none")
    mt = D["moreTotals"]
    print(f"extra seeds and baselines: training {mt['n_train_jobs']} jobs ({mt['n_timeout']} TIMEOUT, {mt['n_active']} running/pending), "
          f"{mt['train_node_h']:.2f} node-h, {mt['train_gpu_h']:.2f} GPU-h; evaluation {mt['n_eval_jobs']} jobs, {mt['eval_gpu_h']:.2f} GPU-h; "
          f"other: {mt['n_smoke']} smoke tests {mt['smoke_node_h']:.2f} node-h, {mt['n_probe']} raw-text probes {mt['probe_node_h']:.2f} node-h")
    print(f"all: training {t['train_gpu_h'] + gt['train_gpu_h'] + mt['train_gpu_h']:.2f} GPU-h "
          f"({t['train_node_h'] + gt['train_node_h'] + mt['train_node_h']:.2f} node-h), evaluation {t['eval_gpu_h'] + gt['eval_gpu_h'] + mt['eval_gpu_h']:.2f} GPU-h")
    print(f"first two batches: training {t['train_gpu_h'] + gt['train_gpu_h']:.2f} GPU-h, evaluation {t['eval_gpu_h'] + gt['eval_gpu_h']:.2f} GPU-h")


if __name__ == "__main__":
    main()
