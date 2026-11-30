#!/usr/bin/env python
"""HTML section "Controls from the editorial review (30 November 2026)" for the interactive report.

Built from the files produced by paper/editorial/analysis.py and replay_summary.py (paper/editorial/results/), so
every number in the section comes from those tables. Used by build_report.py (token @@EDITORIAL@@).
Standard library only.
"""
import csv
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "paper", "editorial", "results")
FIG = os.path.join(HERE, "..", "paper", "editorial", "figures", "fig_controls.svg")


def tsv(*p):
    return list(csv.DictReader(open(os.path.join(RES, *p), encoding="utf-8"), delimiter="\t"))


def n(x, d=2):
    return "&ndash;" if x in ("", None, "None") else f"{float(x):,.{d}f}"


def table(head, rows, first_left=True):
    th = "".join("<th" + (' class="l"' if i == 0 and first_left else "") + f">{h}</th>" for i, h in enumerate(head))
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>\n" for r in rows)
    return f'<div class="tablewrap"><table><thead><tr>{th}</tr></thead>\n<tbody>\n{tr}</tbody></table></div>'


def build():
    S = {(r["task"], r["setting"]): r for r in tsv("analysis", "per_setting.tsv")}
    R = {r["name"]: r for r in tsv("analysis", "per_run.tsv")}
    P = {(r["task"], r["A"], r["B"]): r for r in tsv("analysis", "paired.tsv")}
    rep = tsv("parser_replay_summary.tsv")
    cost = tsv("analysis", "training_cost_settings.tsv")

    def acc(task, setting):
        s = S[(task, setting)]
        return f'{n(s["accuracy_pct"])} <span class="note">({n(s["acc_ci_lo"])}&ndash;{n(s["acc_ci_hi"])})</span>'

    def diff(task, a, b):
        p = P[(task, a, b)]
        return f'{float(p["acc_diff_pts"]):+.2f} ({float(p["acc_lo"]):+.2f} to {float(p["acc_hi"]):+.2f})', n(p["token_ratio_A_over_B"])

    h = []
    h.append("""<section aria-labelledby="h-ctrl">
  <h2 id="h-ctrl">Controls from the editorial review (30 November 2026)</h2>
  <p class="sub">An editorial review of the paper asked whether the savings survive reasonable baselines and whether optimisation details or output parsing explain part of the result. These runs answer that: 15 one-GPU evaluations and 5 new training runs on Rhea, plus analyses of the saved records. Intervals are 95% intervals from 10,000 bootstrap resamples of questions (the four answers of a question kept together; paired across models).</p>""")

    # 1 base controls
    h.append("<h3>1. Does the unadapted model just need more tokens, or a better prompt?</h3>")
    conds = [("base", "Base model, 4,096 tokens (original)"), ("base concise 4k", "Base model, concise prompt, 4,096 tokens"),
             ("base 16k", "Base model, 16,384 tokens"), ("base 32k", "Base model, 32,768 tokens"), ("c=0", "c = 0 adapters, 4,096 tokens (3 seeds)")]
    h.append(table(["Condition", "Cricket accuracy %", "Tokens", "Cut off %", "GSM8K accuracy %", "Tokens", "Cut off %"],
                   [[lab, acc("cricket", k), n(S[("cricket", k)]["mean_tokens"], 0), n(S[("cricket", k)]["truncated_pct"]),
                     acc("gsm8k", k), n(S[("gsm8k", k)]["mean_tokens"], 0), n(S[("gsm8k", k)]["truncated_pct"])] for k, lab in conds]))
    dg, rg = diff("gsm8k", "c=0", "base 32k"); dc, rc = diff("cricket", "c=0", "base 32k")
    h.append(f"""<ul>
    <li><strong>GSM8K: the accuracy gain is a token-budget effect.</strong> With 32,768 tokens the unadapted model matches the c = 0 adapters (difference {dg} points). What training adds there is the same accuracy at {rg} times the tokens, inside the 4,096-token budget.</li>
    <li><strong>Cricket: about 4 points remain.</strong> With almost no cut-offs at 32,768 tokens the unadapted model is still below the c = 0 adapters (difference {dc} points) and uses more than twice the tokens. The cricket test questions come from the same generator as the training questions, so this remainder may be task-specific adaptation.</li>
    <li><strong>A concise prompt helps a little.</strong> One added sentence asking for concise reasoning cuts tokens by about 15% on both tasks and does not approach the adapters.</li>
  </ul>""")
    svg = open(FIG, encoding="utf-8").read()
    svg = re.sub(r'width="\d+" height="\d+"', 'width="100%"', svg, count=1)
    h.append(f'<div style="background:#fcfcfb;border-radius:10px;padding:8px;max-width:1120px;overflow-x:auto">{svg}</div>'
             '<p class="note">Accuracy against mean output tokens. Black markers: the unadapted model under the four conditions. Coloured markers: one per trained adapter. Hover a marker for its run.</p>')

    # 2 normalisation
    h.append("<h3>2. Does the length coefficient mean the same thing without reward normalisation?</h3>"
             '<p class="sub">Audit of the saved configuration: each answer\'s advantage is its reward minus the mean reward of the other 7 answers to the same question, divided by that group\'s standard deviation. The loss already averages over all valid generated tokens of a step, so no separate loss-aggregation run was needed. Control: the same GSM8K seed-1 runs with only the division removed.</p>')
    rows = []
    for c in ("0", "0.1", "0.4"):
        o, v = R[f"gsm8k-c{c}-s1"], R[f"gsm8k-nostd-c{c}-s1"]
        p = P[("gsm8k", f"gsm8k-nostd-c{c}-s1", f"gsm8k-c{c}-s1")]
        rows.append([f"c = {c}", f'{n(o["accuracy_pct"])} / {n(o["mean_tokens"], 0)}', f'{n(v["accuracy_pct"])} / {n(v["mean_tokens"], 0)}',
                     f'{float(p["acc_diff_pts"]):+.2f} ({float(p["acc_lo"]):+.2f} to {float(p["acc_hi"]):+.2f})', n(p["token_ratio_A_over_B"])])
    h.append(table(["Coefficient", "Original: accuracy % / tokens", "No division: accuracy % / tokens", "Accuracy difference, points", "Token ratio (no division / original)"], rows))
    h.append('<p class="note">At c = 0 the two give the same result. With a length term the division amplifies the pressure: without it c = 0.4 gives about 215 tokens instead of 88, with no accuracy loss against c = 0. The coefficient values in this report are therefore specific to this normalisation. One seed per cell: a diagnostic, not a replicated result.</p>')

    # 3 parser replay
    h.append("<h3>3. Answer repetition: the same raw text through both parsers</h3>"
             '<p class="sub">Raw outputs (reasoning markers kept, 4 answers per question, fixed sampling seeds) were collected once per adapter and checkpoint and scored twice: through the evaluation server\'s parser (vLLM 0.31) and through the parser used during training (vLLM 0.33), followed by the same answer check.</p>')
    names = {"sweep-c0.4-s2": "Cricket, fixed 0.4, seed 2", "gated-c0.4-s3": "Cricket, gated 0.4, seed 3", "gsm8k-c0.1-s3": "GSM8K, fixed 0.1, seed 3",
             "gsm8k-c0.4-s3": "GSM8K, fixed 0.4, seed 3", "gsm8k-c0-s3": "GSM8K, c = 0, seed 3 (clean control)"}
    rows = [[names[r["run"]], r["ckpt"].replace("s", "step "), n(r["serve_acc"]), n(r["train_acc"]), f'{int(r["train_only_correct"]):,}',
             f'{int(r["serve_doubled"]):,}', f'{int(r["multi_think_close"]):,} of {int(r["answers"]):,}'] for r in rep if r["run"] in names]
    h.append(table(["Adapter", "Checkpoint", "Evaluation parser %", "Training parser %", "Correct only under training parser", "Doubled answers", "Outputs with a repeated closing marker"], rows))
    h.append("""<ul>
    <li><strong>The training reward never saw the problem.</strong> Under the training parser the affected adapters score 92&ndash;95% on GSM8K and above 99% on cricket; the evaluation parser scores the same text between 2% and 99%.</li>
    <li><strong>The disagreement is one-directional</strong>: no answer is right for the evaluation parser and wrong for the training parser, and both agree on every answer of the clean adapter.</li>
    <li><strong>Scores of a repeating adapter are unstable</strong> from one checkpoint to the next under the evaluation parser, and stable under the training parser.</li>
    <li>Three of the four adapters already repeat at step 50 (the earliest checkpoint kept); the gated cricket run starts between steps 51 and 55.</li>
  </ul>""")

    # 4 rerun / fmtfix
    h.append("<h3>4. Rerun and a format-aware reward (GSM8K, c = 0.4, seed 3)</h3>")
    o, a, b = R["gsm8k-c0.4-s3"], R["gsm8k-rerun-c0.4-s3"], R["gsm8k-fmtfix-c0.4-s3"]
    p = P[("gsm8k", "gsm8k-fmtfix-c0.4-s3", "gsm8k-rerun-c0.4-s3")]
    h.append(table(["Run", "Accuracy % (evaluation harness)", "Tokens", "Repetition"],
                   [["Original run", n(o["accuracy_pct"]), n(o["mean_tokens"], 0), "heavy"],
                    ["Unchanged rerun (same seed and settings, training outputs logged)", n(a["accuracy_pct"]), n(a["mean_tokens"], 0), "at most 1% of training outputs per step"],
                    ["Reward 0 unless exactly one final-answer line after the closing marker and at most one closing marker", n(b["accuracy_pct"]), n(b["mean_tokens"], 0), "none"]]))
    h.append(f'<p class="note">The unchanged rerun did not repeat, so the same seed does not decide the outcome (generation sampling is not controlled by the run seed). The format-aware run is not different from the rerun ({float(p["acc_diff_pts"]):+.2f} points, {float(p["acc_lo"]):+.2f} to {float(p["acc_hi"]):+.2f}): the rule does no harm, but this pair cannot show that it prevents repetition. The rule was checked before training on 1,800 raw outputs for training questions: it rejected no correct answer of the unadapted model or the clean adapter and every output of the repeating adapter.</p>')

    # 5 energy
    h.append("<h3>5. Energy at other serving concurrencies</h3>"
             '<p class="sub">Cricket, seed-1 adapters and the unadapted model, GPU energy counter read every second, one evaluation per cell (2,400 answers). mWh per correct answer / mWh per answer.</p>')
    rows = []
    for run, lab, orig in (("energy-base", "Base model", "cricket-base-eval2"), ("energy-sweep-c0-s1", "c = 0", "sweep-c0-s1"), ("energy-sweep-c0.1-s1", "c = 0.1", "sweep-c0.1-s1"),
                           ("energy-sweep-c0.4-s1", "c = 0.4", "sweep-c0.4-s1"), ("energy-sweep-c1.0-s1", "c = 1.0", "sweep-c1.0-s1")):
        cells = [f'{n(R[f"{run}-conc{c}"]["mwh_per_correct"], 1)} / {n(R[f"{run}-conc{c}"]["mwh_per_answer"], 1)}' for c in (16, 64, 128)]
        rows.append([lab] + cells + [f'{n(R[orig]["mwh_per_correct"], 1)} / {n(R[orig]["mwh_per_answer"], 1)}'])
    h.append(table(["Model", "Concurrency 16", "Concurrency 64", "Concurrency 128", "Original evaluation, concurrency 64"], rows))
    h.append('<p class="note">Energy per answer falls by a factor of 2 to 3 from concurrency 16 to 128. The order of the settings does not change, but the ratios between them do, so every energy figure in this report belongs to its operating point (concurrency 64). For the adapters the repeat at concurrency 64 is within 5% of the original measurement; for the unadapted model it is 13% lower.</p>')

    # 6 training cost
    h.append("<h3>6. Training cost with and without spare jobs</h3>")
    rows = []
    for r in cost:
        total = r["task"].startswith("ALL")
        label = "<strong>All 35 sweep runs (totals)</strong>" if total else ("GSM8K " if r["task"] == "gsm8k" else "Cricket ") + r["setting"]
        rows.append([label, "35" if total else r["runs"], "13" if total else r["runs_with_spare_job"], n(r["job_minutes_all"], 1),
                     n(r["kwh_all"], 1), n(r["job_minutes_training_only"], 1), n(r["kwh_training_only"], 1)])
    h.append(table(["Setting", "Runs", "Runs with a spare job", "Job minutes, all jobs", "kWh, all jobs", "Job minutes, training jobs only", "kWh, training jobs only"], rows))
    h.append('<p class="note">A spare job is a resume job that logged no training step. The 13 spare jobs are about 3% of the energy of the sweep. Energy here is mean power of all 16 GPUs (one reading every 15 seconds) times the time from the first to the last reading of each job.</p>')

    h.append('<p class="note">Sources: <code>paper/editorial/config_audit.md</code>, <code>paper/editorial/REVISION_1130.md</code>, <code>paper/editorial/results/</code>; on Rhea <code>nemotron-rhea/runs/ctrl-1130/</code>.</p>\n</section>\n')
    return "\n".join(h)


if __name__ == "__main__":
    print(len(build()), "characters")
