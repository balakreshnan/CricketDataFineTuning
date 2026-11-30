#!/usr/bin/env python
"""Energy of the control evaluations (paper, editorial comment 2) from the 1-second NVML log of the serving GPU.

usage: ctrl_energy.py <out_dir> <label> [<label> ...]
reads  <out_dir>/timing.tsv ("<label> start|end <epoch>"), <out_dir>/<label>.jsonl (NeMo Gym rollouts),
       <out_dir>/nvml.csv ("epoch,power_mW,energy_mJ" of GPU 0; energy_mJ empty if the counter is unavailable)
writes <out_dir>/ctrl_energy.json and prints one line per label.
Energy over a run window = difference of the cumulative NVML energy counter (falls back to integrating the 1-second
power samples). Reported both per answer and per correct answer, and above the idle power measured with the model
loaded and no requests. Window = gym eval start to end, which includes NeMo Gym start-up, as in the paper.
"""
import json
import sys
from pathlib import Path

out, labels = Path(sys.argv[1]), sys.argv[2:]
win = {}
for line in open(out / "timing.tsv"):
    t, what, ep = line.split()
    win.setdefault(t, {})[what] = float(ep)
S = []                                           # (epoch, W, J or None)
for line in open(out / "nvml.csv"):
    c = line.strip().split(",")
    try:
        S.append((float(c[0]), float(c[1]) / 1000, float(c[2]) / 1000 if len(c) > 2 and c[2] else None))
    except (ValueError, IndexError):
        pass
S.sort()
busy = [(w["start"], w["end"]) for w in win.values() if "start" in w and "end" in w]
first_busy = min(a for a, b in busy) if busy else None
# idle: model loaded (after vLLM came up, i.e. the 60 s before the first run), no run active
idle = [p for ep, p, _ in S if first_busy and first_busy - 60 <= ep < first_busy - 2]
idle_w = sum(idle) / len(idle) if idle else None


def energy(a, b):
    pts = [x for x in S if a <= x[0] <= b]
    if len(pts) < 2:
        return None, None
    if pts[0][2] is not None and pts[-1][2] is not None:
        j, how = pts[-1][2] - pts[0][2], "nvml_counter"
        j *= (b - a) / (pts[-1][0] - pts[0][0])            # scale to the exact window
    else:
        j = sum((t2 - t1) * (p1 + p2) / 2 for (t1, p1, _), (t2, p2, _) in zip(pts, pts[1:])); how = "power_integral_1s"
        j *= (b - a) / (pts[-1][0] - pts[0][0])
    return j / 3600, how


res = {"idle_power_w": idle_w, "idle_samples": len(idle)}
for lab in labels:
    w = win.get(lab, {})
    if "start" not in w or "end" not in w or not (out / f"{lab}.jsonl").exists():
        print(f"[{lab}] missing timing or rollouts"); continue
    rows = [json.loads(l) for l in open(out / f"{lab}.jsonl", encoding="utf-8") if l.strip()]
    dur = w["end"] - w["start"]
    wh, how = energy(w["start"], w["end"])
    if wh is None:
        print(f"[{lab}] no NVML samples"); continue
    correct = sum(r["reward"] > 0 for r in rows)
    toks = sum(r.get("output_tokens") or 0 for r in rows)
    above = wh - idle_w * dur / 3600 if idle_w else None
    r = {"answers": len(rows), "correct": correct, "accuracy": correct / len(rows), "seconds": dur, "output_tokens": toks,
         "mean_output_tokens": toks / len(rows), "answers_per_s": len(rows) / dur, "avg_power_w": wh * 3600 / dur,
         "energy_wh": wh, "energy_method": how, "mwh_per_answer": wh * 1000 / len(rows),
         "mwh_per_correct": wh * 1000 / max(correct, 1), "energy_above_idle_wh": above,
         "mwh_per_correct_above_idle": above * 1000 / max(correct, 1) if above is not None else None}
    res[lab] = r
    print(f"[{lab}] {len(rows)} answers, accuracy {r['accuracy'] * 100:.2f}%, {r['mean_output_tokens']:.0f} tokens, "
          f"{dur:.0f} s, {r['answers_per_s']:.2f} answers/s, {r['avg_power_w']:.0f} W ({how}), "
          f"{r['mwh_per_answer']:.2f} mWh/answer, {r['mwh_per_correct']:.2f} mWh/correct"
          + (f", {r['mwh_per_correct_above_idle']:.2f} above idle" if above is not None else ""), flush=True)
(out / "ctrl_energy.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(f"idle power (model loaded, no requests): {idle_w and round(idle_w)} W from {len(idle)} samples")
