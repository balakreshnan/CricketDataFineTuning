#!/usr/bin/env python
"""Throughput and energy of a NeMo Gym evaluation run, from its timing file and the GPU log of the serving GPU.

usage: gym_energy.py <out_dir> <tag> [<tag> ...]
reads  <out_dir>/timing.tsv ("<tag> start|end <epoch>"), <out_dir>/<tag>.jsonl, <out_dir>/gpulog/*.csv (GPU 0 serves)
writes <out_dir>/energy.json and prints one line per tag.
Energy = mean power of GPU 0 over the run x duration. "Above idle" subtracts the mean power of GPU 0 while the
model was loaded but no run was active (samples outside every run window with more than 50 GB in use).
"""
import json
import sys
import time
from pathlib import Path

out, tags = Path(sys.argv[1]), sys.argv[2:]
win = {}
for line in open(out / "timing.tsv"):
    t, what, ep = line.split()
    win.setdefault(t, {})[what] = int(ep)          # the last start/end of a tag wins
samples = []                                        # (epoch, power W, memory MiB) of GPU 0
for f in sorted((out / "gpulog").glob("*.csv")):
    for line in open(f):
        c = [x.strip() for x in line.split(",")]
        if len(c) < 7 or c[1] != "0":
            continue
        try:
            ep = time.mktime(time.strptime(c[0][:19], "%Y/%m/%d %H:%M:%S"))
            samples.append((ep, float(c[5]), float(c[3])))
        except ValueError:
            pass
busy = [(w["start"], w["end"]) for w in win.values() if "start" in w and "end" in w]
idle = [p for ep, p, m in samples if m > 50000 and not any(a - 20 <= ep <= b + 20 for a, b in busy)]
idle_w = sum(idle) / len(idle) if idle else None
res = {"idle_power_w": idle_w, "idle_samples": len(idle)}
for tag in tags:
    w = win.get(tag, {})
    if "start" not in w or "end" not in w:
        print(f"[{tag}] no timing"); continue
    rows = [json.loads(l) for l in open(out / f"{tag}.jsonl", encoding="utf-8") if l.strip()]
    dur = w["end"] - w["start"]
    pw = [p for ep, p, m in samples if w["start"] <= ep <= w["end"]]
    if not pw or dur <= 0:
        print(f"[{tag}] no power samples"); continue
    avg = sum(pw) / len(pw)
    toks = sum(r.get("output_tokens") or 0 for r in rows)
    correct = sum(r["reward"] > 0 for r in rows)
    wh = avg * dur / 3600
    r = {"answers": len(rows), "correct": correct, "seconds": dur, "output_tokens": toks,
         "tokens_per_s": toks / dur, "answers_per_s": len(rows) / dur, "avg_power_w": avg, "power_samples": len(pw),
         "energy_wh": wh, "wh_per_answer": wh / len(rows), "wh_per_correct": wh / max(correct, 1),
         "energy_above_idle_wh": (avg - idle_w) * dur / 3600 if idle_w else None}
    res[tag] = r
    print(f"[{tag}] {len(rows)} answers ({correct} correct) in {dur} s (includes NeMo Gym start-up): "
          f"{r['tokens_per_s']:.0f} output tokens/s, {r['answers_per_s']:.2f} answers/s, GPU power {avg:.0f} W, "
          f"{wh:.1f} Wh, {r['wh_per_correct'] * 1000:.1f} mWh per correct answer", flush=True)
(out / "energy.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(f"idle power (model loaded, no requests): {idle_w and round(idle_w)} W from {len(idle)} samples")
