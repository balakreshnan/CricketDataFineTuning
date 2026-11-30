# Collector for data/*_raw.txt: evaluation summaries, per-step training lines and Slurm jobs of the runs in $RUNS.
# Run on Rhea through the bridge:  RUNS="..." SINCE=2026-11-30T11:00 ; bin/rx -t 240 "RUNS='$RUNS' SINCE=$SINCE; $(cat paper-report/collect_raw.sh)"
L=/lustre/fsw/general_sa/bbalakreshna
export RUNS
echo "###EVAL"
python3 - <<'PY'
import json,os
L="/lustre/fsw/general_sa/bbalakreshna"
def s(x): return str(int(x)) if float(x).is_integer() else str(x)
out={}
for run in os.environ["RUNS"].split():
    d=f"{L}/nemotron-rhea/runs/{run}/gym"; r={}
    f=d+"/tuned_summary.json"
    if not os.path.isfile(f): continue
    sm=json.load(open(f)); r["tuned"]={k:{a:(round(b,5) if isinstance(b,float) else b) for a,b in v.items()} for k,v in sm.items()}
    if os.path.isfile(d+"/energy.json"): r["energy"]=json.load(open(d+"/energy.json"))
    rows=[json.loads(l) for l in open(d+"/tuned.jsonl")]
    bad=[x for x in rows if x["reward"]==0]
    r["doubled"]=sum(1 for x in bad if x.get("pred") is not None and s(x["pred"]) in (s(x["gold"])*2, s(x["gold"])*3))
    r["wrong"]=len(bad); r["answers"]=len(rows)
    p=f"{L}/nemo-rl/runs/{run}/penalty_state.json"
    if os.path.isfile(p): r["controller"]=json.load(open(p))["history"]
    out[run]=r
print(json.dumps(out,separators=(",",":")))
PY
echo "###TRAIN"
for r in $RUNS; do d=$L/nemo-rl/runs/$r; for f in $d/train-*.log; do grep -a -E "=== Step|Avg Reward|Mean Generation Length|Total step time" $f | tr -d "=•" | awk -v r=$r -v j=$(basename $f .log) '/Step [0-9]/{split($2,a,"/"); s=a[1]} /Avg Reward/{x=$NF} /Mean Generation/{l=$NF} /Total step time/{t=$NF; sub("s","",t); print r","j","s","x","l","t}'; done; done
echo "###JOBS"
sacct -X -S $SINCE -n -P -o jobid,jobname,state,elapsed,nnodes | grep -v CANCELLED
