# Collector for data/*_extra.txt: per-step phase timings and per-minute GPU telemetry of the runs in $RUNS.
# Run on Rhea through the bridge:  bin/rx -t 240 "RUNS='$RUNS'; $(cat paper-report/collect_extra.sh)"
export RUNS
python3 - <<'PY'
import glob,re,os,collections
R="/lustre/fsw/general_sa/bbalakreshna/nemo-rl/runs"
DIRS=[R+"/"+x for x in os.environ["RUNS"].split()]
keys=["generation","prepare_for_generation/total","prepare_for_generation/transfer_and_update_weights","logprob_inference_prep","policy_training","training_prep","checkpointing","policy_and_reference_logprobs"]
print("###STEPS run,job,step,loss,kl_err,reward,length,total_s,"+",".join(k.replace("/","_") for k in keys)+",max_inflight,mean_active_s,mean_idle_s")
for d in DIRS:
    for f in sorted(glob.glob(d+"/train-*.log")):
        job=os.path.basename(f)[6:-4]; cur=None
        def flush():
            if cur and "total" in cur:
                a=cur.get("act",[]); i=cur.get("idle",[])
                print(",".join(str(x) for x in [os.path.basename(d),job,cur["step"],cur.get("loss",""),cur.get("kl",""),cur.get("rew",""),cur.get("len",""),cur["total"]]+[cur.get(k,"") for k in keys]+[cur.get("maxb",""),round(sum(a)/len(a),2) if a else "",round(sum(i)/len(i),2) if i else ""]))
        for line in open(f,errors="replace"):
            if "pid=" in line: continue
            m=re.search(r"=+ Step (\d+)/\d+ =+",line)
            if m: flush(); cur={"step":int(m.group(1))}; continue
            if cur is None: continue
            s=line.strip()
            m=re.match(r"• Loss: ([-\d.e]+)",s);  cur.__setitem__("loss",m.group(1)) if m else None
            m=re.match(r"• Generation KL Error: ([-\d.e]+)",s); cur.__setitem__("kl",m.group(1)) if m else None
            m=re.match(r"• Avg Reward: ([-\d.e]+)",s); cur.__setitem__("rew",m.group(1)) if m else None
            m=re.match(r"• Mean Generation Length: ([-\d.e]+)",s); cur.__setitem__("len",m.group(1)) if m else None
            m=re.match(r"• Total step time: ([\d.]+)s",s); cur.__setitem__("total",m.group(1)) if m else None
            m=re.match(r"• ([\w/]+): ([\d.]+)s \(",s)
            if m and m.group(1) in keys: cur[m.group(1)]=m.group(2)
            m=re.match(r"- Max value: (\d+)",s); cur.__setitem__("maxb",m.group(1)) if m else None
            m=re.search(r"\(Active: ([\d.]+) s, Idle: ([\d.]+) s\)",s)
            if m: cur.setdefault("act",[]).append(float(m.group(1))); cur.setdefault("idle",[]).append(float(m.group(2)))
        flush()
print("###GPU run,job,minute,avg_util,avg_mem_mib,peak_mem_mib,avg_power_w,avg_temp_c,max_temp_c,samples")
for d in DIRS:
    agg=collections.OrderedDict()
    for f in sorted(glob.glob(d+"/gpulog/*.csv")):
        job=f.rsplit("-",1)[1][:-4]
        for line in open(f,errors="replace"):
            c=[x.strip() for x in line.split(",")]
            if len(c)<7: continue
            try: u,m,p,t=float(c[2]),float(c[3]),float(c[5]),float(c[6])
            except ValueError: continue
            a=agg.setdefault((job,c[0][5:16]),[0,0,0,0,0,0,0])
            a[0]+=u;a[1]+=m;a[2]=max(a[2],m);a[3]+=p;a[4]+=t;a[5]=max(a[5],t);a[6]+=1
    for (job,mi),a in sorted(agg.items()):
        n=a[6]; print(f"{os.path.basename(d)},{job},{mi},{a[0]/n:.1f},{a[1]/n:.0f},{a[2]:.0f},{a[3]/n:.0f},{a[4]/n:.1f},{a[5]:.0f},{n}")
PY
