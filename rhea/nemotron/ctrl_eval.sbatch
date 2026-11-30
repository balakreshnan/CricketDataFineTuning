#!/bin/bash
#SBATCH -A general_sa
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -J general_sa-nemotron-rhea.ctrleval
# Control evaluations requested by the paper's editorial review (2026-11-30). Same harness as gym_eval.sbatch
# (vLLM Rubin image on GPU 0, NeMo Gym 0.7.0 cricket_qa environment, temperature 1.0, top-p 0.95), plus:
#   - several runs per job with their own concurrency and output-token limit (RUNS),
#   - a larger vLLM context (MAXLEN) for long-budget runs,
#   - a 1-second NVML log of GPU 0 (cumulative energy counter + power) for energy per answer (ctrl_energy.py),
#   - RAW=1: serve WITHOUT a reasoning parser and collect raw text (raw_dump.py), then rescore the identical
#     generations through both reasoning parsers (parser_rescore.py: nemotron_v3 / vLLM 0.31 and nano_v3 / vLLM 0.33).
# Export: OUT, GYM_WORK (own folder per job), RUNS ("<model>:<concurrency>:<max output tokens> ..."; model = base or a
#   LoRA name), optional LORAS ("name=adapter_dir ..."), EVAL_DATA_DIR (default cricket), REPEATS (4), MAXLEN (16384),
#   MAXSEQS (128), RAW (0).
# Outputs: $OUT/<model>-c<conc>-t<maxtok>.jsonl (+ _summary.json), timing.tsv, nvml.csv, gpulog/, ctrl_energy.json;
#   RAW=1: $OUT/<label>.raw.jsonl and $OUT/<label>.{serve,train}.json(l) parser rescoring.
set -uo pipefail
source "${CODE_DIR:-/home/bbalakreshna/clustercodes}/nemotron/nemotron.env"
export OUT GYM_WORK RUNS LORAS="${LORAS:-}" EVAL_DATA_DIR=${EVAL_DATA_DIR:-$DATA_LOCAL} REPEATS=${REPEATS:-4}
export MAXLEN=${MAXLEN:-16384} MAXSEQS=${MAXSEQS:-128} RAW=${RAW:-0} PORT=8000
NRL_VLLM_PY=$LUSTRE_DIR/nemo-rl/venvs/workers/nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker/bin/python
NANO_V3_PLUGIN=$LUSTRE_DIR/nemo-rl/RL/nemo_rl/models/generation/vllm/reasoning_parsers/nano_v3_reasoning_parser.py
mkdir -p "$OUT/gpulog" "$GYM_WORK"
echo "[$(date +%T)] job $SLURM_JOB_ID on $(hostname -s): control eval; data $EVAL_DATA_DIR; runs: $RUNS; loras: ${LORAS:-none}; raw=$RAW; max-model-len $MAXLEN; out $OUT"

# ---- GPU logs: nvidia-smi every 15 s (as in the paper) and NVML every second on GPU 0 ----
srun --overlap bash -c 'exec nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader,nounits -l 15 > "'"$OUT"'/gpulog/$(hostname -s)-'"$SLURM_JOB_ID"'.csv"' >/dev/null 2>&1 &
GPULOG_PID=$!
srun --overlap --container-image="$VLLM_SQSH" --container-mounts="$LUSTRE_DIR:$LUSTRE_DIR" --no-container-remap-root python3 -c '
import time, sys
import pynvml as N
N.nvmlInit(); h = N.nvmlDeviceGetHandleByIndex(0)
try:
    N.nvmlDeviceGetTotalEnergyConsumption(h); counter = True
except Exception:
    counter = False
print("NVML energy counter available:", counter, file=sys.stderr, flush=True)
with open(sys.argv[1], "a", buffering=1) as f:
    while True:
        e = N.nvmlDeviceGetTotalEnergyConsumption(h) if counter else ""
        f.write(f"{time.time():.3f},{N.nvmlDeviceGetPowerUsage(h)},{e}\n")
        time.sleep(1.0)
' "$OUT/nvml.csv" > "$OUT/nvml-$SLURM_JOB_ID.log" 2>&1 &
NVML_PID=$!

# ---- 1. vLLM ----
mamba="--mamba-backend flashinfer --mamba-ssm-cache-dtype float16 --enable-mamba-cache-stochastic-rounding --mamba-cache-philox-rounds 5"
rp="--reasoning-parser nemotron_v3"; [[ $RAW == 1 ]] && rp=""
lora=""; [[ -n $LORAS ]] && lora="--enable-lora --max-lora-rank 64 --max-loras 4 --lora-modules $LORAS"
srun --overlap --container-image="$VLLM_SQSH" --container-mounts="$LUSTRE_DIR:$LUSTRE_DIR" --no-container-remap-root bash -c '
  export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_HOME='"$HF_HOME"' TRITON_CACHE_DIR=/tmp/triton-$SLURM_JOB_ID VLLM_CACHE_ROOT=/tmp/vllm-$SLURM_JOB_ID
  exec vllm serve '"$MODEL_DIR"' --served-model-name base --host 127.0.0.1 --port '"$PORT"' --api-key dummy \
    --max-model-len '"$MAXLEN"' --max-num-seqs '"$MAXSEQS"' --enable-prefix-caching --async-scheduling \
    '"$mamba $rp $lora"'
' > "$OUT/vllm-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
ok=0
for i in $(seq 1 120); do
  if curl -sf -H "Authorization: Bearer dummy" "http://127.0.0.1:$PORT/v1/models" > "$OUT/models.json" 2>/dev/null; then ok=1; break; fi
  kill -0 $VLLM_PID 2>/dev/null || break
  sleep 10
done
if [[ $ok != 1 ]]; then
  echo "[$(date +%T)] vLLM did not come up; last lines of its log:"; grep -v -i "warn" "$OUT/vllm-$SLURM_JOB_ID.log" | tail -40
  kill $GPULOG_PID $NVML_PID $VLLM_PID 2>/dev/null; exit 1
fi
echo "[$(date +%T)] vLLM is up: $(python3 -c "import json;print([m['id'] for m in json.load(open('$OUT/models.json'))['data']])")"
sleep 60   # idle window with the model loaded, for the idle-power reference

# ---- 2. runs ----
labels=""
for spec in $RUNS; do
  IFS=: read -r model conc maxtok <<< "$spec"
  label=$model-c$conc-t$maxtok; labels="$labels $label"
  if [[ $RAW == 1 ]]; then
    [[ -s $OUT/$label.raw.jsonl ]] && { echo "$label already collected"; continue; }
    echo "[$(date +%T)] raw dump: $label"
    echo "$label start $(date +%s.%N)" >> "$OUT/timing.tsv"
    python3 "$CODE_DIR/nemotron/raw_dump.py" "$CODE_DIR" "$EVAL_DATA_DIR" "http://127.0.0.1:$PORT/v1" "$model" "$OUT/$label.raw.jsonl" "$REPEATS" "$maxtok" "$conc"
    echo "$label end $(date +%s.%N)" >> "$OUT/timing.tsv"
    continue
  fi
  export model conc maxtok label
  srun --overlap --container-image="$IMAGE_SQSH" --container-mounts="$LUSTRE_DIR:$LUSTRE_DIR" --container-mount-home --no-container-remap-root bash -c '
    set -uo pipefail
    source '"$CODE_DIR"'/nemotron/nemotron.env
    export UV_PYTHON_INSTALL_DIR=$LUSTRE_DIR/cache/uv-python UV_CACHE_DIR=$LUSTRE_DIR/cache/uv
    source "$GYM_VENV/bin/activate"
    python '"$CODE_DIR"'/nemotron/gym_prepare.py '"$CODE_DIR"' "$EVAL_DATA_DIR" "$GYM_WORK" > /dev/null
    cd "$GYM_WORK"
    nq=$(wc -l < "$GYM_WORK/resources_servers/cricket_qa/data/benchmark.jsonl")
    [[ -s $OUT/$label.jsonl && $(wc -l < $OUT/$label.jsonl) -ge $(( nq * REPEATS )) ]] && { echo "$label already collected"; exit 0; }
    rm -rf "$OUT/$label"
    echo "[$(date +%T)] gym eval run: $label ($nq questions x $REPEATS, concurrency $conc, max output tokens $maxtok)"
    echo "$label start $(date +%s.%N)" >> "$OUT/timing.tsv"
    gym eval run --resources-server cricket_qa --model-type vllm_model --model-url http://127.0.0.1:$PORT/v1 --model $model --model-api-key dummy \
      --agent cricket_qa_simple_agent --split validation --output "$OUT/$label.jsonl" \
      --num-repeats $REPEATS --concurrency $conc --temperature 1.0 --top-p 0.95 --max-output-tokens $maxtok > "$OUT/gym-$label-$SLURM_JOB_ID.log" 2>&1
    rc=$?; echo "$label end $(date +%s.%N)" >> "$OUT/timing.tsv"
    echo "gym exit code $rc; $(wc -l < $OUT/$label.jsonl 2>/dev/null) rollouts"
    grep -n -E "Traceback|Exception" "$OUT/gym-$label-$SLURM_JOB_ID.log" | tail -5 | cut -c1-300
  '
done
kill $VLLM_PID 2>/dev/null; sleep 5; kill $NVML_PID $GPULOG_PID 2>/dev/null

# ---- 3. summaries ----
if [[ $RAW == 1 ]]; then
  for label in $labels; do
    [[ -s $OUT/$label.raw.jsonl ]] || continue
    srun --overlap --container-image="$VLLM_SQSH" --container-mounts="$LUSTRE_DIR:$LUSTRE_DIR" --container-mount-home --no-container-remap-root \
      python3 "$CODE_DIR/nemotron/parser_rescore.py" "$CODE_DIR" "$MODEL_DIR" nemotron_v3 - "$OUT/$label.raw.jsonl" "$OUT/$label.serve" \
      || echo "serving-parser rescoring failed for $label"
    srun --overlap --container-image="$IMAGE_SQSH" --container-mounts="$LUSTRE_DIR:$LUSTRE_DIR" --container-mount-home --no-container-remap-root \
      "$NRL_VLLM_PY" "$CODE_DIR/nemotron/parser_rescore.py" "$CODE_DIR" "$MODEL_DIR" nano_v3 "$NANO_V3_PLUGIN" "$OUT/$label.raw.jsonl" "$OUT/$label.train" \
      || echo "training-parser rescoring failed for $label"
  done
else
  srun --overlap --container-image="$IMAGE_SQSH" --container-mounts="$LUSTRE_DIR:$LUSTRE_DIR" --container-mount-home --no-container-remap-root bash -c '
    source '"$CODE_DIR"'/nemotron/nemotron.env; source "$VENV/bin/activate"; unset WANDB_API_KEY
    have=""; for l in '"$labels"'; do [[ -s $OUT/$l.jsonl ]] && have="$have $l"; done
    [[ -n $have ]] && python '"$CODE_DIR"'/nemotron/gym_summary.py "$OUT" $have
  '
  python3 "$CODE_DIR/nemotron/ctrl_energy.py" "$OUT" $labels
fi
echo "[$(date +%T)] control eval done"
