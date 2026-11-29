#!/bin/bash
#SBATCH -A general_sa
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:30:00
#SBATCH -J general_sa-nemotron-rhea.rawprobe
# Diagnostic: serve base + adapter with vLLM WITHOUT a reasoning parser and score the raw text (raw_probe.py).
# Export: RUN_NAME (label), ADAPTER (adapter folder), EVAL_DATA_DIR (dataset folder, cricket layout), OUT (output folder)
set -uo pipefail
source "${CODE_DIR:-/home/bbalakreshna/clustercodes}/nemotron/nemotron.env"
export RUN_NAME ADAPTER OUT EVAL_DATA_DIR=${EVAL_DATA_DIR:-$DATA_LOCAL} PORT=8000
mkdir -p "$OUT"
srun --overlap --container-image="$VLLM_SQSH" --container-mounts="$LUSTRE_DIR:$LUSTRE_DIR" --no-container-remap-root bash -c '
  export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_HOME='"$HF_HOME"' TRITON_CACHE_DIR=/tmp/triton-$SLURM_JOB_ID VLLM_CACHE_ROOT=/tmp/vllm-$SLURM_JOB_ID
  exec vllm serve '"$MODEL_DIR"' --served-model-name base --host 127.0.0.1 --port '"$PORT"' --api-key dummy \
    --max-model-len 16384 --max-num-seqs 128 --enable-prefix-caching --async-scheduling \
    --mamba-backend flashinfer --mamba-ssm-cache-dtype float16 --enable-mamba-cache-stochastic-rounding --mamba-cache-philox-rounds 5 \
    --enable-lora --max-lora-rank 64 --lora-modules tuned='"$ADAPTER"'
' > "$OUT/vllm-raw-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
ok=0
for i in $(seq 1 120); do
  curl -sf -H "Authorization: Bearer dummy" "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { ok=1; break; }
  kill -0 $VLLM_PID 2>/dev/null || break; sleep 10
done
[[ $ok == 1 ]] || { echo "vLLM did not come up"; tail -30 "$OUT/vllm-raw-$SLURM_JOB_ID.log"; exit 1; }
echo "[$(date +%T)] vLLM is up (no reasoning parser); probing $RUN_NAME"
python3 "$CODE_DIR/nemotron/raw_probe.py" "$CODE_DIR" "$EVAL_DATA_DIR" "http://127.0.0.1:$PORT/v1" tuned "$OUT/raw_tuned.jsonl"
python3 "$CODE_DIR/nemotron/raw_probe.py" "$CODE_DIR" "$EVAL_DATA_DIR" "http://127.0.0.1:$PORT/v1" base "$OUT/raw_base.jsonl" 300
kill $VLLM_PID 2>/dev/null
echo "[$(date +%T)] raw probe done"
