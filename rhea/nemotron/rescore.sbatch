#!/bin/bash
#SBATCH -A general_sa
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 0:40:00
#SBATCH -J general_sa-nemotron-rhea.ctrl-rescore
# Rescore raw outputs (<dir>/*.raw.jsonl from ctrl_eval.sbatch RAW=1) through both reasoning parsers (parser_rescore.py):
# nemotron_v3 in the vLLM 0.31 evaluation image and nano_v3 in NeMo RL's vLLM 0.33 venv. Skips files already rescored.
# Export: DIRS (space-separated output folders)
set -uo pipefail
source "${CODE_DIR:-/home/bbalakreshna/clustercodes}/nemotron/nemotron.env"
NRL_VLLM_PY=$LUSTRE_DIR/nemo-rl/venvs/workers/nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker/bin/python
NANO_V3_PLUGIN=$LUSTRE_DIR/nemo-rl/RL/nemo_rl/models/generation/vllm/reasoning_parsers/nano_v3_reasoning_parser.py
for d in $DIRS; do for raw in "$d"/*.raw.jsonl; do
  [[ -s $raw ]] || continue
  base=${raw%.raw.jsonl}
  [[ -s $base.serve.json ]] || srun --overlap --container-image="$VLLM_SQSH" --container-mounts="$LUSTRE_DIR:$LUSTRE_DIR" --container-mount-home --no-container-remap-root \
      python3 "$CODE_DIR/nemotron/parser_rescore.py" "$CODE_DIR" "$MODEL_DIR" nemotron_v3 - "$raw" "$base.serve" || echo "serving-parser rescoring failed: $raw"
  [[ -s $base.train.json ]] || srun --overlap --container-image="$IMAGE_SQSH" --container-mounts="$LUSTRE_DIR:$LUSTRE_DIR" --container-mount-home --no-container-remap-root \
      "$NRL_VLLM_PY" "$CODE_DIR/nemotron/parser_rescore.py" "$CODE_DIR" "$MODEL_DIR" nano_v3 "$NANO_V3_PLUGIN" "$raw" "$base.train" || echo "training-parser rescoring failed: $raw"
done; done
echo "[$(date +%T)] rescoring done"
