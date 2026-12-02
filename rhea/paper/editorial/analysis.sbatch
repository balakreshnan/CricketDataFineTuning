#!/bin/bash
#SBATCH -A general_sa
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 0:20:00
#SBATCH -J general_sa-nemotron-rhea.ctrl-analysis
# Editorial plan item 5: bootstrap intervals, energy per answer, training cost split, config diffs (analysis.py). CPU only.
set -uo pipefail
source "${CODE_DIR:-/home/bbalakreshna/clustercodes}/nemotron/nemotron.env"
srun --container-image="$IMAGE_SQSH" --container-mounts="$LUSTRE_DIR:$LUSTRE_DIR" --container-mount-home --no-container-remap-root \
  python3 "$CODE_DIR/paper/editorial/analysis.py" "$LUSTRE_DIR" "$NT_DIR/runs/ctrl-1130/analysis"
