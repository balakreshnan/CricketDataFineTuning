#!/bin/bash
# Submit the control evaluations requested by the paper's editorial review (2026-11-30), all one-node jobs:
#   long   : unadapted model at 16,384 and 32,768 output tokens (cricket, GSM8K)                 [comment 9]
#   concise: unadapted model with a concise-reasoning system prompt at 4,096 tokens (cricket, GSM8K) [comment 9]
#   energy : base, c=0, 0.1, 0.4, 1.0 cricket adapters (seed 1) at concurrency 16, 64, 128, 1-s NVML energy, 1 repetition [comment 2]
#   raw    : the 4 repetition-affected adapters (+ clean control gsm8k-c0-s3) at steps 50, 55, 60, raw text rescored by both parsers [comment 3]
# usage: bash nemotron/ctrl_submit.sh [long] [concise] [energy] [raw]     (default: all)
# Outputs: $NT_DIR/runs/ctrl-1130/<name>/; job ids appended to $NT_DIR/runs/ctrl-1130/jobs.tsv
set -euo pipefail
source "${CODE_DIR:-/home/bbalakreshna/clustercodes}/nemotron/nemotron.env"
cd "$CODE_DIR"
R=$NT_DIR/runs/ctrl-1130 W=$NT_DIR/gym-ctrl NRL=$LUSTRE_DIR/nemo-rl/runs LOGS=$LOG_DIR/nemo-rl
GSM=$DATA_DIR/GSM8K
mkdir -p "$R" "$W" "$LOGS"
what="${*:-long concise energy raw}"
ad() { echo "$NRL/$1/checkpoints/step_$2/policy/weights/model"; }
sub() {  # name time env...
  local name=$1 t=$2; shift 2
  local j
  j=$(env "$@" OUT=$R/$name GYM_WORK=$W/$name sbatch --parsable -t "$t" -J "general_sa-nemotron-rhea.ctrl-$name" \
        -o "$LOGS/%x-%j.out" --export=ALL nemotron/ctrl_eval.sbatch)
  echo -e "$name\t$j\t$t\t$*" | tee -a "$R/jobs.tsv"
}
if [[ " $what " == *" long "* ]]; then
  sub long-cricket 3:00:00 RUNS="base:64:16384 base:64:32768" MAXLEN=36864 EVAL_DATA_DIR=$DATA_LOCAL
  sub long-gsm8k   2:30:00 RUNS="base:64:16384 base:64:32768" MAXLEN=36864 EVAL_DATA_DIR=$GSM
fi
if [[ " $what " == *" concise "* ]]; then
  python3 nemotron/make_concise.py "$DATA_LOCAL" "$R/data-concise-cricket"
  python3 nemotron/make_concise.py "$GSM" "$R/data-concise-gsm8k"
  sub concise-cricket 0:45:00 RUNS="base:64:4096" EVAL_DATA_DIR=$R/data-concise-cricket
  sub concise-gsm8k   0:45:00 RUNS="base:64:4096" EVAL_DATA_DIR=$R/data-concise-gsm8k
fi
if [[ " $what " == *" energy "* ]]; then
  C="16:4096 64:4096 128:4096"
  sub energy-base 2:00:00 RUNS="$(for c in $C; do echo -n "base:$c "; done)" MAXSEQS=128 EVAL_DATA_DIR=$DATA_LOCAL
  for run in sweep-c0-s1 sweep-c0.1-s1 sweep-c0.4-s1 sweep-c1.0-s1; do
    t=1:00:00; [[ $run == sweep-c0-s1 ]] && t=1:30:00
    sub energy-$run $t RUNS="$(for c in $C; do echo -n "tuned:$c "; done)" MAXSEQS=128 LORAS="tuned=$(ad $run 60)" EVAL_DATA_DIR=$DATA_LOCAL
  done
fi
if [[ " $what " == *" raw "* ]]; then
  for run in sweep-c0.4-s2 gated-c0.4-s3 gsm8k-c0.1-s3 gsm8k-c0.4-s3 gsm8k-c0-s3; do
    d=$DATA_LOCAL; [[ $run == gsm8k-* ]] && d=$GSM
    sub raw-$run 1:30:00 RAW=1 RUNS="s60:64:4096 s55:64:4096 s50:64:4096" EVAL_DATA_DIR=$d \
      LORAS="s60=$(ad $run 60) s55=$(ad $run 55) s50=$(ad $run 50)"
  done
fi
