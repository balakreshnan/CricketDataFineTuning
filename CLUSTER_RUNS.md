# Cluster runs tracker

Last updated 2026-11-14. Rhea entries come from this week's job records. Hecate, EOS and Ptyche entries come from the
notes and READMEs written when those runs finished (October 2026) and were not re-checked on the clusters today.

## Clusters

| Cluster | GPUs per node | Login | Code folder | Slurm notes | Helper scripts |
|---|---|---|---|---|---|
| Hecate | 4x Vera Rubin (about 280 GiB) | `bbalakreshna-mfa@login-hecate.nvidia.com` | repo root: `bin/`, `finetune/`, `cricket/` | account `general_sa`; `batch-xdr`, `batch-spx` (5 h), `backfill-xdr` (8 h, preemptible) | `bin/hecate-bridge`, `bin/hx`, `bin/hsync` |
| EOS | 8x H100 (80 GB) | `login-eos02.eos.clusters.nvidia.com` | `eos/` | `batch` and `backfill` (4 h), `interactive` (2 h, up to 2 nodes) | `eos/bin/eos-bridge`, `ex`, `esync` |
| Ptyche | 4x GB200 (aarch64 Grace) | `bbalakreshna-mfa@login-ptyche` | `ptyche/` | `batch` (5 h), `tcpo` (5 h), `backfill` (8 h, preemptible) | `ptyche/bin/ptyche-bridge`, `px`, `psync` |
| Rhea | 4x Vera Rubin (286 GB, aarch64 Vera) | `bbalakreshna-mfa@login-rhea.nvidia.com` | `rhea/` | `batch` (5 h), `backfill` (8 h, preemptible) | `rhea/bin/rhea-bridge`, `rx`, `rhsync`, `set-secrets` |

On every cluster: account `general_sa`, whole-node allocation, large files on `/lustre/fsw/general_sa/bbalakreshna`.

## Projects and results

| # | Date | Cluster | Project | Model | Method | Compute | Result | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-10-05 | Hecate | FinNews tweets (sentiment + topic) | Qwen3.8-27B | LoRA, 6 runs from 1 to 10 epochs | 16 GPUs, 14 to 47 min per run | Overall accuracy 69.95% to 92.45% (3-epoch run, the one on HF); best 92.53% at 10 epochs | Done |
| 2 | 2026-10-05 | Hecate | Cricket reasoning, 4.5K-row dataset | Qwen3.8-27B | Distill reasoning traces, then LoRA (2 epochs) | SFT job 696652, 20 min | Accuracy flat (97.25% to 97.04%); reasoning 36% shorter (748 to 482 tokens) | Done |
| 3 | 2026-10-05/06 | Hecate | Cricket reasoning, full 500K-row dataset build | Qwen3.8-27B | vLLM distillation, about 2M samples | 8 nodes, about 15 node-hours | 500,000 verified rows (458,702 train, 41,298 test) | Done |
| 4 | 2026-10-07 | Hecate | Cricket LoRA on the 500K dataset | Qwen3.8-27B | LoRA r32, 1 epoch, lr 2e-4 | 32 GPUs, 4.0 h training in 2 allocations (10.1 h with queue) | Accuracy 97.29% to 97.88%; tokens 748 to 458 (-39%); truncation 0.38% to 0 | Done |
| 5 | 2026-10-08 | EOS | Cricket reasoning, full SFT | Nemotron-3.5-Lightning-30B-A3B | Full fine-tune (Megatron-Bridge), 1 epoch | 2 nodes (16 H100), 1 h 37 min | Accuracy 89.6% to 97.0%; tokens 1,700 to 519; truncation 4.9% to 0 | Done |
| 6 | 2026-10-08/09 | Ptyche | Olympics reasoning dataset | Nemotron-3.5-Lightning-30B-A3B | Dynamo + SGLang distillation, 1.08M samples | GB200 nodes | 269,723 of 269,731 source rows covered | Done |
| 7 | 2026-10-09 | Ptyche | Olympics full SFT | Nemotron-3.5-Lightning-30B-A3B | Full fine-tune, 789 steps | 4 nodes (16 GB200), 52 min | Row benchmark 92.00% to 92.35%; table benchmark 93.98% to 93.05%; tokens 2,209 to 1,951 | Done |
| 8 | 2026-11-11 | Rhea | Cricket LoRA on the 500K dataset | Qwen3.8-27B | LoRA r32, 1 epoch, lr 1e-4 | 32 GPUs, 4.5 h training in 1 allocation (4.7 h total) | Accuracy 97.00% to 97.92%; tokens 734 to 455 (-38%); truncation 0.83% to 0 | Done |
| 9 | 2026-11-12 | Rhea | Speculative decoding with Dynamo + SGLang | Qwen3.8-27B | Probe of public Dynamo SGLang 1.5.1 image | 1 node, 5 short jobs | No server started: image has no GPU kernels for Vera Rubin. No speed numbers | Stopped, cleaned up |
| 10 | 2026-11-13 | Rhea | Cricket RLVR (reward = exact answer, short-answer bonus) | Qwen3.8-27B | LoRA r32 from base, group-baseline policy gradient, 100 steps, 102,400 rollouts | 32 GPUs, 1.33 h training (jobs 39000, 39066, 39067) | Accuracy 97.00% to 99.17%; tokens 734 to 109 (-85%); truncation 0.83% to 0 | Done |
| 11 | 2026-11-13 | Rhea | Cricket RLVR on a mixture-of-experts model | Qwen3.6-35B-A3B | LoRA r32 (attention + shared-expert MLP, 38.3M params), 60 steps, 61,440 rollouts, 4,096-token cap | 32 GPUs, 2.65 h training (jobs 40421, 47560, 47561; first benchmark 40423 ran out of GPU memory) | Accuracy 93.62% to 98.96%; tokens 2,177 to 151 (-93%); truncation 3.25% to 0; milestone 99.00% to 97.88% | Done |
| 12 | 2026-11-14 | Rhea | Cricket RLVR rerun with GPU usage logged on all 32 GPUs | Qwen3.8-27B | Same recipe as row 10 but 120 steps (script default), 122,880 rollouts; run `cricket-rlvr-1114` | 32 GPUs, 1.76 h training (jobs 47941, 47943, 47944); avg utilisation 73% (65-78% per GPU), peak memory 260 of 286.5 GB | Accuracy 97.00% to 99.96%; tokens 734 to 119 (-84%); truncation 0.83% to 0; adapter in private HF repo `Balab2021/Qwen3.8-27B-Cricket-Reasoning-RLVR-120steps` (job 48773) | Done |
| 13 | 2026-11-23 | Rhea | Speculative decoding benchmark (`rhea/specdec/`), run `specdec-qwen38-rlvr-1123` | Target Qwen3.8-27B + RLVR adapter; drafts Qwen3.5-0.8B/2B/4B/9B (base) | Own decoding loop with cache snapshots (transformers refuses assisted generation for these stateful models); cuDNN attention kernel off; 200 questions, 2/4/8 draft tokens per round | 8 GPUs, 40 min (job 120765); set-up jobs 120135-120720 | Slower than target alone: 36 tok/s alone vs 17-25 tok/s with a draft (best 0.70x, Qwen3.5-2B, 2 tokens per round); acceptance 17-57%; accuracy 100% everywhere | Done |
| 14 | 2026-11-24 | Rhea | Cricket RL with NeMo RL (`rhea/nemorl/`), run `nemorl-cricket-1124` | Nemotron-3.5-Lightning-30B-A3B | GRPO + LoRA r32 in NeMo RL (Automodel backend, vLLM 0.33 generation, NeMo Gym rewards), 100 steps, 51,200 rollouts | 16 GPUs (4 nodes), about 100 min of steps in 2 jobs (131698, 131714); NeMo Gym evaluation job 132709 | NeMo Gym accuracy 86.50% to 97.71%; tokens 1,565 to 107 (-93%); truncation 9.42% to 0 | Done |
| 15 | 2026-11-26 | Rhea | Same-harness evaluation of all RL adapters, with throughput and energy (`nemotron/gym_eval.sbatch`, `nemotron/gym_energy.py`) | Nemotron-3.5-Lightning-30B-A3B, Qwen3.8-27B, Qwen3.6-35B-A3B | NeMo Gym 0.7.0, 600 questions x 4 answers, vLLM 0.31 on 1 GPU, GPU power every 15 s | 3 one-node jobs of 14 to 19 min (153920 to 153922) | Nemotron 86.25% to 97.58%, 94.7 to 11.2 mWh per correct answer; Qwen3.8 96.00% to 100.00%, 65.3 to 18.9 mWh; Qwen3.6 93.46% to 99.17%, 103.0 to 13.9 mWh | Done |
| 16 | 2026-11-26 to 28 | Rhea | Seed and length-coefficient sweep on cricket (`nemorl/sweep.sh`), runs `sweep-c<coef>-s<seed>` | Nemotron-3.5-Lightning-30B-A3B | NeMo RL GRPO + LoRA r32, 60 steps; coefficients 0, 0.1, 0.4, 1.0 x seeds 1 to 3; NeMo Gym evaluation of every adapter | 18 four-node training jobs (294 GPU-hours) and 12 evaluations (jobs 154042 to 154072) | Mean accuracy and tokens: c=0 99.85% / 925; c=0.1 99.40% / 257; c=0.4 97.19% / 124; c=1.0 98.50% / 74 (base 86.4% / 1,585). Energy per correct answer 54.2 / 18.7 / 12.3 / 9.6 mWh (base 94.7). Details in `rhea/nemorl/SWEEP_RESULTS.md` | Done |
| 17 | 2026-11-28 | Rhea | Second task: GSM8K (`rhea/gsm8k/`), runs `gsm8k-c<coef>-s<seed>` | Nemotron-3.5-Lightning-30B-A3B | Same recipe and harness; 7,473 training and 1,319 test problems; coefficients 0, 0.1, 0.4 x seeds 1 and 2 | 10 four-node training jobs (149 GPU-hours), 7 evaluations (jobs 172139 to 172152, 172714 to 172717) | Base 91.91% / 776 tokens / 6.05% cut off; c=0 95.73% / 352; c=0.1 95.98% / 188; c=0.4 95.03% / 95 (means of 2 seeds) | Done |
| 18 | 2026-11-29 | Rhea | Extra seeds and adaptive-penalty baselines | Nemotron-3.5-Lightning-30B-A3B | Cricket c=0.1 and 0.4 seeds 4 and 5; GSM8K seed 3 for c=0, 0.1, 0.4; baselines `NRL_PENALTY_MODE=gated` (Short-RL / AALC style) and `lagrangian` (LEASH style) in `nemorl/gym/cricket_qa/app.py`, 3 seeds each on cricket and 2 each on GSM8K | 7 seed runs (jobs 178466 to 178483); smoke tests 178493, 178539, 178540; 10 baseline runs (jobs 178628 to 178657) | Cricket means: fixed 0.1 (5 seeds) 99.28% / 248 tokens; fixed 0.4 (5 seeds) 98.05% / 140; accuracy gate 98.90% / 115; target-length controller 99.11% / 108. GSM8K seed 3: c=0 95.73%, c=0.1 49.15%, c=0.4 79.28% (the last two hit by answer repetition, see row 19); GSM8K baselines: accuracy gate 95.32% and 95.32%, target-length controller 95.53% and 92.04%. Details in `rhea/nemorl/SWEEP_RESULTS.md` | Done |
| 19 | 2026-11-29 | Rhea | Answer-repetition diagnosis (`nemotron/raw_probe.sbatch`, `raw_probe.py`) | Nemotron-3.5-Lightning-30B-A3B adapters `sweep-c0.4-s2`, `gsm8k-c0.4-s3` | vLLM without the reasoning parser, raw text scored with the project parser, one answer per question | 2 one-node jobs of 5:38 (179185, 179186) | Four length-term adapters repeat `</think>` and the answer; the evaluation server strips the markers, the copies merge ("Final answer: 33") and are marked wrong. Raw-text accuracy 99.17% vs harness 95.12% (`sweep-c0.4-s2`) and 91.81% vs 79.28% (`gsm8k-c0.4-s3`). The earlier "drop on milestone questions" was this defect | Done; reward fix not implemented |
| 20 | 2026-11-30 | Rhea | Controls requested by the paper's editorial review (`nemotron/ctrl_submit.sh`, `ctrl_eval.sbatch`; outputs `nemotron-rhea/runs/ctrl-1130/`) | Nemotron-3.5-Lightning-30B-A3B, base and sweep adapters | Same NeMo Gym harness. Base model at 16,384 and 32,768 output tokens and with a concise prompt; energy with a 1-second NVML counter at concurrency 16, 64, 128; raw outputs of the 4 repetition-affected adapters and a clean control (steps 50, 55, 60) scored through the evaluation parser and the training parser | 18 one-node jobs, about 7 node-hours | Base at 32k: cricket 95.83%, GSM8K 95.85% (c=0 adapters at 4k: 99.85% and 95.73%), so the GSM8K gain is a token-budget effect and about 4 points remain on cricket. Concise prompt: 89.04% / 1,348 tokens and 93.27% / 659 tokens. Training parser scores the repeating adapters 92-95% (GSM8K) where the evaluation parser gives 2-84%. Energy per answer changes 2-3x between concurrency 16 and 128 | Done |
| 21 | 2026-11-30 | Rhea | Normalisation control, paired rerun and format-aware reward on GSM8K (`nemorl/sweep.sh` with `NRL_NORMALIZE=false`, `NRL_FORMAT_RULE=1`, `NRL_LOG_ANSWERS=1`) | Nemotron-3.5-Lightning-30B-A3B | Same recipe, 60 steps, 4 nodes. `gsm8k-nostd-c{0,0.1,0.4}-s1`: group-std division of the advantage removed. `gsm8k-rerun-c0.4-s3`: unchanged rerun. `gsm8k-fmtfix-c0.4-s3`: reward 0 unless one final-answer line after the closing marker and at most one closing marker | 5 runs, 10 four-node training jobs, 132 GPU-hours, 68 kWh; 6 one-node evaluations | No-std: 96.15% / 430, 96.02% / 249, 95.92% / 215 tokens (original seed 1: 95.92% / 451, 96.11% / 201, 94.37% / 88): the division amplifies length pressure. Rerun did not repeat: 94.33% / 83 tokens (original 79.28%). Format-aware reward: 94.62% / 105 tokens, not different from the rerun | Done |
| 22 | 2026-11-30 | Rhea | Analyses for the editorial review (`paper/editorial/analysis.sbatch`, `analysis.py`) | all 35 sweep runs and the new runs | Question-level paired bootstrap (10,000 replicates), energy per answer per run, training cost with and without spare jobs, diffs of every saved config, config audit | 1 one-node CPU job (187927), 9 s of compute | Tables in `rhea/paper/editorial/results/analysis/`; write-up `rhea/paper/editorial/REVISION_1130.md`; audit `config_audit.md`. 13 spare jobs = 13.9 kWh (3.1%) of 446 kWh | Done |

## Rhea job log

| Job | Date | What | Nodes | Elapsed | Outcome |
|---|---|---|---|---|---|
| 23541 | 11-11 | Hardware probe | 1 | 0:37 | Completed |
| 23547 | 11-11 | Setup: container, venv, model and dataset download | 1 | 3:49 | Completed |
| 23579 | 11-11 | Smoke test | 1 | 1:26 | Failed: `warmup_ratio` removed in transformers 5.22 |
| 23600 | 11-11 | Smoke test | 1 | 1:26 | Failed: Python 3.14 could not pickle the collate function |
| 23603 | 11-11 | Smoke test, 20 steps | 1 | 5:34 | Completed |
| 23649 | 11-11 | Full LoRA training, 1,788 steps | 8 | 4:37:41 | Completed, dev loss 0.3126 |
| 23699 | 11-11 | Resume job | 8 | 0:53 | Completed, nothing left to do |
| 25544 | 11-11 | Upload adapter to Hugging Face | 1 | 1:03 | Completed |
| 25585 | 11-11 | Benchmark (base model half) | 4 | 41:25 | Marked failed on a sync timeout; all 2,400 base samples saved |
| 25847 | 11-11 | Benchmark (fine-tuned half) | 4 | 24:48 | Completed |
| 31925 | 11-12 | Speculative decoding probe | 1 | 0:38 | Failed: nvcr.io rejected the stored NGC key (since renewed) |
| 31926 | 11-12 | Speculative decoding probe | 1 | about 4 min | Servers failed: Triton cannot target `sm_107a` |
| 31955 | 11-12 | Probe with Triton patch (`sm_100a`) | 1 | about 2 min | Servers failed: assembler rejected `.target sm_107a` |
| 31982 | 11-12 | Probe with patch, second version | 1 | 2:20 | Servers failed: GPU would not load `sm_100a` kernels |
| 32031 | 11-12 | Probe with patch (`sm_100`) | 1 | 2:06 | Servers failed: prebuilt `GemmaRMSNorm` kernel has no Rubin build |
| 131251 | 11-24 | NeMo RL smoke test, 1 node, 3 steps | 1 | about 15 min | Completed |
| 131446 | 11-24 | NeMo RL smoke test, 2 nodes | 2 | 14:37 | Failed: reasoning parser plugin path was relative |
| 131577 | 11-24 | NeMo RL smoke test, 2 nodes, absolute plugin path | 2 | 15:42 | Completed |
| 131698 | 11-24 | NeMo RL full run, steps 1 to 70 | 4 | 1:30:04 | Time limit (expected; resumed) |
| 131714 | 11-24 | NeMo RL full run, resumed, steps 66 to 100 | 4 | 31:32 | Completed |
| 132709 | 11-24 | NeMo Gym evaluation, base and adapter | 1 | 14:05 | Completed |
| 132831 | 11-24 | PEFT check of the NeMo RL adapter (apply and merge) | 1 | 2:54 | Completed |
| 132928 | 11-24 | PEFT check again, then adapter upload to Hugging Face | 1 | 3:24 | Completed |
| 153916 | 11-26 | NeMo RL smoke test of seed and coefficient parameters, 1 node | 1 | 15:27 | Completed |
| 153920 to 153922 | 11-26 | NeMo Gym evaluations with energy: Nemotron rerun, Qwen3.8-27B, Qwen3.6-35B-A3B | 1 each | 14:05, 14:11, 19:23 | Completed |
| 154042 to 154072 | 11-26 to 11-28 | Cricket sweep: 18 training jobs and 12 evaluations | 4 (training), 1 (evaluation) | up to 1:30 each | 25 completed, 5 training jobs ended at the 90-minute limit and were resumed |
| 172139 | 11-28 | GSM8K download and conversion | 1 | 0:37 | Completed |
| 172140 to 172152, 172714 to 172717 | 11-28 | GSM8K: base evaluation, 10 training jobs, 6 evaluations | 4 (training), 1 (evaluation) | up to 1:30 each | Completed; 3 training jobs ended at the limit and were resumed |
| 178466 to 178483 | 11-29 | Extra seeds: 11 training jobs and 7 evaluations | 4 (training), 1 (evaluation) | up to 1:30 each | Completed |
| 178493, 178539, 178540 | 11-29 | Smoke tests of the adaptive-penalty baselines, 1 node | 1 each | 13:38, 16:55, 16:37 | Completed; the first was too short to trigger the controller, the other two showed it updating |
| 178628 to 178657 | 11-29 | Adaptive-penalty baselines: 20 training jobs and 10 evaluations | 4 (training), 1 (evaluation) | up to 1:30 each | Completed |
| 179185, 179186 | 11-29 | Raw-output diagnostics for answer repetition | 1 each | 5:38 each | Completed |
| 186540 to 186554, 186604, 186759, 186962 | 11-30 | Editorial controls: base at 16k/32k and concise prompt, energy at 3 concurrencies, raw-output collection, format-rule check | 1 each | 9 to 34 min | Completed. Concise-prompt GSM8K failed twice (186543, 186759: NeMo Gym servers not ready within 600 s in a fresh work folder) and passed as 186962 with a folder whose environments were already built |
| 186783, 187037 | 11-30 | Rescoring of raw outputs through both reasoning parsers | 1 each | 19:11, 8:35 | Completed; the first did the evaluation parser only (training-parser plugin import bug, fixed) |
| 186605 to 186616, 186821 to 186823, 187791 | 11-30 | GSM8K no-std control (3 runs), paired rerun, format-aware reward: 10 training jobs and 6 evaluations | 4 (training), 1 (evaluation) | up to 1:30 each | Completed; 2 training jobs ended at the 90-minute limit and were resumed; evaluation 186616 hit the same NeMo Gym start-up timeout and was rerun as 187791 |
| 187927 | 11-30 | Analysis job (bootstrap, energy, cost split, config diffs) | 1 | under 2 min | Completed |

## Hugging Face repos (under `Balab2021`)

| Repo | Type | From | Visibility per notes |
|---|---|---|---|
| `Qwen3.8-27B-FinNews-LoRA` | Adapter | Project 1 | Private |
| `CricketData-T20-Reasoning-Qwen3.8` | Dataset | Project 2 | Public |
| `Qwen3.8-27B-Cricket-Reasoning-LoRA` | Adapter | Project 2 | Public |
| `CricketData-T20-Reasoning-Qwen3.8-Full` | Dataset | Project 3 | Public (created private; reachable without login on 2026-11-29) |
| `Qwen3.8-27B-Cricket-Reasoning-Full-LoRA` | Adapter | Project 4 | Public per `cricket/README.md` |
| `Nemotron-3.5-Lightning-30B-A3B-Cricket-Reasoning` | Full model | Project 5 | Public |
| `Olympics-Reasoning-Nemotron-3.5-Lightning` | Dataset | Project 6 | Public |
| `Nemotron-3.5-Lightning-30B-A3B-Olympics-Reasoning` | Full model | Project 7 | Private |
| `Qwen3.8-27B-Cricket-Reasoning-Rhea-LoRA` | Adapter | Project 8 | Private |
| `Qwen3.8-27B-Cricket-Reasoning-RLVR` | Adapter | Project 10 | Private |
| `Qwen3.6-35B-A3B-Cricket-Reasoning-RLVR` | Adapter | Project 11 | Private |
| `Qwen3.8-27B-Cricket-Reasoning-RLVR-120steps` | Adapter | Project 12 | Private |
| `Cricket-SpecDec-Rhea` | Dataset (benchmark results) | Project 13 | Private |
| `Nemotron-3.5-Lightning-30B-A3B-Cricket-NeMo-RL-Rhea` | Adapter only (not merged) | Project 14 | Public (user request, 2026-11-24) |

## Reports and runbooks

| What | Where |
|---|---|
| Rhea run report (interactive) | `rhea/cricket-lora-report.html` |
| Hecate vs Rhea comparison (interactive) | `rhea/hecate-vs-rhea-report.html` |
| Rhea RLVR run and GPU usage report (interactive) | `rhea/cricket-rlvr-report.html` |
| Rhea Qwen3.6 RLVR before/after and 32-GPU usage report (interactive) | `rhea/qwen36-rlvr-report.html` |
| Both RLVR runs end to end (interactive) | `rhea/rlvr-two-runs-report.html` |
| Rhea Qwen3.8 RLVR rerun, all 32 GPUs measured (interactive) | `rhea/qwen38-rlvr-allgpu-report.html` |
| Dense vs mixture-of-experts RLVR comparison: architectures, benchmark, minute-by-minute GPU usage (interactive) | `rhea/rlvr-moe-vs-dense-report.html` |
| Speculative decoding benchmark: drafts vs target alone, time split, per-question spread, GPU minutes (interactive) | `rhea/specdec-report.html` |
| Rhea runbook | `rhea/README.md` |
| Hecate cricket runbook | `cricket/README.md` |
| FinNews experiment table | `pulled/experiments_summary.md` |
| EOS runbook | `eos/nemotron-cricket/README.md` |
| Ptyche runbook | `ptyche/olympics/README.md` |
| NeMo RL cricket run report (interactive) | `rhea/report/nemorl_cricket_report.html` (builder `rhea/report/build_nemorl.py`) |
| NeMo RL tools and status | `rhea/nemorl/TOOLS.md` |
| RL length sweep report: cricket sweep, GSM8K, energy, step timing, GPU telemetry (interactive) | `rhea/paper-report/rl_length_sweep_report.html` (builder `rhea/paper-report/build_report.py`, data in `rhea/paper-report/data/`) |
| Sweep and GSM8K result tables | `rhea/nemorl/SWEEP_RESULTS.md` |
| Editorial review of the paper (30 Nov): status per comment, replacement text and tables, open items | `rhea/paper/editorial/REVISION_1130.md` |
| Configuration audit of the sweep (reward, baseline, normalisation, loss, seeds, parsers, versions) | `rhea/paper/editorial/config_audit.md` |
| Editorial analysis tables and controls figure | `rhea/paper/editorial/results/analysis/*.tsv`, `results/parser_replay_summary.tsv`, `figures/fig_controls.svg` |

## Still on Rhea's Lustre

| Item | Size |
|---|---|
| `containers/pytorch-main-py3-devel-arm64.sqsh` | 15 GB |
| `models/Qwen3.8-27B` | 52 GB |
| `datasets/CricketData-T20-Reasoning-Qwen3.8-Full` | 2.1 GB |
| `cricket-rhea/runs/cricket-lora-full-1111` (adapter, 3 checkpoints, benchmark records) | not measured |
| `cricket-rhea/runs/cricket-rlvr-1113` (RLVR adapter 870 MB, checkpoints, benchmark records) | not measured |
| `cricket-rhea/runs/cricket-rlvr-1114` (rerun adapter, checkpoints, benchmark records, GPU logs) | not measured |
| `cricket-rhea/runs/qwen36-rlvr-1113` (RLVR adapter 153 MB, checkpoints, benchmark records, GPU logs) and `models/Qwen3.6-35B-A3B` (67 GB) | not measured |
| `cache/enroot-cache` (PyTorch image layers) | 20 GB |
