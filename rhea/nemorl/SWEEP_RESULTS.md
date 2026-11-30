# Seed and length-coefficient sweep (2026-11-26 to 2026-11-28)

Nemotron 3.5 Lightning 30B, NeMo RL GRPO + LoRA r32, 4 nodes (16 Vera Rubin GPUs), 60 steps of 64 questions x 8
answers. Reward of a finished, correct answer = `1 - coef * output_tokens / 4096`, otherwise 0.
Evaluation: NeMo Gym, 600 held-out questions x 4 sampled answers, vLLM serving the adapter as a LoRA module.
Submitted with `nemorl/sweep.sh "0 0.1 0.4 1.0" "1 2 3" 60`; outputs on Lustre in `nemo-rl/runs/sweep-c<coef>-s<seed>`
(training) and `nemotron-rhea/runs/sweep-c<coef>-s<seed>/gym` (evaluation).

Base model, same harness: 86.50% and 86.25% accuracy in two evaluations, 1,565 and 1,605 output tokens, 9.42% and
10.12% of answers cut off at 4,096 tokens.

| Coefficient | Seed | Accuracy | Avg output tokens | Cut off | run_rate | chase_rate | milestone |
|---|---|---|---|---|---|---|---|
| 0 | 1 | 99.79% | 845 | 0.04% | 99.75% | 99.75% | 99.88% |
| 0 | 2 | 99.88% | 1,034 | 0.00% | 99.88% | 100.00% | 99.75% |
| 0 | 3 | 99.88% | 896 | 0.00% | 99.88% | 99.75% | 100.00% |
| 0.1 | 1 | 99.88% | 351 | 0.00% | 99.62% | 100.00% | 100.00% |
| 0.1 | 2 | 98.54% | 266 | 0.00% | 99.50% | 97.12% | 99.00% |
| 0.1 | 3 | 99.79% | 155 | 0.00% | 99.88% | 99.62% | 99.88% |
| 0.4 | 1 | 99.62% | 155 | 0.00% | 99.75% | 99.12% | 100.00% |
| 0.4 | 2 | 95.12% | 126 | 0.00% | 99.62% | 99.50% | 86.25% |
| 0.4 | 3 | 96.83% | 90 | 0.04% | 97.25% | 93.50% | 99.75% |
| 1.0 | 1 | 97.50% | 78 | 0.00% | 97.88% | 96.50% | 98.12% |
| 1.0 | 2 | 99.67% | 77 | 0.00% | 99.75% | 99.75% | 99.50% |
| 1.0 | 3 | 98.33% | 67 | 0.00% | 99.00% | 97.00% | 99.00% |

Means over the three seeds:

| Coefficient | Accuracy (min to max) | Avg output tokens (min to max) |
|---|---|---|
| 0 | 99.85% (99.79 to 99.88) | 925 (845 to 1,034) |
| 0.1 | 99.40% (98.54 to 99.88) | 257 (155 to 351) |
| 0.4 | 97.19% (95.12 to 99.62) | 124 (90 to 155) |
| 1.0 | 98.50% (97.50 to 99.67) | 74 (67 to 78) |

The earlier 100-step run with coefficient 0.4 (seed 42) scored 97.71% and 97.58% with 107 and 106 tokens.

Same-harness results for the two Qwen RLVR adapters and the throughput and energy measurements are in the job
outputs `nemotron-rhea/runs/qwen38-rlvr-1114/gym`, `qwen36-rlvr-1113/gym` and `nemorl-cricket-1124/gym-energy`
(`*_summary.json`, `energy.json`).

## Second task: GSM8K (2026-11-28)

Same model, recipe and harness; data from the original GSM8K release converted by `gsm8k/gsm8k_prepare.py`
(7,473 training problems; evaluation on all 1,319 test problems x 4 sampled answers = 5,276 answers). 60 steps of
64 questions x 8 answers on 4 nodes. Runs `gsm8k-c<coef>-s<seed>`, submitted with
`PREFIX=gsm8k RESUME=0 nemorl/sweep.sh "0 0.1 0.4" "1 2" 60` (resume jobs for coefficients 0 and 0.1 added later).

| Coefficient | Seed | Accuracy | Avg output tokens | Cut off | Answers per second | mWh per correct answer |
|---|---|---|---|---|---|---|
| Base model | | 91.91% | 776 | 6.05% | 11.0 | 38.9 |
| 0 | 1 | 95.92% | 451 | 1.00% | 13.2 | 28.8 |
| 0 | 2 | 95.53% | 253 | 0.09% | 17.1 | 19.5 |
| 0.1 | 1 | 96.11% | 201 | 0.17% | 20.1 | 15.3 |
| 0.1 | 2 | 95.85% | 174 | 0.11% | 22.4 | 12.9 |
| 0.4 | 1 | 94.37% | 88 | 0.00% | 25.4 | 9.6 |
| 0.4 | 2 | 95.68% | 101 | 0.00% | 27.2 | 9.5 |

Means over the two seeds: coefficient 0: 95.73%, 352 tokens; 0.1: 95.98%, 188 tokens; 0.4: 95.03%, 95 tokens.

## Answer repetition in two coefficient-0.4 runs (found 2026-11-29)

`sweep-c0.4-s2` (cricket) and `gsm8k-c0.4-s3` (GSM8K) often repeat the closing reasoning marker and the answer, for
example `...</think>3\nFinal answer: 3</think>3\nFinal answer: 3`. The evaluation server (vLLM with the `nemotron_v3`
reasoning parser) removes the markers, the copies run together ("Final answer: 33") and the exact check fails.
None of the other 14 adapters checked shows a single such answer.

| Run | NeMo Gym harness (parsed output) | Wrong answers that are the correct number doubled | Raw text, one answer per question (`nemotron/raw_probe.sbatch`) |
|---|---|---|---|
| `sweep-c0.4-s2` | 95.12% of 2,400 | 108 of 117 | 99.17% of 600 (job 179186) |
| `gsm8k-c0.4-s3` | 79.28% of 5,276 | 707 of 1,093 | 91.81% of 1,319 (job 179185) |

The training reward did not penalise the repetition (the training-side parser scored these answers as correct). In the
raw text of `gsm8k-c0.4-s3`, 1,318 of 1,319 answers contain "Final answer" more than once. So the low harness scores
are an output-format defect that appears under a length term, not wrong arithmetic; a served answer would still show
the repeated text.

## Extra seeds and adaptive baselines (2026-11-29)

Same recipe and harness as above. All runs had finished and been evaluated by 13:00 PST on 2026-11-29.

"Doubled" = wrong answers whose parsed number is the correct number written two or three times in a row (the answer
repetition described in the previous section). "If counted" = accuracy if those were scored as correct; it is an
estimate from the harness output, not a re-evaluation.

### Cricket (600 questions x 4 answers)

| Run | Setting | Accuracy | Avg tokens | Answers per second | mWh per correct | Doubled / wrong | If counted |
|---|---|---|---|---|---|---|---|
| `sweep-c0.1-s4` | fixed 0.1 | 98.46% | 192 | 15.3 | 15.7 | 0 / 37 | |
| `sweep-c0.1-s5` | fixed 0.1 | 99.75% | 278 | 13.2 | 20.4 | 0 / 6 | |
| `sweep-c0.4-s4` | fixed 0.4 | 99.38% | 200 | 15.7 | 14.9 | 0 / 15 | |
| `sweep-c0.4-s5` | fixed 0.4 | 99.29% | 129 | 17.3 | 11.0 | 0 / 17 | |
| `gated-c0.4-s1` | accuracy gate | 99.33% | 96 | 18.9 | 9.9 | 0 / 16 | |
| `gated-c0.4-s2` | accuracy gate | 98.92% | 83 | 20.5 | 9.8 | 0 / 26 | |
| `gated-c0.4-s3` | accuracy gate | 98.46% | 167 | 15.9 | 14.8 | 26 / 37 | 99.54% |
| `lagr-c0-s1` | target-length controller | 99.71% | 128 | 17.1 | 12.5 | 0 / 7 | |
| `lagr-c0-s2` | target-length controller | 99.17% | 90 | 18.6 | 11.0 | 0 / 20 | |
| `lagr-c0-s3` | target-length controller | 98.46% | 107 | 17.9 | 11.9 | 0 / 37 | |

Means on cricket with all seeds so far:

| Setting | Seeds | Accuracy (min to max) | Avg tokens |
|---|---|---|---|
| Fixed 0 | 3 | 99.85% (99.79 to 99.88) | 925 |
| Fixed 0.1 | 5 | 99.28% (98.46 to 99.88) | 248 |
| Fixed 0.4 | 5 | 98.05% (95.12 to 99.62) | 140 |
| Fixed 1.0 | 3 | 98.50% (97.50 to 99.67) | 74 |
| Accuracy gate (0.4 while step accuracy >= 95%) | 3 | 98.90% (98.46 to 99.33) | 115 |
| Target-length controller (target 256 tokens) | 3 | 99.11% (98.46 to 99.71) | 108 |

### GSM8K (1,319 questions x 4 answers)

| Run | Setting | Accuracy | Avg tokens | Answers per second | mWh per correct | Doubled / wrong | If counted |
|---|---|---|---|---|---|---|---|
| `gsm8k-c0-s3` | fixed 0 | 95.73% | 434 | 13.4 | 27.6 | 0 / 225 | |
| `gsm8k-c0.1-s3` | fixed 0.1 | 49.15% | 219 | 21.2 | 27.8 | 2,424 / 2,683 | 95.09% |
| `gsm8k-c0.4-s3` | fixed 0.4 | 79.28% | 119 | 25.9 | 12.2 | 707 / 1,093 | 92.68% |
| `gsm8k-gated-c0.4-s1` | accuracy gate | 95.32% | 189 | 20.1 | 14.1 | 0 / 247 | |
| `gsm8k-gated-c0.4-s2` | accuracy gate | 95.32% | 110 | 26.4 | 9.4 | 1 / 247 | |
| `gsm8k-lagr-c0-s1` | target-length controller | 95.53% | 189 | 20.9 | 14.6 | 0 / 236 | |
| `gsm8k-lagr-c0-s2` | target-length controller | 92.04% (4.28% cut off) | 507 | 12.0 | 31.1 | 0 / 420 | |

### Baselines

`NRL_PENALTY_MODE=gated`: the length term (coefficient 0.4) is applied only while the accuracy of the last 512
answers (one training step) is at least 95%; in the style of Short-RL (arXiv 2505.12284) and AALC (arXiv 2506.20160).
`NRL_PENALTY_MODE=lagrangian`: the coefficient starts at 0 and after each step moves by
0.02 x (mean tokens of correct answers - 256) / 256, clipped to [0, 2]; in the style of LEASH (ACL 2026).
Both are re-implementations inside `nemorl/gym/cricket_qa/app.py`, not the authors' code, and the thresholds were
not tuned. The controller history of every baseline run is in `nemo-rl/runs/<run>/penalty_state.json`.
On cricket the gate switched on within the first few steps; the target-length controller raised the coefficient to
about 0.8 to 0.9 and ended with answers of 83 to 121 tokens in training, well below its 256-token target.

Answer repetition now appears in four runs, all trained with a length term: `sweep-c0.4-s2`, `gsm8k-c0.1-s3`,
`gsm8k-c0.4-s3` and, mildly, `gated-c0.4-s3`. It appears in none of the six coefficient-0 runs and none of the three
evaluated target-length runs.

GSM8K baselines (two runs each): the accuracy gate gave 95.32% in both runs (189 and 110 tokens). The target-length
controller gave 95.53% at 189 tokens and 92.04% at 507 tokens: on GSM8K answers were already near the 256-token
target, the coefficient peaked at about 0.2 and fell back towards zero, and in the second run answers grew longer
again. The single doubled answer in `gsm8k-gated-c0.4-s2` (1 of 5,276) is not counted as answer repetition.

Compute for everything in this file: about 847 GPU-hours of training (212 node-hours) and 5 GPU-hours of evaluation.

GPU telemetry for all 35 training runs (pulled 2026-11-29, in `paper-report/data/*_extra.txt`): 3,184 job minutes,
849 GPU-hours by the GPU logs, and 451 kWh of GPU energy (cricket 22 runs, 281 kWh; GSM8K 13 runs, 170 kWh). Mean
power per GPU was 500 to 553 W in every run, utilisation 15 to 24%, and peak memory on one GPU 149 to 152 GiB (about
54% of its 279.8 GiB), so training energy follows run time. 13 runs include a short spare resume job with no training
steps (9 to 12 minutes, 1.0 to 1.4 kWh each); its time and energy are counted in the run.

## GPU utilisation tests (2026-11-30)

Short runs from scratch, cricket, coefficient 0.4, seed 1, 512 answers per step (64 questions x 8), no checkpoints.
`NRL_MB` is the micro-batch size for training and log-probabilities (token budget per micro-batch = NRL_MB x 6,144).
Step times are means over steps 2 onward (step 1 is warm-up). Reference: the first steps of `sweep-c0.4-s1`.
GPU readings are averages over samples with the model loaded, which include some start-up, so treat them as approximate.

| Run | Job | Nodes (GPUs) | NRL_MB | Steps | Step (s) | Generation | Log-probs | Training | Weight sync | GPU util | Power/GPU | Peak mem |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sweep-c0.4-s1 (reference) | 154060 | 4 (16) | 1 | 2-10 | 131.3 | 80.5 | 6.5 | 20.6 | 16.1 | 22% | 573 W | 149 GiB |
| util-4n-mb8 | 184876 | 4 (16) | 8 | 2-10 | 109.3 | 77.4 | 5.8 | 8.0 | 13.0 | 30% | 600 W | 211 GiB |
| util-1n-mb1 | 184877 | 1 (4) | 1 | 2-8 | 148.4 | 80.8 | 11.0 | 34.0 | 16.4 | 37% | 690 W | 158 GiB |
| util-1n-mb8 | 184878 | 1 (4) | 8 | 2-8 | 127.4 | 81.9 | 7.9 | 17.8 | 13.6 | 35% | 741 W | 222 GiB |

The reference over steps 2-8 is 135.6 s. Generation takes about 80 s per step on 4 GPUs and on 16: it is set by the
longest answers (up to 4,096 tokens), not by the number of engines. One node with NRL_MB=8 is as fast per step as four
nodes with NRL_MB=1, at about a quarter of the GPU-seconds (510 against 2,101 per step). Rewards and answer lengths
follow the reference run. These are early steps with long answers; the late, short-answer regime was not tested.

### Late steps (short answers)

Runs started from a copy of the step-60 checkpoint of `sweep-c0.4-s1` (`NRL_INIT_CKPT`) and ran steps 61-68 on one
node; answers are about 135 tokens. Means are over steps 63-68 (61-62 are slow after the restart). Reference: steps
52-60 of `sweep-c0.4-s1`. GPU utilisation is not given: the windows are a few minutes and mostly start-up.

| Run | Job | Nodes (GPUs) | NRL_MB | Step (s) | Generation | Log-probs | Training | Weight sync | GPU-seconds per step |
|---|---|---|---|---|---|---|---|---|---|
| sweep-c0.4-s1 (reference) | 154060 | 4 (16) | 1 | 39.2 | 14.8 | 1.3 | 4.1 | 13.2 | 627 |
| late-1n-mb8 | 185196 | 1 (4) | 8 | 40.2 | 12.2 | 1.3 | 3.7 | 16.5 | 161 |
| late-1n-mb1 | 185197 | 1 (4) | 1 | 46.8 | 11.7 | 2.7 | 8.8 | 18.3 | 187 |

One node with NRL_MB=8 matches four nodes per step also when answers are short, at about a quarter of the GPU-seconds.
Weight synchronisation is then the largest phase (about 41% of the step) and is 3 to 5 s slower on one node.
