# What a Length Penalty Buys: Accuracy, Tokens and Energy in Reinforcement Fine-Tuning of a Reasoning Model

**Technical report, 30 November 2026.**

## Abstract

Reducing output tokens can lower the serving cost of reasoning models, but the accuracy and energy trade-offs depend on the training and serving setup. We extend prior work on correctness-gated length rewards to a 30-billion-parameter hybrid Mamba-Transformer mixture-of-experts reasoning model, trained with GRPO and rank-32 LoRA on T20 cricket questions and GSM8K. Across 35 sweep runs and 5 control runs, we compare fixed coefficients, including zero, and two illustrative adaptive controllers. Under a common 4,096-token evaluation limit, training without an explicit length term raises cricket accuracy from 86.38% to 99.85% and GSM8K accuracy from 91.91% to 95.73%, while reducing output length by 42% and 51%. Token-budget controls separate two effects. With a 32,768-token limit the unadapted checkpoint reaches 95.83% on cricket and 95.85% on GSM8K. On GSM8K this matches the c = 0 adapters (difference -0.12 points, 95% interval -0.65 to 0.42), so the accuracy gain there is recovered by a larger budget and the benefit of training is the same accuracy at 0.30 times the tokens. On cricket the c = 0 adapters remain 4.0 points above the 32,768-token baseline (interval 3.1 to 5.0) at less than half the tokens. A concise-prompt instruction alone shortens outputs by 15%. On cricket, c = 0.1 yields 99.28% accuracy with 248 output tokens on average, versus 99.85% and 925 tokens at c = 0 (difference -0.56 points, interval -0.75 to -0.38). Relative to the unadapted checkpoint, this is a 6.4-fold token reduction and, at serving concurrency 64, a 5.1-fold reduction in measured GPU energy per correct answer; energy per answer changes by a factor of 2 to 3 between concurrencies of 16 and 128. Larger coefficients shorten outputs further, with non-monotone accuracy changes and wider observed seed ranges. The coefficient is specific to the group-standardised advantage used here: without that standardisation, c = 0.4 gives 215 tokens instead of 88 on GSM8K (one seed). Four adapters show substantial answer repetition. On identical raw outputs the training-side parser scores them at 92 to 95% on GSM8K and above 99% on cricket, while the serving parser scores the same text between 2% and 99% depending on the checkpoint; an unchanged rerun of one affected setting did not repeat. Finally, merging and synchronising weights becomes a major fixed training cost in this implementation. Energy findings apply to the measured hardware and serving concurrency.

## 1. Introduction

Reasoning models can be expensive to serve because of their long outputs. On the two tasks studied here, the unadapted checkpoint generates about 1,600 output tokens per cricket question and 780 per GSM8K problem. Under the 4,096-token limit, 9.77% and 6.05% of answers, respectively, are truncated. Reducing output length while preserving accuracy within a deployment budget is therefore useful. Tokens are a proxy for compute; measured throughput and energy also depend on batching, hardware utilisation and fixed overheads.

Reinforcement learning with verifiable rewards and length penalties is an established approach. Arora and Zanette [15] already study a correctness-gated length reward, coefficient sweeps including zero, and multiple seeds. We extend that empirical design to a hybrid Mamba-MoE checkpoint and a cricket task alongside GSM8K, adding token-budget and concise-prompt baselines for the unadapted checkpoint, a control without advantage standardisation, measured GPU energy at several serving concurrencies, a serving-parser failure investigation on identical outputs, and training-system profiling.

The main contributions are empirical extensions and measurements in this setting:

1. A multi-seed evaluation of training with no explicit length term, with token-budget and concise-prompt baselines for the unadapted checkpoint that separate budget effects from other gains.
2. Accuracy, output-token, throughput and GPU-energy measurements for fixed coefficients on two numeric-answer tasks, extending an existing experimental design [15] to this model and hardware, with question-level bootstrap intervals and a control that removes the group standardisation of the advantage.
3. Illustrative accuracy-gated and target-length controllers implemented in the same environment, with explicit differences from the published methods that inspired them.
4. A documented reward and serving-parser mismatch involving repeated answers, measured by scoring identical raw outputs through the training and serving parsers, with an unchanged rerun and a format-aware reward as controls.
5. A profile of training time, GPU utilisation, memory, power and energy, including the fixed cost of merging and synchronising weights in this implementation.

Additional single-run architecture results are reported as exploratory context in Section 4.8; they do not establish that the coefficient trade-off generalises across models.

We do not propose a new reward or optimisation method. The correctness-gated linear length reward follows prior work [15]; the contribution is its empirical characterisation in this setting.

## 2. Related work

Closest comparison. Arora and Zanette [15] evaluate the same family of correctness-gated length rewards, sweep coefficients including zero over three seeds, and report GSM8K and harder reasoning benchmarks. Their normalisation ablation and analysis of loss aggregation are directly relevant to interpreting our results. Our study extends this line of work rather than claiming the reward, zero-penalty control or coefficient sweep as new methods.

Length control and optimisation. Short-RL [1], now titled Shorten After You’re Right, gates length pressure using accuracy; AALC [2] uses validation accuracy and a scheduled penalty. Powered Length Penalty [3] aims to preserve reasoning on harder problems. Fatemi et al. [4] analyse verbosity through the RL loss and propose a brief second training phase. LEASH [5] uses a constrained objective with a primal-dual coefficient update. DDCA [6] forms length advantages within correct responses and scales them by group pass rate. Thinking Fast and Right [7] adaptively adjusts the accuracy-length reward trade-off. DLER [16] combines batch-wise normalisation, higher clipping, dynamic sampling and truncation; its combined results do not identify normalisation alone as the explanation for our sweep.

Reinforcement learning and distillation. Kim et al. [8] distinguish single-sample accuracy from broader capability measured with pass@k. Zhao et al. [9] derive an on-policy supervised approach using self-generated responses filtered for correctness and conciseness. Our historical distilled-trace comparison uses a different model and scoring script and is contextual, not a controlled comparison of RL against supervised training.

Energy and systems. EE-RL [10] controls GPU frequencies separately for generation and training during RL post-training. It is not an inference-energy study. Our measurements cover GPU energy for training and serving at one operating point; they do not evaluate frequency control or establish hardware-independent savings.

Building blocks. GRPO [11], LoRA [12], GSM8K [13], vLLM [14].

## 3. Experimental set-up

### 3.1 Model

nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16: a reasoning model with about 30 billion parameters, about 3 billion of them active per token, combining Mamba state-space layers, Transformer attention layers and mixture-of-experts feed-forward blocks (52 blocks: 23 Mamba, 23 mixture-of-experts feed-forward, 6 attention; hidden size 2,688; 128 routed experts with 6 used per token). The model writes its reasoning, then a closing marker </think>, then the answer. We train only a rank-32 LoRA adapter (alpha 64, about 95 MB) on the attention projections, the Mamba input projections and the shared-expert projections. The base weights do not change. Throughout this report, "base model" means this checkpoint before our adapter training, not a claim that the checkpoint has had no prior post-training.

### 3.2 Tasks and data

- Cricket. Balab2021/CricketData-T20-Reasoning-Qwen3.8-Full (public on Hugging Face): about 500,000 questions built from T20 match records (458,702 for training, 41,298 for testing). Each question gives a match situation and asks for one number: current run rate, required run rate in a chase, or a milestone such as balls needed to reach a score. We evaluate on 600 held-out questions, 200 of each kind. The dataset also contains distilled reasoning traces; we do not use them. The cricket evaluation is in-distribution with respect to the question generator; it does not establish transfer to new question templates or unseen match distributions.
- GSM8K. 7,473 training and 1,319 test problems from the original release [13]; we evaluate on all 1,319.

In both tasks the system prompt asks for step-by-step work followed by `Final answer: <number>`. A program extracts the last such number after the closing reasoning marker and compares it with the reference (exactly for integers, to two decimals for rates).

Dataset provenance. The cricket dataset is Balab2021/CricketData-T20-Reasoning-Qwen3.8-Full, revision ad669766ef046c8ccc5330d077c77118b692ec00, built from the ball-by-ball records of 1,842 T20 International matches in Valarmathy/CricketData (revision a2518e9db3bd6e745dabc645a423eed6f053207f, CC0-1.0); the derived dataset is published as CC0-1.0. The split is by match: all questions of a match are in one split, and the 600 evaluation questions (the dataset's eval split, 200 per category) come from 177 matches that contribute no training question. Questions are generated from templates, so different matches can produce questions with the same structure; no near-duplicate filtering was applied. Question ids are recorded with every answer.

### 3.3 Training

We use GRPO as implemented in NVIDIA NeMo RL (commit a03ffa1; Automodel 0.6.1 backend, commit b916107; torch 2.14.0; transformers 5.16.1), with generation by vLLM 0.33 on the same GPUs as the trainer and rewards from a NeMo Gym environment (commit 9e2e5d0). The base model is pinned to revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9. Each step samples 64 questions and 8 answers per question (512 answers) at temperature 1.0 and top-p 0.95, with at most 4,096 new tokens. Each sweep run has 60 steps, comprising 3,840 prompt draws and 30,720 sampled answers; these counts do not by themselves establish the number of unique questions. Optimiser: AdamW with learning rate 1e-4, betas (0.9, 0.999), epsilon 1e-8 and no weight decay; the learning rate rises linearly from 0.1 to 1 times its value over the first 10 steps and is constant afterwards; gradient-norm clipping at 1.0; ratio clipping 0.2; no KL penalty. One optimiser step is taken per training step over all 512 answers. After every step the LoRA weights are merged and pushed to the generation engines.

Reward. Following the correctness-gated linear reward family in [15], let L be the number of generated output tokens and I be 1 for a finished, correct answer and 0 otherwise:

    r = I * (1 - c * L / 4096).                                      (1)

The coefficient c is fixed within each fixed-coefficient run. With c = 0, this is the binary correctness reward. The length term applies only to finished, correct outputs. The denominator 4,096 is the training token limit. At c = 1, reward approaches zero as a correct output approaches that limit; if a controller uses c > 1, sufficiently long correct outputs can receive negative reward. This reward does not guarantee positive reward for every correct answer across the full controller range.

Illustrative adaptive controllers. These are our implementations inspired by prior work, with untuned thresholds; they are not reproductions of the published algorithms:

- Accuracy-gated, inspired by [1, 2]: c = 0.4 when the previous step’s 512 training answers have accuracy at least 95%, and c = 0 otherwise. This uses a previous-training-batch signal, not AALC’s validation-accuracy schedule.
- Target-length controller, inspired by the constraint-based idea in [5]: c starts at 0; after each step, c is updated to clip(c + 0.02 * (mean length of correct answers - 256) / 256, 0, 2). The correct-only length statistic, fixed gain and coefficient bounds define our variant; they should not be interpreted as the published LEASH update.

Controller details: the coefficient is updated after every 512 scored answers (one step). The accuracy gate starts closed (c = 0). If a window contains no correct answer, the target-length controller takes the mean length as 4,096, so its coefficient rises. Controller state is kept across resumed jobs.

Advantage and loss. The following is taken from the saved configuration of every run and the NeMo RL source. For each question the 8 sampled answers form a group. The baseline of an answer is the leave-one-out mean reward of the other 7 answers, and the advantage is reward minus baseline. With reward normalisation on (all sweep runs) the advantage is then divided by the group's leave-one-out reward standard deviation plus 1e-6; groups whose rewards are all equal are left undivided (their advantages are zero). There is no batch-level scaling, advantage clipping, reward scaling, dynamic sampling or overlong filtering. The policy loss is the clipped-ratio objective with importance-sampling correction, summed over valid generated tokens and divided by the number of valid generated tokens in the whole step (all 512 answers, all workers): a global token mean.

Because the group standard deviation is divided out, a group in which every answer is correct has its length differences rescaled to unit size whatever the coefficient. The coefficient is therefore not a calibrated measure of length pressure in this setup; Section 4.9 tests this with the division removed. The loss already uses the global valid-token reduction, so a separate loss-aggregation control would duplicate the original setting and was not run.

Seeds. The run seed sets the Python, NumPy and PyTorch generators (adapter initialisation) and the order of training questions. Generation sampling in the vLLM workers is seeded by worker placement, not by the run seed, so two runs with the same seed are not guaranteed to follow the same trajectory (Section 4.5 gives an example).

Parsers. Training used NeMo RL's nano_v3 reasoning parser on vLLM 0.33, which treats everything after the first closing reasoning marker as the answer. Evaluation used the nemotron_v3 parser built into vLLM 0.31. The answer extraction and comparison code applied after the parser is identical in both.

Runs. Cricket: c = 0 and 1.0 with three seeds, c = 0.1 and 0.4 with five seeds, each baseline with three seeds (22 runs). GSM8K: c = 0, 0.1 and 0.4 with three seeds, each baseline with two seeds (13 runs). In total, 6 runs use c = 0, 19 use a fixed positive c, and 10 use adaptive controllers (5 per controller). Seed counts differ across settings: seeds 1 to 3 on cricket and seeds 1 and 2 on GSM8K were run first, and seeds 4 and 5 for c = 0.1 and 0.4 on cricket and seed 3 on GSM8K were added after the first results had been inspected, so the seed counts were not fixed in advance. Five control runs on GSM8K (60 steps, same recipe) are reported separately from this 35-run sweep: c = 0, 0.1 and 0.4 with seed 1 and the group standard-deviation division removed; an unchanged rerun of c = 0.4 with seed 3; and c = 0.4 with seed 3 and a format-aware reward (Sections 4.5 and 4.9).

### 3.4 Evaluation

Common harness for the main evaluations: NeMo Gym 0.7.0 with vLLM 0.31 serving the base model and the adapter as a LoRA module on one GPU, 64 concurrent requests, 4 sampled answers per question at temperature 1.0 and top-p 0.95, at most 4,096 output tokens. This gives 2,400 answers per cricket evaluation and 5,276 per GSM8K evaluation. We report accuracy (share of answers that are finished and correct), mean output tokens, the share cut off by the token limit, answers per second, and energy per correct answer. Accuracy is the average success rate of individual sampled answers, not majority-vote accuracy or pass@4. The four answers to each question share the same prompt and must not be treated as independent questions when estimating uncertainty. Reported seed ranges are descriptive, not confidence intervals. Final sweep checkpoints are evaluated after 60 steps; no held-out convergence or checkpoint-selection study is reported.

Energy. We sample the power of the serving GPU every 15 seconds and multiply the mean by the duration of the evaluation. The duration includes harness start-up, which penalises short runs, and the figure includes idle power (about 490 to 520 W with the model loaded). Training energy is the sum over all 16 GPUs of a run's training jobs. For each evaluation, energy per answer is E/N and energy per correct answer is E/N_correct, with E measured over the same evaluation window. Thus E/N = (E/N_correct) * accuracy when accuracy is a fraction. Both quantities are computed per run and then averaged over seeds; multiplying two setting means does not generally recover mean energy per answer. The sweep has a single evaluation per adapter at a single concurrency, which does not quantify repeatability or establish optimal serving utilisation; Section 4.6 adds repeat measurements that read the GPU's cumulative energy counter every second at concurrencies 16, 64 and 128.

Uncertainty. Intervals are 95% percentile intervals from 10,000 bootstrap replicates (analysis seed 20261130) that resample question ids and carry the four answers of a question together; on cricket, questions are resampled within the three categories. All runs of a task use the same question resamples, so differences are paired. The intervals are conditional on the evaluated checkpoints; variation between training seeds is reported separately as the range over seeds.

Control evaluations. The unadapted checkpoint was also evaluated with limits of 16,384 and 32,768 output tokens and, at 4,096 tokens, with one sentence appended to the system prompt: "Keep your reasoning concise and avoid repeating calculations or verification; end with exactly one line in the form Final answer: <number>." The sentence was fixed before the run and not tuned. For the parser replay of Section 4.5, raw outputs with reasoning markers intact were collected without a server-side reasoning parser, four per question, with a fixed per-answer sampling-seed schedule.

### 3.5 Hardware and compute

All runs used a cluster of NVIDIA Vera Rubin GPUs: 4 GPUs per node with 286,524 MiB (279.8 GiB) each, Arm (aarch64) CPUs with 352 cores per node, scheduled with Slurm. Each training run used 4 nodes (16 GPUs, 4,477 GiB of GPU memory); each evaluation used one GPU. The 35 training runs took 847 GPU-hours (212 node-hours) and 451 kWh of GPU energy; all evaluations together took about 5 GPU-hours. The five control runs took a further 132 GPU-hours and 68 kWh, and the control evaluations, raw-output collection and rescoring about 25 one-node jobs.

## 4. Results

### 4.1 Training without an explicit length term improves budgeted accuracy

With c = 0, cricket accuracy rises from 86.38% to 99.85% (three seeds, 99.79 to 99.88) and GSM8K accuracy from 91.91% to 95.73% (three seeds, 95.53 to 95.92). The share of answers cut off by the token limit falls from 9.77% to at most 0.04% on cricket and from 6.05% to at most 1.12% on GSM8K. Answers also become shorter with no length term: 925 tokens against 1,585 on cricket (42% fewer) and 380 against 776 on GSM8K (51% fewer). These gains are measured under a common 4,096-token limit. Recovering truncated answers could explain a substantial share of the accuracy increase; Table 1 and Figure 1 test this by evaluating the unadapted checkpoint with larger token limits and with a concise-prompt instruction. The shortening is a property of the complete c = 0 training setup: reward for finishing and loss-aggregation effects are competing explanations [4, 15]. No causal attribution to the correctness reward alone is established.

**Table 1. Unadapted checkpoint under four conditions and the c = 0 adapters (same questions, 4 answers each, concurrency 64). Brackets: 95% question-bootstrap interval. The cricket base row is the mean of two evaluations.**

| Condition | Cricket accuracy % (95% interval) | Tokens | Cut off % | GSM8K accuracy % (95% interval) | Tokens | Cut off % |
|---|---|---|---|---|---|---|
| Unadapted, 4,096 tokens (original) | 86.38 (84.75-87.98) | 1,585 | 9.77 | 91.91 (90.54-93.16) | 776 | 6.05 |
| Unadapted, concise prompt, 4,096 | 89.04 (87.38-90.67) | 1,348 | 5.83 | 93.27 (92.00-94.45) | 659 | 4.09 |
| Unadapted, 16,384 tokens | 94.92 (93.75-96.00) | 1,926 | 0.54 | 95.26 (94.18-96.27) | 1,143 | 1.48 |
| Unadapted, 32,768 tokens | 95.83 (94.88-96.75) | 1,954 | 0.04 | 95.85 (94.84-96.76) | 1,287 | 0.34 |
| c = 0 adapters, 4,096 (3 seeds) | 99.85 (99.74-99.93) | 925 | 0.01 | 95.73 (94.81-96.58) | 380 | 0.74 |

![Figure 1. Accuracy against mean output tokens per answer (log scale) for the unadapted checkpoint under the four conditions of Table 1 (black markers, labelled) and every trained adapter with a fixed coefficient (one marker per run; colour gives c).](figures/fig_controls.svg)

*Figure 1. Accuracy against mean output tokens per answer (log scale) for the unadapted checkpoint under the four conditions of Table 1 (black markers, labelled) and every trained adapter with a fixed coefficient (one marker per run; colour gives c). (a) Cricket. (b) GSM8K; the two repetition-affected runs lie below the plotted range.*

The controls in Table 1 and Figure 1 separate budget effects from other effects. On GSM8K, raising the limit to 32,768 tokens brings the unadapted checkpoint to 95.85%, indistinguishable from the c = 0 adapters (difference -0.12 points, interval -0.65 to 0.42). The GSM8K accuracy gain reported at 4,096 tokens is therefore what a larger budget also delivers; what training adds is the same accuracy at 0.30 times the tokens (380 against 1,287), inside the 4,096-token budget. On cricket the picture differs: with almost no truncation at 32,768 tokens (0.04%) the unadapted checkpoint reaches 95.83%, and the c = 0 adapters are 4.01 points higher (interval 3.08 to 5.00) at 0.47 times the tokens. About 9.5 of the 13.5 points gained on cricket at 4,096 tokens can be obtained with a larger budget; the remaining 4 points cannot. The cricket evaluation is in-distribution with respect to the question generator, so this remainder may reflect task-specific adaptation and is not evidence of a general reasoning gain. The concise-prompt instruction recovers a small part of the shortening (15% fewer tokens on both tasks, +2.7 and +1.4 points) and does not approach the adapters. These comparisons are paired by question but not by sampled generation, so no claim is made about which individual truncated answers are recovered. Recovered truncation thus accounts for the GSM8K accuracy gain and for about two thirds of the cricket gain.

### 4.2 Fixed coefficients shorten outputs with variable accuracy

**Table 2. Cricket, fixed length coefficient (600 questions x 4 answers; mean over seeds, range in brackets).**

| Setting | Seeds | Accuracy % | Output tokens | Answers/s | mWh per correct answer |
|---|---|---|---|---|---|
| Base model | - | 86.38 | 1,585 | 5.01 | 94.73 |
| c = 0 | 3 | 99.85 (99.79-99.88) | 925 (845-1,034) | 6.67 | 54.22 |
| c = 0.1 | 5 | 99.28 (98.46-99.88) | 248 (155-351) | 14.48 | 18.47 |
| c = 0.4 | 5 | 98.05 (95.12-99.62) | 140 (90-200) | 16.94 | 12.57 |
| c = 1.0 | 3 | 98.50 (97.50-99.67) | 74 (67-78) | 20.74 | 9.59 |

Figure 2 shows the individual runs behind Table 2, together with the adaptive baselines of Section 4.4.

![Figure 2. Cricket: held-out accuracy against mean output tokens per answer for the 22 adapters, one marker per run (600 questions x 4 answers each).](figures/fig1_cricket_accuracy_tokens.svg)

*Figure 2. Cricket: held-out accuracy against mean output tokens per answer for the 22 adapters, one marker per run (600 questions x 4 answers each). Colour and marker shape give the setting: fixed length coefficient c = 0, 0.1, 0.4 or 1.0, the accuracy-gated baseline, or the target-length controller. (a) The accuracy axis is zoomed to 94.6-100.2%; the token axis is logarithmic. (b) A second panel shows the same runs on full axes together with the base model (cross; 86.38%, 1,585 tokens); the dashed box is the range of panel (a). All points are harness scores; the lowest point (c = 0.4, 95.12%) is the run with answer repetition (Section 4.5).*

Relative to c = 0, c = 0.1 has 0.56 percentage points lower accuracy (95% interval 0.38 to 0.75, Table 4) for 3.7 times fewer tokens. Against the base model it gives 6.4 times fewer tokens, 2.9 times the throughput and 5.1 times less energy per correct answer. Coefficients of 0.4 and 1.0 reach 11 and 21 times fewer tokens than the base model and 7.5 and 9.9 times less energy, at a cost of 1.8 and 1.35 points against c = 0. The range between seeds grows from 0.09 points using the rounded table endpoints at c = 0 to 1.42 at 0.1, 4.50 at 0.4 and 2.17 at 1.0. With three to five seeds the ranges of 0.4 and 1.0 overlap and cannot be ranked. Part of the low end at c = 0.4 is the answer repetition of Section 4.5: counting those answers as correct, the c = 0.4 mean would be 98.95% (an estimate, not a re-evaluation). Accuracy is not monotone in c: the c = 1.0 mean exceeds the c = 0.4 mean. These small-seed results do not establish a statistically resolved ordering. Repetition-related errors contribute to the observed seed spread, so it should not all be attributed to optimisation instability.

**Table 3. Cricket: question-bootstrap intervals, seed ranges and energy per answer for the settings of Tables 2 and 7. Energy values are means over seeds of per-run values.**

| Setting | Seeds | Accuracy % (95% interval) [seed range] | Output tokens | mWh per answer | mWh per correct answer |
|---|---|---|---|---|---|
| Base model | 2 evals | 86.38 (84.75-87.98) | 1,585 | 81.71 | 94.73 |
| c = 0 | 3 | 99.85 (99.74-99.93) [99.79-99.88] | 925 | 54.14 | 54.22 |
| c = 0.1 | 5 | 99.28 (99.11-99.44) [98.46-99.88] | 248 | 18.34 | 18.47 |
| c = 0.4 | 5 | 98.05 (97.77-98.31) [95.12-99.62] | 140 | 12.33 | 12.57 |
| c = 1.0 | 3 | 98.50 (98.01-98.93) [97.50-99.67] | 74 | 9.45 | 9.59 |
| Accuracy-gated 0.4 | 3 | 98.90 (98.60-99.18) [98.46-99.33] | 116 | 11.38 | 11.52 |
| Target-length controller | 3 | 99.11 (98.87-99.33) [98.46-99.71] | 108 | 11.71 | 11.81 |

**Table 4. Paired differences between settings (setting means, shared question resamples). Token ratio = first setting / second.**

| Comparison (cricket unless stated) | Accuracy difference, points (95% interval) | Token ratio |
|---|---|---|
| c = 0 minus base | +13.47 (11.87 to 15.09) | 0.58 |
| c = 0.1 minus c = 0 | -0.56 (-0.75 to -0.38) | 0.27 |
| c = 0.4 minus c = 0 | -1.80 (-2.08 to -1.53) | 0.15 |
| c = 1.0 minus c = 0 | -1.35 (-1.83 to -0.90) | 0.08 |
| c = 1.0 minus c = 0.4 | +0.45 (-0.09 to 0.95) | 0.53 |
| Accuracy-gated minus fixed 0.4 | +0.85 (0.48 to 1.23) | 0.83 |
| Target-length minus fixed 0.4 | +1.06 (0.73 to 1.38) | 0.77 |
| Accuracy-gated minus fixed 0.1 | -0.38 (-0.72 to -0.05) | 0.47 |
| Target-length minus fixed 0.1 | -0.17 (-0.45 to 0.10) | 0.44 |
| GSM8K: c = 0 minus base | +3.82 (2.99 to 4.71) | 0.49 |

The intervals are conditional on the evaluated checkpoints; in every setting with a length term the range over seeds is the larger source of variation. For these checkpoints the 0.56-point cost of c = 0.1 against c = 0 is resolved at the question level, while c = 1.0 against c = 0.4 is not. The adaptive controllers' higher accuracy than fixed 0.4 is resolved for these checkpoints, but the comparison includes the repetition-affected fixed-0.4 run and unmatched token counts, so the caution of Section 4.4 stands. The cricket base accuracy and tokens are means of two evaluations (86.50% and 86.25%); energy was recorded in one of them.

### 4.3 GSM8K results and repetition sensitivity

**Table 5. GSM8K (1,319 questions x 4 answers). All-run means retain every seed; clean means exclude the affected repetition run. Token and energy means include all seeds. Clean accuracy is a diagnostic subset, not the primary deployment result.**

| Setting | Seeds | Accuracy % by seed | Mean accuracy %all / clean | Output tokens | mWh per correct answer |
|---|---|---|---|---|---|
| Base model | - | 91.91 | 91.91 / — | 776 | 38.90 |
| c = 0 | 3 | 95.92, 95.53, 95.74 | 95.73 / 95.73 | 380 | 25.28 |
| c = 0.1 | 3 | 96.11, 95.85, 49.15 | 80.37 / 95.98 (2) | 198 | 18.66 |
| c = 0.4 | 3 | 94.37, 95.68, 79.28 | 89.78 / 95.02 (2) | 103 | 10.46 |

Figure 3 shows the individual GSM8K runs, including the adaptive baselines of Section 4.4.

![Figure 3. GSM8K: test accuracy against mean output tokens per answer for the 13 adapters and the base model (cross; 91.91%, 776 tokens), 1,319 questions x 4 answers each; the token axis is logarithmic.](figures/fig2_gsm8k_accuracy_tokens.svg)

*Figure 3. GSM8K: test accuracy against mean output tokens per answer for the 13 adapters and the base model (cross; 91.91%, 776 tokens), 1,319 questions x 4 answers each; the token axis is logarithmic. Colour and marker shape give the setting. Filled markers are harness scores. For the two runs with answer repetition (c = 0.1 and c = 0.4, seed 3) a hollow marker joined to the harness score by a dashed line shows the estimate with doubled answers counted as correct. (a) Full accuracy range, 45 to 100%. (b) The same data zoomed to 91-97%: the harness scores of the two affected runs (49.15% and 79.28%) lie below this panel, so only their estimates appear.*

Across runs without substantial repetition, accuracy improves by approximately 2.5 to 4.2 percentage points over the base model. Clean setting means differ by less than one percentage point; Table 6 gives question-level intervals, and no equivalence is claimed. All-run mean output lengths fall by 51%, 75% and 87% at c = 0, 0.1 and 0.4. Remaining errors in clean runs are not explained solely by truncation. The third seeds at c = 0.1 and c = 0.4 are affected by repetition, reducing the corresponding all-run harness means to 80.37% and 89.78%.

**Table 6. GSM8K: question-bootstrap intervals, seed ranges and energy per answer. All seeds retained.**

| Setting | Seeds | Accuracy % (95% interval) [seed range] | Output tokens | mWh per answer | mWh per correct answer |
|---|---|---|---|---|---|
| Base model | 1 eval | 91.91 (90.54-93.16) | 776 | 35.75 | 38.90 |
| c = 0 | 3 | 95.73 (94.81-96.58) [95.53-95.92] | 380 | 24.21 | 25.28 |
| c = 0.1 | 3 | 80.37 (79.47-81.22) [49.15-96.11] | 198 | 13.58 | 18.66 |
| c = 0.4 | 3 | 89.78 (88.76-90.74) [79.28-95.68] | 103 | 9.30 | 10.46 |
| Accuracy-gated 0.4 | 2 | 95.32 (94.32-96.24) [95.32-95.32] | 149 | 11.18 | 11.73 |
| Target-length controller | 2 | 93.78 (92.68-94.81) [92.04-95.53] | 348 | 21.25 | 22.81 |

### 4.4 Illustrative adaptive controllers

**Table 7. Cricket, illustrative adaptive controllers and fixed coefficients. These are unmatched-token comparisons with untuned controller settings; seed ranges are descriptive.**

| Setting | Seeds | Accuracy % | Output tokens | Answers/s | mWh per correct answer |
|---|---|---|---|---|---|
| Fixed c = 0.1 | 5 | 99.28 (98.46-99.88) | 248 (155-351) | 14.48 | 18.47 |
| Fixed c = 0.4 | 5 | 98.05 (95.12-99.62) | 140 (90-200) | 16.94 | 12.57 |
| Accuracy-gated 0.4 | 3 | 98.90 (98.46-99.33) | 116 (83-167) | 18.43 | 11.52 |
| Target-length controller | 3 | 99.11 (98.46-99.71) | 108 (90-128) | 17.89 | 11.81 |

On cricket both adaptive methods reach fewer tokens than fixed 0.4 at a higher mean accuracy, and close to the accuracy of fixed 0.1 at less than half its tokens. This does not establish adaptive superiority: the settings are not matched for output length and the means include repetition-affected runs. Excluding the affected runs gives approximately 98.78% for fixed c = 0.4 and 99.12% for the gated controller, versus 99.11% for the target controller; these subset means are diagnostic and do not resolve a ranking. The gate opened after 8 to 9 steps and stayed open for 51 to 53 of 60 steps, so the gated runs behave like fixed 0.4 with a delayed start. The target-length controller raised its coefficient to 0.77 to 0.92 by steps 18 to 19, by which point answers were already below the 256-token target; the coefficient then fell slowly and answers ended at 90 to 128 tokens, well below the target. Figure 4 shows the coefficient and the answer length step by step.

![Figure 4. Adaptive baselines on cricket, three seeds each, over the 60 training steps.](figures/fig3_adaptive_baselines.svg)

*Figure 4. Adaptive baselines on cricket, three seeds each, over the 60 training steps. (a) Target-length controller: length coefficient after each step; line style gives the seed. (b) The same three runs: mean output tokens of the correct answers of each step (log scale), with the 256-token target as a dashed line. (c) Accuracy-gated runs: the steps at which the gate was open and the coefficient was 0.4 (filled) or closed and the coefficient was 0 (white), one row per seed.*

On GSM8K (two runs each) the gated method scored 95.32% and 95.32% (189 and 110 tokens). The controller scored 95.53% at 189 tokens and 92.04% at 507 tokens: answers were already near the target, the coefficient peaked near 0.2 and fell back towards zero, and in the second run answers grew longer again. On this task neither adaptive method shows an advantage over a small fixed coefficient.

### 4.5 A failure mode: answer repetition

Four of the 35 adapters show substantial answer repetition. We use "repetition" here for output that repeats the closing reasoning marker and final-answer segment; Table 8 separately counts the diagnostic subset of wrong parsed numbers equal to two or three concatenated copies of the reference number. An example is

    ... Output 3.</think>3\nFinal answer: 3</think>3\nFinal answer: 3</think>3\nFinal answer: 3

The evaluation server's reasoning parser removes the markers, the copies run together ("Final answer: 33"), and the exact check marks the answer wrong.

**Table 8. Runs with answer repetition. "Doubled" counts wrong answers whose parsed number is the correct number written two or three times in a row. "Estimate" counts those as correct. "Raw text" is a separate check without the server's reasoning parser, one answer per question. "Other wrong" is wrong minus doubled; it is a residual count, not a classification of the cause of those errors.**

| Run | Setting | Harness accuracy % | Doubled / wrong | Estimate % | Raw text % | Other wrong |
|---|---|---|---|---|---|---|
| Cricket, seed 2 | fixed c = 0.4 | 95.12 | 108 / 117 | 99.62 | 99.17 (600 answers) | 9 |
| Cricket, seed 3 | accuracy-gated 0.4 | 98.46 | 26 / 37 | 99.54 | not run | 11 |
| GSM8K, seed 3 | fixed c = 0.1 | 49.15 | 2,424 / 2,683 | 95.09 | not run | 259 |
| GSM8K, seed 3 | fixed c = 0.4 | 79.28 | 707 / 1,093 | 92.68 | 91.81 (1,319 answers) | 386 |

Figure 5 shows the three scores of Table 8 side by side and the mechanism of the failure.

![Figure 5. Answer repetition.](figures/fig4_answer_repetition.svg)

*Figure 5. Answer repetition. (a) Accuracy of the four affected adapters under three measures: the harness score (4 answers per question), the estimate with doubled answers counted as correct, and the raw-text check without the server's reasoning parser (1 answer per question; run for two of the four adapters, "not run" for the others). Bars start at zero; numbers above the bars are the values of Table 8. (b) Schematic of the failure with the recorded example: the adapter repeats the closing reasoning marker and the answer, the server's parser removes the markers, the copies run together into "Final answer: 33", and the exact check marks the answer wrong.*

The four substantial cases were observed among the 29 runs that used length pressure: 3 of 19 fixed-positive-coefficient runs and 1 of 5 gated runs. None of the 6 c = 0 runs or 5 target-controller runs showed substantial repetition. One additional run has a single such answer among 5,276 and is reported separately from these four cases. These counts are descriptive and do not establish that a length term causes repetition. In the raw GSM8K c = 0.4 probe, 1,318 of 1,319 outputs contain "Final answer" more than once. The training parser accepted repeated answers that the serving parser mishandled. On cricket this particularly affects whole-number answers. Both affected GSM8K runs use seed 3; an unchanged rerun of one of them did not repeat (Table 10), so the seed does not determine the outcome.

The demonstrated issue is a reward-specification and parser-consistency failure. Adjusted estimates do not establish recovery of the underlying reasoning accuracy: the GSM8K c = 0.4 run retains 386 non-doubled errors out of 5,276 answers (7.3%), and its separate raw-text probe scores 91.81%. The probes use one answer per question rather than the harness’s four and are not paired rescoring of identical generations; the replay below provides that comparison.

Replay through both parsers. To compare the parsers on identical text, raw outputs were collected once per adapter and checkpoint (Section 3.4) and scored through the serving parser and the training parser, followed by the same answer check (Table 9). These are new samples, not a rescoring of the original generations, which were not saved with markers.

**Table 9. Identical raw outputs (4 per question) scored through the serving parser (nemotron_v3, vLLM 0.31) and the training parser (nano_v3, vLLM 0.33). "Doubled" as in Table 8. Checkpoints at steps 50, 55 and 60 are the only ones kept.**

| Adapter | Serving parser %, steps 50 / 55 / 60 | Training parser %, steps 50 / 55 / 60 | Correct only under training parser | Doubled | Outputs with more than one closing marker |
|---|---|---|---|---|---|
| Cricket c = 0.4, seed 2 | 95.92 / 95.88 / 93.54 | 99.21 / 99.21 / 99.46 | 79 / 80 / 142 | 78 / 80 / 139 | 147 / 124 / 326 of 2,400 |
| Cricket gated 0.4, seed 3 | 99.08 / 98.21 / 98.46 | 99.08 / 99.71 / 99.67 | 0 / 36 / 29 | 0 / 26 / 21 | 0 / 1,311 / 1,471 of 2,400 |
| GSM8K c = 0.1, seed 3 | 83.51 / 30.76 / 48.48 | 95.45 / 94.96 / 95.11 | 630 / 3,387 / 2,460 | 629 / 3,386 / 2,458 | 5,276 of 5,276 at each step |
| GSM8K c = 0.4, seed 3 | 1.86 / 16.77 / 79.47 | 93.33 / 92.38 / 92.78 | 4,826 / 3,989 / 702 | 4,748 / 3,958 / 699 | 5,275 / 5,276 / 5,276 of 5,276 |
| GSM8K c = 0, seed 3 (control) | 96.13 / 95.96 / 95.74 | identical | 0 | 0 | 0 |

No answer in any collection is correct under the serving parser and wrong under the training parser, and the two parsers agree on every answer of the clean adapter and of the unadapted checkpoint. The step-60 serving-parser scores of this collection (79.47%, 48.48%, 93.54%, 98.46%) are close to the original harness scores (79.28%, 49.15%, 95.12%, 98.46%), which supports the raw-output path. The training reward therefore saw the affected adapters as accurate (92 to 95% on GSM8K, above 99% on cricket) while the serving stack scored the same text between 2% and 99%. Serving-parser scores of a repeating adapter change strongly between checkpoints five steps apart; training-parser scores do not. Part of the deficit is not a parser artefact: under the training parser GSM8K c = 0.4 seed 3 scores 92.8% against 95.7% for the clean c = 0 seed-3 adapter.

Detector and onset. A final-answer line is a line matching ^\s*Final answer\s*: (case-insensitive) in the text after the first closing reasoning marker; closing markers are counted on the full raw output. The run with a single doubled answer among 5,276 is the GSM8K accuracy-gated run with seed 2. Training generations of the sweep were not saved and only checkpoints 50, 55 and 60 were kept: three of the four adapters already repeat at step 50, so their onset is before step 50; the cricket gated run is clean at step 50 and repeats at step 55 (onset in steps 51 to 55).

**Table 10. GSM8K, c = 0.4, seed 3: original run, unchanged rerun and format-aware reward (60 steps each, same harness).**

| Run (GSM8K, c = 0.4, seed 3) | Accuracy % (serving harness) | Output tokens | Repetition |
|---|---|---|---|
| Original run | 79.28 | 119 | substantial (Table 8) |
| Unchanged rerun, training outputs logged | 94.33 (93.23-95.38) | 83 | at most 1% of training outputs per step |
| Format-aware reward | 94.62 (93.56-95.62) | 105 | none observed |

Rerun and format-aware reward. An unchanged rerun of GSM8K c = 0.4 seed 3, with training outputs logged, did not reproduce the repetition: at most 1% of training outputs per step had a repeated marker or answer line, and the final adapter scores 94.33% against 79.28% for the original run. The same seed therefore does not determine the outcome, consistent with generation sampling not being seeded by the run seed. A second run made an answer ineligible for reward unless the text after the first closing marker contains exactly one final-answer line and the raw output contains at most one closing marker. The rule was fixed before training after a check on 1,800 raw outputs for training questions: it rejected no correct answer of the unadapted checkpoint or of the clean adapter and all 600 outputs of the repeating adapter. Counting final-answer lines over the whole raw output instead would reject 243 of 554 correct answers of the unadapted checkpoint, because the answer usually follows the closing marker on the same line and the checkpoint drafts answer lines inside its reasoning. The format-aware run scores 94.62%, not different from the rerun (+0.28 points, interval -0.45 to 1.02). Because the control did not repeat, this pair shows that the rule does not harm accuracy; it does not show that the rule prevents repetition.

Repetition is thus a run-level outcome: observed in 4 of the 29 sweep runs with length pressure and in neither of the two control runs at an affected setting. Its rate, its cause and the effect of a format-aware reward need several runs per arm. Aligning the training and serving parsers, and stopping generation at the first final-answer line, are further candidate fixes that were not tested.

### 4.6 Serving throughput and energy

At concurrency 64, shorter-output cricket settings have lower measured GPU energy per correct answer (Tables 3 and 6, Figure 6). Throughput rises from 5.01 answers/s for the base model to 14.48 for c = 0.1, while reported mean power falls from 1,474 W to 935 W. The base model uses 94.73 mWh per correct answer and 81.71 mWh per generated answer; Tables 3 and 6 give both quantities for every setting. At the measured operating point, serving one million correct answers corresponds to about 95 kWh for the base model, 18 kWh at c = 0.1 and 10 kWh at c = 1.0. These figures include startup and idle GPU power and are not estimates of whole-system energy.

Using rounded setting means, a c = 0.1 cricket training run costs 14.8 kWh and saves 94.73 - 18.47 = 76.26 mWh per correct answer relative to the base model, giving a GPU-energy payback of approximately 194,000 correct answers, or about 3.8 hours at the adapted model’s measured correct-answer rate. Relative to an already available c = 0 adapter, the serving saving is 54.22 - 18.47 = 35.75 mWh per correct answer; charging the full 14.8 kWh for training a replacement gives approximately 414,000 correct answers, or 8.0 hours. These are illustrative scenarios for one deployment with the measured traffic and operating point, not payback for the complete sweep, repeated deployment startups or whole-system energy.

![Figure 6. Serving cost by setting, measured during evaluation on one GPU.](figures/fig5_energy_throughput.svg)

*Figure 6. Serving cost by setting, measured during evaluation on one GPU. (a, b) Energy per correct answer in mWh; (c, d) answers per second; cricket on the left, GSM8K on the right. Bars are means over seeds (cricket: 3 seeds for c = 0, c = 1.0 and each baseline, 5 for c = 0.1 and c = 0.4; GSM8K: 3 seeds per fixed coefficient, 2 per baseline), dots are the individual runs, and the dashed line is the base model. Colour and hatch give the setting; "gated" is the accuracy-gated baseline and "target" the target-length controller. All values are harness values: for GSM8K c = 0.1 and c = 0.4 (asterisks) the mean includes the seed-3 run with answer repetition, whose energy per correct answer is higher because fewer of its answers count as correct. Dots show variation between trained adapters, not repeated energy measurements of a fixed adapter; no confidence intervals are established.*

**Table 11. Cricket, seed-1 adapters and the unadapted checkpoint: mWh per correct answer / mWh per answer, measured with the GPU's cumulative energy counter read every second, one evaluation per cell (2,400 answers).**

| Model (seed 1) | Concurrency 16 | Concurrency 64 | Concurrency 128 | Original evaluation of the same adapter, concurrency 64 |
|---|---|---|---|---|
| Unadapted | 170.1 / 146.3 | 82.6 / 71.1 | 55.6 / 48.1 | 94.7 / 81.7 |
| c = 0 | 97.2 / 97.0 | 48.7 / 48.6 | 33.7 / 33.7 | 49.5 / 49.4 |
| c = 0.1 | 43.5 / 43.3 | 22.2 / 22.1 | 17.4 / 17.2 | 23.2 / 23.2 |
| c = 0.4 | 24.3 / 24.2 | 13.2 / 13.2 | 11.0 / 11.0 | 13.1 / 13.0 |
| c = 1.0 | 15.6 / 15.2 | 8.9 / 8.7 | 7.5 / 7.3 | 9.0 / 8.8 |

Energy per answer depends strongly on the operating point: it falls by a factor of 2.1 to 3.1 from concurrency 16 to 128. The ordering of settings is the same at every concurrency, but ratios shrink as concurrency rises: the unadapted checkpoint uses 3.9, 3.7 and 3.2 times the energy per correct answer of the c = 0.1 seed-1 adapter at concurrencies 16, 64 and 128. The 5.1-fold figure above is the mean over five c = 0.1 seeds at concurrency 64 (the seed-1 adapter has longer answers than that mean, 351 against 248 tokens) and is specific to that operating point. For the four adapters the counter-based repeat at concurrency 64 is within 5% of the original evaluation of the same adapter (-1.6%, -4.4%, +1.0%, -0.9%); for the unadapted checkpoint it is 13% lower than the original energy evaluation. With one repetition per cell these figures indicate the size of measurement variation and are not an estimate of it. Idle power with the model loaded was 470 to 490 W. The payback scenarios above apply to concurrency 64.

### 4.7 Training cost and system profile

**Table 12. Training runs, mean per setting (16 GPUs).**

| Task, setting | Runs | Job minutes | Step time, steps 51-60 (s) | Energy per run (kWh) |
|---|---|---|---|---|
| Cricket c = 0 | 3 | 120 | 102.1 | 17.5 |
| Cricket c = 0.1 | 5 | 103 | 49.7 | 14.8 |
| Cricket c = 0.4 | 5 | 77 | 50.8 | 11.2 |
| Cricket c = 1.0 | 3 | 61 | 29.1 | 8.7 |
| Cricket accuracy-gated | 3 | 81 | 34.5 | 11.4 |
| Cricket target-length | 3 | 90 | 40.5 | 12.7 |
| GSM8K c = 0 | 3 | 109 | 90.6 | 15.2 |
| GSM8K c = 0.1 | 3 | 97 | 65.5 | 13.3 |
| GSM8K c = 0.4 | 3 | 66 | 41.1 | 9.3 |
| GSM8K accuracy-gated | 2 | 92 | 56.9 | 12.4 |
| GSM8K target-length | 2 | 116 | 106.9 | 16.2 |

Training gets cheaper as answers shorten (Figure 7): a c = 1.0 cricket run uses about half the time and energy of a c = 0 run. Power per GPU is nearly the same in every run (500 to 553 W, of which about 400 W is drawn before the model is loaded), so energy follows run time. GPU utilisation averages 15 to 24%, and the busiest GPU uses 149 to 152 GiB, about 54% of its memory.

**Table 13. Training cost with and without spare jobs, from the job-level GPU logs (mean per run; last row totals). A spare job is a resume job that logged no training step.**

| Task, setting | Runs | Runs with a spare job | Job minutes, all jobs | kWh, all jobs | Job minutes, training jobs only | kWh, training jobs only |
|---|---|---|---|---|---|---|
| Cricket c = 0 | 3 | 0 | 118.7 | 17.3 | 118.7 | 17.3 |
| Cricket c = 0.1 | 5 | 3 | 101.3 | 14.7 | 96.0 | 14.1 |
| Cricket c = 0.4 | 5 | 0 | 76.7 | 11.1 | 76.7 | 11.1 |
| Cricket c = 1.0 | 3 | 0 | 60.6 | 8.6 | 60.6 | 8.6 |
| Cricket accuracy-gated | 3 | 3 | 80.0 | 11.2 | 70.7 | 10.2 |
| Cricket target-length | 3 | 3 | 88.6 | 12.5 | 79.3 | 11.4 |
| GSM8K c = 0 | 3 | 0 | 107.9 | 15.1 | 107.9 | 15.1 |
| GSM8K c = 0.1 | 3 | 2 | 95.0 | 13.1 | 88.7 | 12.3 |
| GSM8K c = 0.4 | 3 | 0 | 65.0 | 9.1 | 65.0 | 9.1 |
| GSM8K accuracy-gated | 2 | 2 | 89.9 | 12.2 | 81.3 | 11.2 |
| GSM8K target-length | 2 | 0 | 113.3 | 15.9 | 113.3 | 15.9 |
| All 35 runs (totals) | 35 | 13 | 3,144 | 446.1 | 3,025 | 432.2 |

Telemetry: nvidia-smi on every node of a training job, all 16 GPUs, one reading every 15 seconds (utilisation, memory, power); the values are means over all readings of a job, start-up included. The 13 spare jobs account for 119 job minutes (32 GPU-hours) and 13.9 kWh, 3.1% of the total. Recomputed from the first to the last reading of each job the totals are 446 kWh and 838 GPU-hours; the 451 kWh and 847 GPU-hours of Section 3.5 count whole job minutes. The differences between settings discussed here are unchanged; the cricket adaptive baselines are about 9 minutes and 1.1 kWh cheaper per run without their spare jobs. The five control runs used 80 to 117 job minutes and 10.9 to 16.4 kWh each.

![Figure 7. Training on cricket, steps 1 to 60, all 22 runs.](figures/fig6_training_dynamics.svg)

*Figure 7. Training on cricket, steps 1 to 60, all 22 runs. (a) Mean output tokens of the 512 answers sampled at each step (log scale). (b) Wall-clock time per step in seconds. Thick lines with a marker every ten steps are the means over the seeds of a setting (3 seeds for c = 0, c = 1.0 and each baseline, 5 for c = 0.1 and c = 0.4); thin lines are the individual runs. Colour, marker shape and dash pattern give the setting. The first step of a job is slower than the ones that follow.*

The per-step timings (Figure 8) show why utilisation is low and where the remaining cost is. Generation takes 64% of a step at c = 0 and 47% at c = 1.0. Merging the adapter and pushing weights to the generation engines takes 11 to 15 seconds per step regardless of answer length; in the last ten steps at c = 1.0 it is 41% of the step, more than generation (33%). The generation engines are busy 62% of the generation phase late in c = 0 runs and 30% in c = 1.0 runs. Thirteen runs include a short spare job that did no training (9 to 12 minutes); its time and energy are counted in the run. These timings describe merge-and-full-weight synchronisation after every step; they are not an inherent lower bound for RL with LoRA. Adapter-only synchronisation was not evaluated. Table 13 separates the contribution of these spare jobs per setting.

![Figure 8. Where the time of a training step goes: mean seconds per step by phase for the cricket runs with a fixed length coefficient c (3 seeds at c = 0 and c = 1.0, 5 at c = 0.1 and c = 0.4), averaged over steps 2 to 60 (left group) and over steps 51 to 60 (right group).](figures/fig7_step_time_breakdown.svg)

*Figure 8. Where the time of a training step goes: mean seconds per step by phase for the cricket runs with a fixed length coefficient c (3 seeds at c = 0 and c = 1.0, 5 at c = 0.1 and c = 0.4), averaged over steps 2 to 60 (left group) and over steps 51 to 60 (right group). "Weight synchronisation" is merging the adapter and pushing the weights to the generation engines; "other" is checkpointing plus step time not covered by a logged phase. The number above each bar is the total in seconds.*

For context, on the same cricket task an earlier LoRA run on distilled reasoning traces (a different model, Qwen3.8-27B, and a different scoring script) used about 144 GPU-hours to move accuracy from 97.00% to 97.92% and tokens from 734 to 455, while a reinforcement-learning run on that model used about 43 GPU-hours to reach 99.17% and 109 tokens. These rows are only roughly comparable with the rest of this report. The two sets of Qwen3.8 reinforcement-learning figures come from different adapters and different scorers. The historical figures (97.00% to 99.17%, 734 to 109 tokens) are the run cricket-rlvr-1113 (100 steps), scored with the project's own script (Hugging Face generation, raw text, project parser). Table 14 (96.00% to 100.00%, 743 to 119 tokens) is the rerun cricket-rlvr-1114 (120 steps, a different adapter), scored with the common NeMo Gym and vLLM harness. Under the project script the rerun adapter scores 99.96% with 119 tokens and the unadapted model 97.00% with 734 tokens; under the common harness the unadapted model scores 96.00% with 743 tokens. Both evaluations are reported as measured; neither supports a controlled comparison of reinforcement learning with distillation.

### 4.8 Exploratory results on other architectures

Two other models were fine-tuned on cricket with a separate reinforcement-learning implementation (a group-baseline policy gradient with LoRA and a length term) and scored with the same harness. Table 14 contains single-run comparisons rather than a replicated coefficient sweep. The Nemotron row uses 100 steps, whereas the main sweep uses 60. Its base score and token count (86.25%, 1,605) are from a separate evaluation from Table 2 (86.38%, 1,585); a common harness does not make sampled generations identical. Different optimisation implementations and run lengths prevent attributing differences to architecture alone.

**Table 14. Exploratory single-run architecture comparisons on cricket. Separate evaluations and training setups; not a controlled architecture comparison or replication of the main sweep.**

| Model | Architecture | Accuracy % | Output tokens | Cut off % | mWh per correct answer |
|---|---|---|---|---|---|
| Nemotron 3.5 Lightning 30B (100 steps, c = 0.4) | hybrid Mamba, mixture of experts | 86.25 → 97.58 | 1,605 → 106 | 10.12 → 0 | 94.7 → 11.2 |
| Qwen3.8-27B | hybrid linear/full attention (64 layers), dense feed-forward | 96.00 → 100.00 | 743 → 119 | 1.00 → 0 | 65.3 → 18.9 |
| Qwen3.6-35B-A3B | hybrid linear/full attention (40 layers), mixture of experts | 93.46 → 99.17 | 2,186 → 152 | 3.79 → 0 | 103.0 → 13.9 |

### 4.9 Normalisation control

Section 3.3 shows that the sweep divides each advantage by the reward standard deviation of its question group. Three GSM8K runs with seed 1 repeat c = 0, 0.1 and 0.4 with that division removed and nothing else changed (the saved configurations differ from the originals only in this setting, the data path and the run name).

**Table 15. GSM8K, seed 1: original runs and runs with the group standard-deviation division removed. Paired question bootstrap.**

| c | Original: accuracy % / tokens | No division: accuracy % / tokens | Accuracy difference, points (95% interval) | Token ratio, no division / original |
|---|---|---|---|---|
| 0 | 95.92 / 451 | 96.15 / 430 | +0.23 (-0.36 to 0.82) | 0.95 |
| 0.1 | 96.11 / 201 | 96.02 / 249 | -0.09 (-0.74 to 0.53) | 1.24 |
| 0.4 | 94.37 / 88 | 95.92 / 215 | +1.55 (0.80 to 2.33) | 2.43 |

At c = 0 the two implementations give the same result, as expected for a 0/1 reward. With a length term the division amplifies length pressure: without it, c = 0.4 yields 215 tokens instead of 88 and loses no accuracy against c = 0 (-0.23 points, interval -0.85 to 0.38), whereas the original c = 0.4 run loses 1.55 points against its c = 0 run. Lengths still decrease with c in both implementations (430, 249, 215 against 451, 201, 88). The coefficient values in this report are therefore specific to group-standardised advantages. With one seed per cell this is a diagnostic: seed variation at c = 0 alone spans 253 to 452 tokens in the original runs.

## 5. Discussion

Implications for this setting. Under the measured 4,096-token budget, c = 0 gives the highest and most repeatable cricket accuracy and substantial shortening. Adding c = 0.1 further reduces tokens and GPU energy at a small mean cricket accuracy cost. Larger coefficients yield shorter outputs with non-monotone accuracy and wider seed ranges. These observations motivate a deployment-specific accuracy-token-energy comparison; they are not a general prescription for harder tasks, other models or unconstrained reasoning capability. The token-budget controls refine this: on GSM8K the accuracy gain is also obtained by the unadapted checkpoint with a 32,768-token limit, so the result of training there is a token saving at equal accuracy, while on cricket about 4 points remain beyond what a larger budget recovers.

Adaptive controllers. The two variants illustrate alternative training schedules. Cricket outcomes are promising but confounded by unmatched token counts, small seed counts and repetition-affected runs; GSM8K provides no clear advantage over a small fixed coefficient. The target of 256 tokens is above the final cricket lengths and near the unpenalised GSM8K lengths. Selecting a target and controller gain is itself a design choice, so these results do not establish tuning-free adaptation or superiority of the published methods.

Reward design and interpretation. Repetition demonstrates why output structure and parser consistency matter alongside numeric correctness: on identical outputs the training parser and the serving parser differ by up to 91 points for a repeating adapter and not at all for a clean one. Its association with length-pressure runs warrants investigation, not a causal conclusion; an unchanged rerun of an affected setting did not repeat. Normalisation also affects how a correctness-length reward changes the policy: within-group standardisation is used here, and removing it weakens the effect of a given coefficient (Section 4.9), in line with the analysis in [15]. The loss in this setup already averages over all valid generated tokens.

System design. In this merge-and-synchronise implementation, shorter generations expose fixed synchronisation costs and unused generation capacity. These phases are candidates for optimisation. The measurements do not compare alternative synchronisation designs or establish that the same bottleneck holds for other RL systems or serving concurrencies.

## 6. Limitations

- Scope. One model is swept on two short numeric-answer tasks. Cricket is generated from match records and evaluated within the same question-generator setting; GSM8K is a separate word-problem benchmark. Harder reasoning, out-of-domain transfer and general capability regression have not been evaluated.
- Uncertainty. Settings have two to five training seeds. Question-level paired bootstrap intervals are reported (Tables 1, 3, 4, 6, 10 and 15); they preserve the four answers of each question and are conditional on the evaluated checkpoints. No hierarchical interval over training seeds is given, and seed ranges are not confidence intervals.
- Adaptive comparison. Controllers use untuned thresholds, a correct-only length statistic and implementation choices differing from published algorithms. Token budgets are unmatched and repetition affects some means; these comparisons are illustrative.
- Energy. The sweep has one evaluation per adapter at concurrency 64 with 15-second power sampling. The counter-based repeats of Table 11 cover one adapter per setting, three concurrencies and one repetition per cell. GPU energy includes start-up and idle power and excludes CPUs, host memory, networking and cooling. Measurement repeatability is indicated, not quantified; absolute energy per answer changes by a factor of 2 to 3 across the concurrencies tested.
- Repetition. Adjusted accuracies in Table 8 are diagnostics based on concatenated-number matches. The parser replay of Table 9 uses new samples, not the original generations. The rerun and the format-aware run are one run each; the rerun did not repeat, so neither the cause of repetition nor the effect of the reward change is established. Onset is bounded only by the checkpoints kept (steps 50, 55, 60).
- Additional architectures. These are single-run results with different training implementations and run lengths. They do not establish generalisation of the fixed-coefficient sweep.
- Historical comparison. Distilled-trace and historical RL results come from a different adapter and a different scoring script than the common-harness results (Section 4.7); no controlled training-method advantage follows.
- Attribution and reproducibility. Token-budget and concise-prompt baselines are paired by question, not by generation, and the cricket remainder is measured in-distribution. The normalisation control has one seed on one task. Generation sampling is seeded by worker placement and is not controlled by the run seed, so runs are not exactly repeatable. The experiment code and per-run records have not yet been released publicly. The observed shortening and budgeted accuracy gains remain valid measurements without establishing their mechanism.

## 7. Conclusion

On two numeric-answer tasks and under a common 4,096-token limit, GRPO with a small LoRA adapter improves accuracy and reduces output length relative to the unadapted reasoning checkpoint. Training without an explicit length term already delivers large gains in this setting. Controls show what those gains are: on GSM8K the unadapted checkpoint reaches the same accuracy when given 32,768 tokens, so training buys the same accuracy at 0.30 times the tokens; on cricket the adapters stay 4 points above the 32,768-token baseline. On cricket, c = 0.1 further reduces outputs from 925 to 248 tokens at 0.56 percentage points lower mean accuracy than c = 0 (interval 0.38 to 0.75); against the unadapted checkpoint, tokens and measured GPU energy per correct answer fall by factors of 6.4 and, at concurrency 64, 5.1. Larger coefficients shorten outputs further without a monotone accuracy ranking, and the meaning of a coefficient depends on the advantage normalisation. Substantial repetition in four adapters exposes a reward and serving-parser mismatch that is measurable on identical outputs; an unchanged rerun did not repeat, and its causal relationship to length pressure is unresolved. Measured training costs also reveal an implementation-specific synchronisation bottleneck. These findings extend existing length-reward studies with architecture-specific, energy and systems evidence; broader capability, causal and deployment claims require the further work listed in Section 6.

## Figures

Figure 1 is generated by make_control_figure.py from the per-run result table of the control analysis. Figures 2 to 8 are generated by paper/make_figures.py from the run data in paper-report/data/ (the same files and parsing code as the tables) and written to paper/figures/ as SVG. The scripts use only the Python standard library, are deterministic, and print the values they plot so that they can be checked against the tables. One colour, marker, hatch and dash pattern is used for each setting in Figures 2 to 8.

Interactive versions of these figures are in `paper-report/rl_length_sweep_report.html`.

## References

1. Danlong Yuan et al. Shorten After You’re Right: Lazy Length Penalties for Reasoning RL (Short-RL; formerly Efficient RL Training for Reasoning Models via Length-Aware Optimization). arXiv:2505.12284v3, 2026. https://arxiv.org/abs/2505.12284v3
2. Ruosen Li et al. AALC: Large Language Model Efficient Reasoning via Adaptive Accuracy-Length Control. arXiv:2506.20160v2, 2025. https://arxiv.org/abs/2506.20160v2
3. Zehui Ling et al. Fast on the Easy, Deep on the Hard: Efficient Reasoning via Powered Length Penalty. arXiv:2506.10446, 2025. https://arxiv.org/abs/2506.10446
4. Mehdi Fatemi, Banafsheh Rafiee, Mingjie Tang and Kartik Talamadupula. Concise Reasoning via Reinforcement Learning. arXiv:2504.05185v3, 2025. https://arxiv.org/abs/2504.05185v3
5. Yanhao Li et al. LEASH: Adaptive Length Penalty and Reward Shaping for Efficient Large Reasoning Model. ACL 2026, pp. 2846–2856. https://doi.org/10.18653/v1/2026.acl-long.129
6. Keqin Peng et al. Think Dense, Not Long: Dynamic Decoupled Conditional Advantage for Efficient Reasoning. arXiv:2602.02099, 2026. https://arxiv.org/abs/2602.02099
7. Jinyan Su and Claire Cardie. Thinking Fast and Right: Balancing Accuracy and Reasoning Length with Adaptive Rewards. arXiv:2505.18298, 2025. https://arxiv.org/abs/2505.18298
8. Minwu Kim et al. Reinforcement Learning vs. Distillation: Understanding Accuracy and Capability in LLM Reasoning. arXiv:2505.14216v2, 2025. https://arxiv.org/abs/2505.14216v2
9. Anhao Zhao et al. On-Policy Supervised Fine-Tuning for Efficient Reasoning. arXiv:2602.13407, 2026. https://arxiv.org/abs/2602.13407
10. Rahul Sharma, Nitin Vegesna and Yanxin Zhang. Energy-Efficient Reinforcement Learning for Large Language Models. arXiv:2611.05748, 2026. https://arxiv.org/abs/2611.05748
11. Shao et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (introduces GRPO). arXiv:2402.03300.
12. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
13. Cobbe et al. Training Verifiers to Solve Math Word Problems (GSM8K). arXiv:2110.14168.
14. Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM). SOSP 2023.
15. Daman Arora and Andrea Zanette. Training Language Models to Reason Efficiently. arXiv:2502.04463v4, 2025. https://arxiv.org/abs/2502.04463v4
16. Shih-Yang Liu et al. DLER: Doing Length pEnalty Right - Incentivizing More Intelligence per Token via Reinforcement Learning. arXiv:2510.15110, 2025. https://arxiv.org/abs/2510.15110

## Appendix A. Per-run results

Per-run accuracy, tokens, throughput, energy and doubled-answer counts for all 35 adapters, and per-run job time, GPU utilisation, memory, power and energy, are in `nemorl/SWEEP_RESULTS.md` and in the "All training runs" table of the interactive report. Per-run intervals, energy per answer, paired differences, the training-cost split by job, the parser replay and the configuration differences of every run are in the result tables of the control analysis (per_run.tsv, per_setting.tsv, paired.tsv, training_cost.tsv, parser_replay_summary.tsv, config_diffs.tsv).

## Appendix B. Reproducibility

- Training: NeMo RL (GRPO, Automodel backend), run configuration (YAML) in the `nemorl` folder; job script `nemorl/train.sbatch`; sweeps submitted with `nemorl/sweep.sh`; reward environment `nemorl/gym/cricket_qa/app.py` (fixed, gated and target-length modes).
- Evaluation: `nemotron/gym_eval.sbatch` (NeMo Gym 0.7.0, vLLM 0.31), summaries `nemotron/gym_summary.py`, energy `nemotron/gym_energy.py`, raw-text check `nemotron/raw_probe.sbatch`.
- GSM8K conversion: `gsm8k/gsm8k_prepare.py`.
- Seeds: 1 to 5 as listed. The run seed fixes the adapter initialisation and the order of training questions; generation sampling is seeded by worker placement, not by the run seed.
- Pinned revisions: model a9904d24bcc1d289a1950fa9d2b978c47cf903b9; cricket dataset ad669766ef046c8ccc5330d077c77118b692ec00 (source data a2518e9db3bd6e745dabc645a423eed6f053207f); NeMo RL a03ffa1c16649acf8a3a07b8528f2fd68bff3c45; NeMo Gym 9e2e5d0 (training) and 0.7.0 (evaluation); Automodel b916107; vLLM 0.33.0 (training) and 0.31.0 (evaluation).
- Configuration audit: config_audit.md. The saved configurations of the 35 sweep runs differ from one another only in seed, data path, environment configuration file (coefficient or controller), log paths and validation-set size (config_diffs.tsv).
- Control experiments: nemotron/ctrl_submit.sh and ctrl_eval.sbatch (token-budget, concise-prompt and energy evaluations, raw-output collection), nemotron/raw_dump.py and parser_rescore.py (parser replay), nemotron/ctrl_energy.py; training switches NRL_NORMALIZE, NRL_FORMAT_RULE and NRL_LOG_ANSWERS in nemorl/train.sbatch; analyses analysis.py and replay_summary.py.
- Availability: the cricket dataset, its source data and the base model are public at the revisions listed above. The experiment code, configurations and per-run records are held in an internal repository and have not yet been released publicly; the paths above identify them within that repository.
