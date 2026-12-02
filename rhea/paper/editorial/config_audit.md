# Configuration audit for the length-penalty sweep (editorial plan, step 0)

Audited 2026-11-30 from the **saved effective configuration** of the runs (`nemo-rl/runs/<run>/checkpoints/step_60/config.yaml`,
written by NeMo RL at checkpoint time) and the NeMo RL source checkout the jobs used. Framework defaults were not assumed;
where a setting is `null` in the saved config, the code path that resolves it is cited.

Reference config read in full: `nemo-rl/runs/gsm8k-c0-s1/checkpoints/step_60/config.yaml`. All sweep runs use the same
recipe (`rhea/nemorl/cricket_rhea.yaml`) with per-run environment overrides from `rhea/nemorl/sweep.sh`
(`NRL_SEED`, `NRL_LEN_COEF`, `NRL_PENALTY_MODE`, data paths). **To do:** diff all 35 saved configs against this one and
attach the diffs (`configs/`), so per-run differences are evidence rather than inference.

## Versions

| Component | Version / revision |
|---|---|
| Base model | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, HF revision **a9904d24bcc1d289a1950fa9d2b978c47cf903b9** (from the download metadata, downloaded 2026-11-24) |
| NeMo RL | git **a03ffa1c16649acf8a3a07b8528f2fd68bff3c45** (2026-11-24); only local change: the untracked recipe `examples/nemo_gym/cricket_rhea.yaml` |
| NeMo Gym (training) | submodule **9e2e5d0ad0d1723acef1b63beb28292da16f7c5b** |
| Automodel | submodule **b916107a5ce8e77a3f18682f8b0eaa46a4b54389** (`nemo_automodel 0.6.1+b916107`), training backend |
| Megatron-Bridge | submodule ae0a1b026f52517c55cf19416510f7f895a24c0c (present; Megatron backend **not** used) |
| torch / transformers (training venv) | 2.14.0+cu130 / 5.16.1 |
| vLLM (training generation) | 0.33.0 |
| Evaluation | NeMo Gym 0.7.0 (pip), vLLM 0.31.0 (`dl/dgx/vllm:rubin-py3-devel`, arm64) |

## Effective training settings (all runs)

| Setting | Saved value | Manuscript |
|---|---|---|
| Steps / prompts per step / answers per prompt | 60 / 64 / 8 (512 answers per step) | matches |
| Generation | vLLM 0.33, temperature 1.0, top-p 0.95, max_new_tokens 4,096, `max_total_sequence_length` 6,144 | matches |
| LoRA | dim 32, alpha 64, `lora_A_init: xavier` (B zero) | matches |
| Optimiser | `torch.optim.AdamW`, lr 1e-4, betas (0.9, 0.999), eps 1e-8, weight decay 0 | matches (add betas/eps/wd) |
| Schedule | `LinearLR` start_factor 0.1 -> 1.0 over 10 iters, then `ConstantLR` (milestone 10) | "linear warm-up over 10 steps": add that it starts at 0.1x and is constant afterwards |
| Batch | `train_global_batch_size` 512 (one optimiser step per training step), `train_micro_batch_size` 1, sequence packing off | add |
| Gradient clipping | `clip_grad 1.0` appears only under the unused Megatron section; **to check** the Automodel path's max-grad-norm | open |
| Ratio clipping | `ratio_clip_min = ratio_clip_max = 0.2`, `ratio_clip_c: null` | matches |
| KL | `reference_policy_kl_penalty 0.0`, `use_kl_in_reward false` | matches |
| Importance sampling | `use_importance_sampling_correction: true`, `use_on_policy_kl_approximation: true`, token-level ratios | add |
| Dynamic sampling / overlong filtering / reward shaping / reward scaling / advantage clipping | all off / null | add |
| Weight refit | `lora_refit_mode: merged` (merge + full-weight push after every step) | matches Section 4.7 |
| Reasoning parser (training) | NeMo RL plugin `nano_v3` = vLLM `DeepSeekR1ReasoningParser` (splits at the **first** `</think>`; everything after it is the answer text) | **add**: differs from evaluation |
| Reasoning parser (evaluation) | vLLM 0.31 built-in `nemotron_v3` | add |
| Answer scorer (both) | `cricket_qa.parse_answer("</think>" + answer_text)` + `is_correct` (environment `verify()`), identical code in training and evaluation | add |

## Reward, baseline and normalisation (code: `nemo_rl/algorithms/advantage_estimator.py` GRPO estimator, `nemo_rl/algorithms/utils.py::calculate_baseline_and_std_per_prompt`)

Order per step:
1. **Reward** (environment `rhea/nemorl/gym/cricket_qa/app.py`): `r = I * (1 - c * min(L, 4096) / 4096)`, `I = 1` if the parsed
   answer is correct (a truncated answer has no answer text, so `I = 0`), `L` = output tokens. No other shaping or scaling.
2. **Baseline**: leave-one-out mean over the other 7 answers of the same question: `b_i = (sum_{j != i} r_j) / 7`.
3. **Advantage**: `A_i = r_i - b_i`.
4. **Normalisation** (`normalize_rewards: true`): `A_i <- A_i / (s_g + 1e-6)`, where `s_g` is the **group** standard
   deviation, computed from the same leave-one-out sums: `s_i = sqrt((mean_{j!=i} r_j^2 - b_i^2) * 7/6)`, i.e. per answer,
   over the other 7 answers of its question. Groups whose 8 rewards are all equal (all correct with identical reward, or
   all wrong) are **not** divided ("trivial distribution"; their advantage is 0 anyway). No batch-wise scaling, no second
   scaling stage, no advantage clipping.

Consequence for the editor's concern: with `c > 0`, an all-correct group has rewards that differ only through length, so
its small standard deviation is divided out and the length signal is rescaled to unit size. The coefficient's scale is
largely cancelled within such groups. **The group-std normalisation control (plan Experiment 2) is therefore applicable.**
Variant: set `grpo.normalize_rewards: false` and `grpo.adv_estimator.normalize_rewards: false`; this keeps steps 1-3
unchanged and removes only step 4.

## Loss aggregation (code: `nemo_rl/algorithms/loss/loss_functions.py::ClippedPGLossConfig.resolved_normalization`, `loss/interfaces.py::GlobalTokenMeanReduction`)

Saved config: `loss_fn.normalization: null`, `loss_fn.token_level_loss: null` -> resolves to **`global_token_mean`**:
`loss = sum(mask * per_token_policy_loss) / global_valid_toks`, where `global_valid_toks` is the number of valid generated
tokens summed across all micro-batch chunks and data-parallel ranks of the global batch (512 answers = the whole step).
Prompt tokens and padding are masked out.

This is the reduction the plan's Experiment 3 proposes. **Experiment 3 is a duplicate of the original setting and is
skipped**. Its result row is "same as original c = 0 seed 1, by construction", with this section as evidence.

## Seeds

`grpo.seed` and `data.train[0].seed` are set to the run's seed (1-5). `set_seed(grpo.seed)` seeds Python, NumPy and torch
(CPU and CUDA), which covers **LoRA initialisation** (xavier A). The data seed fixes the **question order** (shuffled
dataloader). **Generation sampling** in the vLLM workers is seeded from the worker placement (node index and bundle
indices), not from the run seed. **To confirm** for the async worker path. The run seed therefore changes adapter
initialisation and data order, while sampled generations differ only because the policy and the prompts differ.

## Adaptive controllers (code: `rhea/nemorl/gym/cricket_qa/app.py::_controller/_observe`)

- The window is 512 answers in arrival order (= one step's answers); the coefficient changes after every 512 answers.
- Gated: starts with c = 0 (gate closed); `c = 0.4` if window accuracy >= 0.95, else 0.
- Target-length: starts at `len_coef` (0 in the paper runs); `c <- clip(c + 0.02 * (mean_len_correct - 256) / 256, 0, 2)`.
  If a window has **no correct answer**, `mean_len_correct` is taken as 4,096, so c rises.
- State persists across resumed jobs through a state file.

## Artifacts available

| Artifact | Available? |
|---|---|
| Effective config per run | yes, in every saved checkpoint |
| Adapters | yes, steps 50, 55 and 60 for every run (`keep_top_k: 3`, saved every 5 steps); earlier checkpoints were deleted |
| Training step metrics | yes (W&B runs and local W&B files) |
| Raw training generations | **no**. Only metrics were logged, so a step-by-step repetition onset (plan 4B) cannot be reconstructed; checkpoints give an interval within steps 50-60 at best |
| Evaluation records | yes, NeMo Gym rollouts per answer (`nemotron-rhea/runs/<run>/gym/*.jsonl`), **after** the serving reasoning parser. Raw text with markers was not saved; it is being collected now by a validated raw path (`ctrl_eval.sbatch RAW=1`) |
| Evaluation question ids | yes (`qid` in every rollout; cricket = dataset `eval` split, GSM8K = 1,319 test problems) |
| Evaluation sampling seeds | **not set** in the original harness (vLLM default); new raw collections use a fixed schedule `crc32("<qid>/<sample>")` |
| Extra 1/5,276 repetition run | `gsm8k-gated-c0.4-s2` (SWEEP_RESULTS.md) |

## Format-eligibility rule for the repetition-fix run (plan 4C), recorded before training (2026-11-30)

The plan says to check the rule on training examples first and inspect false rejections. Check data: raw outputs (no
reasoning parser, markers intact) for 300 GSM8K **training** questions (random, seed 0) x 2 samples from the base model,
the clean adapter `gsm8k-c0-s3` and the repeating adapter `gsm8k-c0.4-s3` (job 186604,
`nemotron-rhea/runs/ctrl-1130/fmtcheck-gsm8k-train/`).

| Rule | base: rejected (correct among them) | gsm8k-c0-s3 | gsm8k-c0.4-s3 |
|---|---|---|---|
| As written in the plan: final-answer lines (`^\s*Final answer\s*:`, case-insensitive) counted on the **full** raw output must be 1; `</think>` count <= 1 | 277 of 600 (**243 correct**) | 345 (**322 correct**) | 600 (549 correct) |
| **Used**: final-answer lines counted in the **answer part** (after the first `</think>`) must be 1; `</think>` count in the full raw output <= 1 | 23 (0 correct; all truncated) | 7 (0 correct; all truncated) | 600 (549 correct) |

Why the literal rule fails:
- (a) The answer usually follows the marker on the same line (`...</think>Final answer: 4`), so a line-start pattern does not match on the full text. This accounts for 308 of the c0-s3 rejections.
- (b) The base model drafts a `Final answer:` line inside its reasoning before the real one. This accounts for 172 base rejections.

The rule actually used has no false rejections on these data and rejects every repeated output. Its implementation is
`rhea/nemorl/gym/cricket_qa/app.py::format_counts`, which counts on reasoning + `</think>` + answer as the training
parser splits them. The decision was taken by the author on 2026-11-30, before the run `gsm8k-fmtfix-c0.4-s3` was
submitted. It was not tuned on test data: the check uses training questions only.
