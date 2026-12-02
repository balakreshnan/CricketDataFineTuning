# Revision package for the editorial review of 30 November 2026

Paper: *What a Length Penalty Buys* (shared Word file, editor's revision of 30 November 2026).
This file gives (A) the status of each editorial comment, (B) proposed text and tables keyed to the sections of the
editor's revision, (C) what is still open. Nothing in the shared Word file has been changed.

All new numbers come from jobs run on Rhea on 30 November 2026 and from the saved records of the original 35 runs.
Sources: `config_audit.md`, `results/analysis/*.tsv` (produced by `analysis.py`), `results/parser_replay_summary.tsv`
(`replay_summary.py`), `figures/fig_controls.svg` (`make_control_figure.py`), job list `results/jobs.tsv`.
On Rhea: `nemotron-rhea/runs/ctrl-1130/`.

---

## A. Status of the editorial comments

| # | Comment (short) | Status | Where |
|---|---|---|---|
| 0 | Exact reward/advantage/normalisation/loss; pinned commit; normalisation and loss-aggregation controls | **Done.** Config audited from saved configs and source. Group-std normalisation confirmed, so the no-std control was run (GSM8K, seed 1, c = 0, 0.1, 0.4). Loss is already global valid-token mean, so that control is a duplicate and was not run. | B-3.3, B-4.9; `config_audit.md` |
| 1 | Seed counts; what seeds control; controller edge cases | **Partly.** Seed semantics and controller behaviour documented from code. **Author must state** why seed counts differ and whether seeds 4-5 were added after seeing results. | B-3.3 |
| 2 | Energy per answer; repeat with cumulative counters; other concurrencies | **Done** for the analysis (all runs, per-run then averaged). Repeat measurements done at concurrency 16, 64, 128 with the NVML energy counter at 1-second sampling, **one repetition** per cell (the plan suggested three). | B-4.6 |
| 3 | Repetition: extra run, detector, onset, both parsers, format-aware retrain | **Done**, with one negative finding: the unchanged paired rerun did not repeat, so the format-aware reward could not be shown to prevent repetition. | B-4.5 |
| 4 | Utilisation telemetry; Table 5 with and without spare jobs | **Done** for the split. Telemetry source stated. | B-4.7 |
| 5 | Reconcile Qwen3.8 97.00/99.17/109 with Table 6 96.00/100.00/119 | **Done**: different checkpoints and different scorers. | B-4.7/4.8 |
| 6 | Authors, order, affiliations, disclosures | **Author to provide.** | |
| 7 | Dataset licence, provenance, duplicates, split, revision, question ids | **Mostly done** from the dataset records; near-duplicate filtering was not performed (state it). | B-3.2 |
| 8 | Pinned revisions, licences, public repository URL | **Revisions pinned.** Public code URL and licence confirmation: **author to decide.** | B-App. B |
| 9 | Base model at 16k and 32k tokens; concise prompt at 4k | **Done**, both tasks. | B-4.1 |
| 10 | Question-level uncertainty; harder benchmark if broad guidance is kept | **Done** for the bootstrap (10,000 replicates, question-level, paired). No harder benchmark was run, so the narrowed scope stays. | B-3.4, tables |

---

## B. Proposed changes by section

### Abstract

Replace the sentence "These are improvements within the measured token budget; they do not isolate..." with:

> Token-budget controls separate two effects. With a 32,768-token limit the unadapted checkpoint reaches 95.83% on
> cricket and 95.85% on GSM8K. On GSM8K this equals the c = 0 adapter (95.73%; difference -0.12 points, 95% interval
> -0.65 to 0.42), so the GSM8K accuracy gain is recovered by a larger budget and the adapter's benefit there is fewer
> tokens (380 against 1,287). On cricket the c = 0 adapter remains 4.0 points above the 32,768-token baseline
> (interval 3.1 to 5.0) at less than half the tokens. A concise-prompt instruction alone shortens outputs by 15% on
> both tasks.

Replace "Four adapters show substantial answer repetition accepted by the training parser but mishandled by the serving
parser. These cases occur only among runs with length pressure, without establishing causation." with:

> Four adapters show substantial answer repetition. Replaying identical raw outputs through both parsers shows that
> the training-side parser scores these adapters at 92 to 95% (GSM8K) and above 99% (cricket), while the serving
> parser scores the same outputs between 2% and 98% depending on the checkpoint. An unchanged rerun of one affected
> setting did not repeat, so repetition is a run-level outcome and not a property of the setting.

Add after the energy sentence: "Measured energy per answer changes by a factor of 2 to 3 between serving
concurrencies of 16 and 128; ratios between settings are more stable than absolute values."

### 3.2 Tasks and data (comment 7)

Add:

> The cricket dataset is `Balab2021/CricketData-T20-Reasoning-Qwen3.8-Full`, revision
> `ad669766ef046c8ccc5330d077c77118b692ec00`, built from the ball-by-ball records of 1,842 T20 International matches
> in `Valarmathy/CricketData` (revision `a2518e9db3bd6e745dabc645a423eed6f053207f`, CC0-1.0); the derived dataset is
> published as CC0-1.0. The split is by match: all questions of a match are in one split, and the 600 evaluation
> questions (the dataset's `eval` split, 200 per category) come from 177 matches that contribute no training question.
> Questions are generated from templates, so different matches can produce questions with the same structure; no
> near-duplicate filtering was applied. Question ids are recorded with every answer.

### 3.3 Training (comments 0 and 1): replace the paragraph beginning 'The description "normalised rewards"...'

> **Advantage and loss (verified from the saved configuration and NeMo RL commit `a03ffa1`).** For each question the
> 8 sampled answers form a group. The baseline of an answer is the leave-one-out mean reward of the other 7 answers,
> and the advantage is reward minus baseline. With `normalize_rewards: true` (all sweep runs) the advantage is then
> divided by the group's leave-one-out reward standard deviation plus 1e-6; groups whose rewards are all equal are
> left undivided (their advantages are zero). There is no batch-level scaling, advantage clipping, reward scaling,
> dynamic sampling or overlong filtering. The policy loss is the clipped-ratio objective with importance-sampling
> correction, summed over valid generated tokens and divided by the number of valid generated tokens in the whole
> step (all 512 answers, all workers): a global token mean. One optimiser step is taken per training step.
>
> Because the group standard deviation is divided out, a group in which every answer is correct has its length
> differences rescaled to unit size whatever the coefficient. The coefficient is therefore not a calibrated measure
> of length pressure in this setup; Section 4.9 tests this.
>
> **Seeds.** The run seed sets the Python, NumPy and PyTorch generators (adapter initialisation) and the order of
> training questions. Generation sampling in the vLLM workers is seeded by worker placement, not by the run seed, so
> two runs with the same seed are not guaranteed to follow the same trajectory (Section 4.5 gives an example).
>
> **Controllers.** The coefficient is updated after every 512 scored answers (one step). The accuracy gate starts
> closed (c = 0). The target-length controller starts at c = 0; if a window contains no correct answer its mean
> length is taken as 4,096, so the coefficient rises. Controller state is kept across resumed jobs.

Also correct: learning-rate schedule is linear from 0.1x to 1x over 10 steps, then constant; AdamW betas (0.9,
0.999), eps 1e-8, weight decay 0. Software: torch 2.14.0, transformers 5.16.1, Automodel 0.6.1 (commit `b916107`),
NeMo Gym commit `9e2e5d0` for training. Model revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`.

**[AUTHOR]** Add one sentence on seed counts, e.g. "Seeds 1-3 were planned; seeds 4 and 5 for c = 0.1 and 0.4 were
added after the first results to examine the spread at those settings" (if that is what happened).

Parser statement (new, end of 3.3): "Training used NeMo RL's `nano_v3` reasoning parser on vLLM 0.33, which treats
everything after the first closing marker as the answer. Evaluation used vLLM 0.31's built-in `nemotron_v3` parser.
The answer extraction and comparison code after the parser is identical."

### 3.4 Evaluation (comments 2 and 10): add

> **Uncertainty.** Intervals are 95% percentile intervals from 10,000 bootstrap replicates (seed 20261130) that
> resample question ids and carry the four answers of a question together; on cricket, questions are resampled
> within the three categories. All runs of a task use the same question resamples, so differences are paired.
> Intervals are conditional on the evaluated checkpoints: variation between training seeds is reported separately
> as the range over seeds.
>
> **Energy.** Energy per answer and per correct answer are computed per run from the same evaluation window and then
> averaged over seeds. Section 4.6 adds measurements with the GPU's cumulative energy counter sampled every second.

### 4.1: add Table 1a and Figure 1a after the first paragraph (comment 9)

**Table 1a. Unadapted checkpoint under four conditions, and the c = 0 adapters (same questions, 4 answers each,
concurrency 64). Brackets: 95% question-bootstrap interval.**

| Condition | Cricket accuracy % | Tokens | Cut off % | GSM8K accuracy % | Tokens | Cut off % |
|---|---|---|---|---|---|---|
| Base, 4,096 tokens (original) | 86.38 (84.75-87.98) | 1,585 | 9.77 | 91.91 (90.54-93.16) | 776 | 6.05 |
| Base, concise prompt, 4,096 | 89.04 (87.38-90.67) | 1,348 | 5.83 | 93.27 (92.00-94.45) | 659 | 4.09 |
| Base, 16,384 tokens | 94.92 (93.75-96.00) | 1,926 | 0.54 | 95.26 (94.18-96.27) | 1,143 | 1.48 |
| Base, 32,768 tokens | 95.83 (94.88-96.75) | 1,954 | 0.04 | 95.85 (94.84-96.76) | 1,287 | 0.34 |
| c = 0 adapters, 4,096 (3 seeds) | 99.85 (99.74-99.93) | 925 | 0.01 | 95.73 (94.81-96.58) | 380 | 0.74 |

Concise prompt: the sentence "Keep your reasoning concise and avoid repeating calculations or verification; end with
exactly one line in the form Final answer: <number>." was appended to the system prompt; it was fixed before the run
and not tuned. The cricket base row is the mean of two evaluations.

Figure 1a: `figures/fig_controls.svg` (accuracy against mean output tokens, both tasks, the four base conditions and
every adapter).

Replace the two paragraphs "Recovering truncated answers could explain..." and "A longer-limit base evaluation..."
with:

> The controls in Table 1a separate budget effects from other effects. On GSM8K, raising the limit to 32,768 tokens
> brings the unadapted checkpoint to 95.85%, statistically indistinguishable from the c = 0 adapters (difference
> -0.12 points, interval -0.65 to 0.42). The GSM8K accuracy gain reported at 4,096 tokens is therefore what a larger
> budget also delivers; what training adds is the same accuracy at 0.30 times the tokens (380 against 1,287) and
> within the 4,096-token budget. On cricket the picture differs: with almost no truncation at 32,768 tokens (0.04%)
> the unadapted checkpoint reaches 95.83%, and the c = 0 adapters are 4.01 points higher (interval 3.08 to 5.00) at
> 0.47 times the tokens. About 9.5 of the 13.5 points gained on cricket at 4,096 tokens can be obtained with a
> larger budget; the remaining 4 points cannot. The cricket evaluation is in-distribution with respect to the
> question generator, so this remainder may reflect task-specific adaptation and is not evidence of a general
> reasoning gain. A concise-prompt instruction recovers a small part of the shortening (15% fewer tokens on both
> tasks, +2.7 and +1.4 points) and does not approach the adapters. These comparisons are paired by question but not
> by sampled generation, so no claim is made about which individual truncated answers are recovered.

### 4.2 / 4.3 / 4.4: add energy per answer and intervals to Tables 1 to 3 (comments 2, 10)

**Cricket (replaces the energy column of Tables 1 and 3).**

| Setting | Seeds | Accuracy % (interval) [seed range] | Output tokens | mWh per answer | mWh per correct answer |
|---|---|---|---|---|---|
| Base model | 2 evals | 86.38 (84.75-87.98) | 1,585 | 81.71 | 94.73 |
| c = 0 | 3 | 99.85 (99.74-99.93) [99.79-99.88] | 925 | 54.14 | 54.22 |
| c = 0.1 | 5 | 99.28 (99.11-99.44) [98.46-99.88] | 248 | 18.34 | 18.47 |
| c = 0.4 | 5 | 98.05 (97.77-98.31) [95.12-99.62] | 140 | 12.33 | 12.57 |
| c = 1.0 | 3 | 98.50 (98.01-98.93) [97.50-99.67] | 74 | 9.45 | 9.59 |
| Accuracy-gated 0.4 | 3 | 98.90 (98.60-99.18) [98.46-99.33] | 116 | 11.38 | 11.52 |
| Target-length controller | 3 | 99.11 (98.87-99.33) [98.46-99.71] | 108 | 11.71 | 11.81 |

**GSM8K (replaces the energy column of Table 2; all seeds retained).**

| Setting | Seeds | Accuracy % (interval) [seed range] | Output tokens | mWh per answer | mWh per correct answer |
|---|---|---|---|---|---|
| Base model | 1 eval | 91.91 (90.54-93.16) | 776 | 35.75 | 38.90 |
| c = 0 | 3 | 95.73 (94.81-96.58) [95.53-95.92] | 380 | 24.21 | 25.28 |
| c = 0.1 | 3 | 80.37 (79.47-81.22) [49.15-96.11] | 198 | 13.58 | 18.66 |
| c = 0.4 | 3 | 89.78 (88.76-90.74) [79.28-95.68] | 103 | 9.30 | 10.46 |
| Accuracy-gated 0.4 | 2 | 95.32 (94.32-96.24) [95.32-95.32] | 149 | 11.18 | 11.73 |
| Target-length controller | 2 | 93.78 (92.68-94.81) [92.04-95.53] | 348 | 21.25 | 22.81 |

Intervals are conditional on the checkpoints; the seed range is the larger source of variation in every setting
with a length term. The cricket base accuracy and tokens are means of two evaluations (86.50% and 86.25%); energy was
recorded in one of them.

**Paired differences (setting means, shared question resamples).**

| Task | Comparison | Accuracy difference, points (interval) | Token ratio |
|---|---|---|---|
| Cricket | c = 0 minus base | +13.47 (11.87 to 15.09) | 0.58 |
| Cricket | c = 0.1 minus c = 0 | -0.56 (-0.75 to -0.38) | 0.27 |
| Cricket | c = 0.4 minus c = 0 | -1.80 (-2.08 to -1.53) | 0.15 |
| Cricket | c = 1.0 minus c = 0 | -1.35 (-1.83 to -0.90) | 0.08 |
| Cricket | c = 1.0 minus c = 0.4 | +0.45 (-0.09 to 0.95) | 0.53 |
| Cricket | gated minus fixed 0.4 | +0.85 (0.48 to 1.23) | 0.83 |
| Cricket | target-length minus fixed 0.4 | +1.06 (0.73 to 1.38) | 0.77 |
| Cricket | gated minus fixed 0.1 | -0.38 (-0.72 to -0.05) | 0.47 |
| Cricket | target-length minus fixed 0.1 | -0.17 (-0.45 to 0.10) | 0.44 |
| GSM8K | c = 0 minus base | +3.82 (2.99 to 4.71) | 0.49 |

Text consequences: (i) the 0.56-point cost of c = 0.1 against c = 0 on cricket is resolved at the question level for
these checkpoints; (ii) c = 1.0 against c = 0.4 is not resolved, as the manuscript already says; (iii) the adaptive
controllers' advantage over fixed 0.4 is resolved for these checkpoints but includes the repetition-affected run
and unmatched token counts, so the existing caution stays; (iv) the corrected energy per answer for the base model
is 81.71 mWh (the manuscript's 81.83 was a product of means).

### 4.5 Answer repetition (comment 3): add Table 4a and replace the last two paragraphs

**Table 4a. Identical raw outputs (4 per question, fixed sampling-seed schedule, no server-side parser) scored
through the serving parser (`nemotron_v3`, vLLM 0.31) and the training parser (`nano_v3`, vLLM 0.33), followed by the
same answer check. "Doubled" as in Table 4.**

| Adapter | Checkpoint | Serving parser % | Training parser % | Correct only under training parser | Doubled | Outputs with more than one closing marker |
|---|---|---|---|---|---|---|
| Cricket c = 0.4, seed 2 | 50 / 55 / 60 | 95.92 / 95.88 / 93.54 | 99.21 / 99.21 / 99.46 | 79 / 80 / 142 | 78 / 80 / 139 | 147 / 124 / 326 of 2,400 |
| Cricket gated 0.4, seed 3 | 50 / 55 / 60 | 99.08 / 98.21 / 98.46 | 99.08 / 99.71 / 99.67 | 0 / 36 / 29 | 0 / 26 / 21 | 0 / 1,311 / 1,471 of 2,400 |
| GSM8K c = 0.1, seed 3 | 50 / 55 / 60 | 83.51 / 30.76 / 48.48 | 95.45 / 94.96 / 95.11 | 630 / 3,387 / 2,460 | 629 / 3,386 / 2,458 | 5,276 of 5,276 at each |
| GSM8K c = 0.4, seed 3 | 50 / 55 / 60 | 1.86 / 16.77 / 79.47 | 93.33 / 92.38 / 92.78 | 4,826 / 3,989 / 702 | 4,748 / 3,958 / 699 | 5,275 / 5,276 / 5,276 |
| GSM8K c = 0, seed 3 (control) | 50 / 55 / 60 | 96.13 / 95.96 / 95.74 | identical | 0 | 0 | 0 |

> No answer in any collection is correct under the serving parser and wrong under the training parser, and the two
> parsers agree on every answer of the clean adapter and of the unadapted checkpoint. The step-60 serving-parser
> scores of this new collection (79.47%, 48.48%, 93.54%, 98.46%) are close to the original harness scores (79.28%,
> 49.15%, 95.12%, 98.46%), which validates the raw-output path; they are new samples, not a rescoring of the
> original generations, which were not saved with markers. The training reward therefore saw the affected adapters
> as accurate (92 to 95% on GSM8K) while the serving stack scored the same text between 2% and 84%. Serving-parser
> scores of a repeating adapter are unstable across checkpoints five steps apart; the training-parser scores are
> not. Part of the deficit is not a parser artefact: under the training parser GSM8K c = 0.4 seed 3 scores 92.8%
> against 95.7% for the clean c = 0 seed-3 adapter.
>
> **Detector.** A final-answer line is a line matching `^\s*Final answer\s*:` (case-insensitive) in the text after
> the first closing reasoning marker; closing markers are counted on the full raw output. The run with a single
> doubled answer in 5,276 is the GSM8K accuracy-gated run with seed 2.
>
> **Onset.** Only checkpoints 50, 55 and 60 were kept and training generations were not saved. Three of the four
> adapters already repeat at step 50, so their onset is before step 50; the cricket gated run is clean at step 50
> and repeats at step 55 (onset in steps 51 to 55).
>
> **Rerun and format-aware reward (GSM8K, c = 0.4, seed 3, 60 steps, training outputs logged).** An unchanged rerun
> did not reproduce the repetition: at most 1% of training outputs per step had a repeated marker or answer line,
> and the final adapter scores 94.33% (82.7 tokens) under the serving harness against 79.28% for the original run.
> The same seed therefore does not determine the outcome, consistent with generation sampling not being seeded by
> the run seed. A second run made an answer ineligible for reward unless the text after the first closing marker
> contains exactly one final-answer line and the raw output contains at most one closing marker; this rule was fixed
> before training after a check on 1,800 raw training-question outputs (no correct answer of the unadapted
> checkpoint or the clean adapter rejected; all 600 outputs of the repeating adapter rejected). That run scores
> 94.62% (105.4 tokens), not different from the rerun (+0.28 points, interval -0.45 to 1.02). Because the control
> did not repeat, this pair shows that the rule does not harm accuracy; it does not show that the rule prevents
> repetition. The rule as first proposed, counting final-answer lines over the whole raw output, would have rejected
> 243 of 554 correct answers of the unadapted checkpoint, because the answer usually follows the closing marker on
> the same line and the checkpoint drafts answer lines inside its reasoning.
>
> Repetition is thus a run-level outcome observed in 4 of the original 29 runs with length pressure and in 0 of 2
> new runs at an affected setting. Its rate, its cause and the effect of a format-aware reward need several runs per
> arm.

### 4.6 Serving throughput and energy (comment 2): add Table 4b

**Table 4b. Cricket, seed-1 adapters and the unadapted checkpoint, measured with the GPU's cumulative energy counter
sampled every second (NVML), one evaluation per cell (2,400 answers). mWh per correct answer / mWh per answer.**

| Model | Concurrency 16 | Concurrency 64 | Concurrency 128 | Original evaluation of the same adapter, concurrency 64 (15 s power sampling) |
|---|---|---|---|---|
| Base | 170.1 / 146.3 | 82.6 / 71.1 | 55.6 / 48.1 | 94.7 / 81.7 |
| c = 0 | 97.2 / 97.0 | 48.7 / 48.6 | 33.7 / 33.7 | 49.5 / 49.4 |
| c = 0.1 | 43.5 / 43.3 | 22.2 / 22.1 | 17.4 / 17.2 | 23.2 / 23.2 |
| c = 0.4 | 24.3 / 24.2 | 13.2 / 13.2 | 11.0 / 11.0 | 13.1 / 13.0 |
| c = 1.0 | 15.6 / 15.2 | 8.9 / 8.7 | 7.5 / 7.3 | 9.0 / 8.8 |

> Energy per answer depends strongly on the operating point: it falls by a factor of 2.1 to 3.1 from concurrency 16
> to 128. The ordering of settings is the same at every concurrency, but ratios shrink as concurrency rises: the
> unadapted checkpoint uses 3.9, 3.7 and 3.2 times the energy per correct answer of the c = 0.1 seed-1 adapter at
> concurrencies 16, 64 and 128. The manuscript's 5.1-fold figure is the mean over five c = 0.1 seeds at concurrency
> 64 (the seed-1 adapter has longer answers than that mean, 351 against 248 tokens) and should be presented as
> specific to that operating point. For the four adapters, the counter-based repeat at concurrency 64 is within 5%
> of the original evaluation of the same adapter (-1.6%, -4.4%, +1.0%, -0.9%); for the unadapted checkpoint it is
> 13% lower than the original energy evaluation. With one repetition per cell these figures indicate the
> size of measurement variation and are not an estimate of it. Idle power with the model loaded was 470 to 490 W.
> The payback calculation should state its concurrency, and should use energy per answer when comparing adapters
> of similar accuracy.

### 4.7 Training cost (comment 4): add the training-only columns to Table 5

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
| All 35 runs (total) | 35 | 13 | 3,144 | 446.1 | 3,025 | 432.2 |

> Telemetry: `nvidia-smi` on every node of a training job, all 16 GPUs, one sample every 15 seconds (utilisation,
> memory, power); values are means over all samples of a job, start-up included. A spare job is a resume job that
> logged no training step. The 13 spare jobs account for 119 job minutes (32 GPU-hours) and 13.9 kWh, 3.1% of the
> total. Recomputed from the job-level logs the totals are 446 kWh and 838 GPU-hours (first to last sample of each
> job); the manuscript's 451 kWh and 847 GPU-hours used whole job minutes. The differences between settings that the
> text discusses are unchanged; the adaptive baselines are about 9 minutes and 1.1 kWh cheaper per run than Table 5
> showed, because every one of their cricket runs included a spare job.

### 4.7 last paragraph and 4.8 (comment 5): replace the reconciliation sentences

> The two sets of Qwen3.8 figures come from different adapters and different scorers. The historical figures (97.00%
> to 99.17%, 734 to 109 tokens, about 43 GPU-hours) are run `cricket-rlvr-1113` (100 steps), scored with the
> project's own script (`eval.py`: Hugging Face generation, raw text, project parser). Table 6 (96.00% to 100.00%,
> 743 to 119 tokens) is the rerun `cricket-rlvr-1114` (120 steps, a different adapter), scored with the common NeMo
> Gym and vLLM harness. Under the project script the rerun adapter scores 99.96% with 119 tokens and the unadapted
> model 97.00% with 734 tokens; under the common harness the unadapted model scores 96.00% with 743 tokens. Both
> evaluations are kept and labelled; neither supports a controlled comparison of reinforcement learning with
> distillation.

### 4.9 (new) Normalisation control (comment 0)

**Table 7. GSM8K, seed 1: original runs (advantage divided by the group reward standard deviation) and runs with
that division removed and nothing else changed. Paired question bootstrap.**

| c | Original: accuracy % / tokens | No division: accuracy % / tokens | Accuracy difference (interval) | Token ratio, no division / original |
|---|---|---|---|---|
| 0 | 95.92 / 451 | 96.15 / 430 | +0.23 (-0.36 to 0.82) | 0.95 |
| 0.1 | 96.11 / 201 | 96.02 / 249 | -0.09 (-0.74 to 0.53) | 1.24 |
| 0.4 | 94.37 / 88 | 95.92 / 215 | +1.55 (0.80 to 2.33) | 2.43 |

> At c = 0 the two implementations give the same result, as expected for a 0/1 reward. With a length term the
> division amplifies length pressure: without it, c = 0.4 yields 215 tokens instead of 88 and loses no accuracy
> against c = 0 (-0.23 points, interval -0.85 to 0.38), whereas the original c = 0.4 run loses 1.55 points. Lengths
> still decrease with c in both implementations (430, 249, 215 against 451, 201, 88). The coefficient values in this
> report are therefore specific to group-standardised advantages. One seed per cell: this is a diagnostic, and seed
> variation at c = 0 alone spans 253 to 452 tokens in the original runs. The loss already averages over all valid
> generated tokens of a step, so no separate loss-aggregation control was run.

Training cost of the five new runs: 80 to 117 job minutes and 10.9 to 16.4 kWh each (4 nodes).

### 5 Discussion: adjust three statements

- "Reward design and interpretation": replace the last two sentences with the finding of Section 4.9.
- "Implications for this setting": add that on GSM8K the accuracy gain is recoverable by a larger token budget and
  the result is a token saving, while on cricket about 4 points remain.
- "Adaptive controllers": unchanged.

### 6 Limitations: update

- Attribution: remove "No higher-token-limit or concise-prompt baseline ... is reported"; keep that the cricket
  remainder is in-distribution and that generations are not paired.
- Repetition: replace with "The parser replay uses new samples, not the original generations. The rerun and the
  format-aware run are one run each; the rerun did not repeat, so neither the cause of repetition nor the effect of
  the reward change is established."
- Energy: add "Table 4b has one repetition per cell and one adapter per setting."
- Normalisation: "One seed, one task."
- Uncertainty: "Intervals are conditional on checkpoints; no hierarchical interval over training seeds is given."

### Appendix B (comment 8)

Add the pinned revisions (model `a9904d24...`, dataset `ad669766...`, source data `a2518e9d...`, NeMo RL `a03ffa1`,
NeMo Gym `9e2e5d0`, Automodel `b916107`, vLLM 0.33.0 training / 0.31.0 evaluation, NeMo Gym 0.7.0 evaluation) and the
new scripts: `nemotron/ctrl_eval.sbatch`, `ctrl_submit.sh`, `raw_dump.py`, `parser_rescore.py`, `ctrl_energy.py`,
`paper/editorial/analysis.py`, `replay_summary.py`, `make_control_figure.py`; training switches `NRL_NORMALIZE`,
`NRL_FORMAT_RULE`, `NRL_LOG_ANSWERS`. The saved configs of all 35 sweep runs differ from one another only in seed,
data path, environment config file (coefficient or controller), log paths and validation-set size
(`results/analysis/config_diffs.tsv`). **[AUTHOR]** public repository URL and licence statement.

---

## C. Open items

1. **Author input:** seed-count explanation (comment 1), authors and disclosures (6), public code URL and licences (8).
2. **Not run, by scope:** harder or out-of-domain benchmark (MATH-500), pass@k with 16 samples, parser replay for all
   35 adapters, three repetitions per energy cell, seeds 2 and 3 of the no-std control. Needed only if the
   corresponding broader claims are kept.
3. **Suggested if the repetition claim matters:** several runs per arm (for example 5 unchanged and 5 format-aware at
   GSM8K c = 0.4) to estimate how often repetition occurs and whether the rule changes that. About 125 GPU-hours per
   5 runs.
4. **Minor:** gradient-norm clipping value on the Automodel path is not yet confirmed from the saved config;
   generation-seed behaviour of the async vLLM worker is inferred from the synchronous worker's code.
5. **Known logging limitation:** in resumed runs the training-output log (`answers.jsonl`) contains the steps after
   the last checkpoint twice; use timestamps to drop the superseded entries before plotting per-step curves.
