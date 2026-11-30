# GPU utilisation tests (2026-11-30)

Kept apart from SWEEP_RESULTS.md, the reports and the paper on purpose: these runs are not part of the paper's results.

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

### Full run on one node

`onenode-c0.4-s1`: 60 steps from scratch on one node with NRL_MB=8, otherwise the settings of `sweep-c0.4-s1`
(coefficient 0.4, seed 1, 512 answers per step); same NeMo Gym evaluation (600 questions x 4 answers).
Training power and utilisation are averages over the whole job from the 15 s GPU log.

| Run | Train job | Nodes (GPUs) | NRL_MB | Train time | GPU-hours | GPU util | Power/GPU | Train energy | Peak mem | Accuracy | Tokens/answer | mWh per correct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sweep-c0.4-s1 | 154060 | 4 (16) | 1 | 1:15:03 | 20.0 | 23% | 538 W | 10.8 kWh | 149 GiB | 99.62% (2,391/2,400) | 155 | 13.07 |
| onenode-c0.4-s1 | 185269 | 1 (4) | 8 | 1:17:25 | 5.2 | 30% | 623 W | 3.2 kWh | 279 GiB | 99.42% (2,386/2,400) | 79 | 9.30 |

Evaluation job 185271. The resume job 185270 found training complete and exited. Peak memory of 279 GiB is almost
the whole GPU (286,524 MiB), so NRL_MB=8 is at the limit; a smaller value (4) is safer. One seed only: the accuracy
and answer-length differences are within the spread seen across seeds at coefficient 0.4 (95.12-99.62%, mean 140 tokens).
