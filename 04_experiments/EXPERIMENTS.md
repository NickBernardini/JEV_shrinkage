# Experiments overview

Each experiment has its own folder with a README (protocol), scripts and `results/`. Shared code is in `shrinklab/`;
shared settings in `E1_student_ladder/config.json`. Commands in order: `05_process/STEP_BY_STEP.md`.

| | Experiment | Tests | Uses | Compute | Priority | Status (2026-11-29) |
|---|---|---|---|---|---|---|
| E0 | Shrink ratios from published tables (GPT-3 prompted vs T5 fine-tuned, SuperGLUE) | H0, H1, H2 (first look); gave H1b | published numbers only | 1 min, laptop | core | **done** |
| E0b | Shrink ratios on typed-decisions (Jev's benchmark) from its leaderboard: prompted general LLMs vs general decision models vs specialists, read off each family's size frontier | H0a on the vendor task; splits R into "decision format" × "task labels" | ~90 published scores (`typed_decisions_leaderboard.csv`) | seconds, laptop | core | **done** |
| E1 | Student ladder: each model size used three ways (prompt, probe, fine-tune) | H0a, H0, H1b, H2, R decomposition | Pythia 70M–12B; Qwen2.5 0.5B–14B for knowledge tasks | Colab A100 or MIT cluster, ~1–2 GPU-days | core, critical path | **done** on MIT Engaging (Pythia 70M–12B, 8 tasks; Qwen2.5 0.5B–14B, 5 tasks); results in FRAMEWORK §6c |
| E2 | Open vs closed book: BoolQ with and without the passage | H1 (causal) | E1 scripts on task `boolq_closed` | adds one task to E1 | core | **done** (with MMLU as the second knowledge task) |
| E3 | Decision horizon: inputs cut to their first n tokens | H3 | E1 models (prompted, and fine-tuned checkpoints) | inference only, ~1 h | core | **done** (8 reference models) |
| E4 | Task-aware pruning of a fine-tuned model | H1 top-down; bound R ≥ 1/(1 − pruned share) | one fine-tuned 1.4B model per task | moderate GPU | stretch | protocol only |
| E5 | Intrinsic dimension per task | cost of specifying a decision | LoRA-rank sweep as a proxy | moderate GPU | stretch | protocol only |
| E6 | Calibration along the ladder | H4 | E1 predictions (no new runs) | minutes, laptop | core | **done** (both ladders) |
| E7 | Decision depth: a linear probe after every block; first sufficient layer l*, MDL of the labels, labels needed | where inside the network a decision becomes readable; R_depth | E1 items; every model of both ladders | cluster, overnight (with E9: 36 jobs, ≤ 5.1 h each) | core | **done** 2026-11-25 (FRAMEWORK §6e) |
| E8 | Everything in bits: usable information, information-matched R, complementarity, passage and format bits | H1 measured directly; R with bits as the yardstick | E1 predictions (no new runs) | minutes, laptop | core | **done** 2026-11-24 (FRAMEWORK §6d) |
| E9 | Controls: generative fine-tuning (word-output layer kept); instruction-tuned Qwen2.5 prompted | where the saving comes from; whether base prompting is simply bad | E1 recipe and items; Qwen2.5-Instruct 0.5B–14B | cluster (see E7) | core | **done** 2026-11-25 (FRAMEWORK §6f) |
| E10 | Shannon information of the inputs: code length of every test input under all 13 models, in total and for strings of length t | bits a general model must model per input vs the ≤ 2 a decision needs (H(X) vs H(Y)) | E1 test items and strings; Pythia 70M–12B, Qwen2.5 0.5B–14B | cluster, 12 jobs of ≤ 1.5 h | core | **done** 2026-11-29 (FRAMEWORK §6g) |

## Rules shared by all experiments

1. **Same items for every model.** Test, validation and training subsamples are drawn once with seed 0 (config.json);
   every model of every family sees them. This makes the paired bootstrap valid.
2. **Same prompt text for every family.** Prompted, probed and fine-tuned models read identical inputs
   (`shrinklab/data.py: render`); only the readout differs.
3. **Same training budget for every size.** 5,000 labelled examples (Mac pilot: 2,000), one epoch, learning rate
   chosen on validation from a two-value grid that depends only on size.
4. **Sizes are measured, not assumed.** Parameter counts come from the loaded model; the deployed size of each family
   is recorded (prompt: whole model; probe: embedding + kept blocks + K-way head; fine-tune: backbone + head).
5. **Uncertainty everywhere.** Paired bootstrap over test items (500 resamples) for every curve, ratio and factor;
   90% intervals reported.
6. **No training on Jev's published answers** (licence). Labels are gold labels, or teacher answers for typed-decisions.
7. **Log every change** (dates, what changed, why) in `05_process/LAB_LOG.md`.

## What each experiment produces for the paper

* E0: Figure "shrinkage spans three decades" + table of Δ, δ (published data).
* E0b: Figure "three frontiers on typed-decisions" + table of R_total, R_format, R_task and Jev's effective sizes.
* E1: the main figure (accuracy vs size, three families, per task) and the law table (Δ, δ, R_head, R_infer, R_adapt).
* E2: the causal H1 number: Δ(BoolQ with passage) − Δ(without), with interval.
* E3: h90 per task and its correlation with Δ.
* E6: calibration slopes per family (honesty under shrinkage).
* E7: depth profiles (probe accuracy after every block) and the depth table (l*/L, d50/d90, R_depth, MDL, labels).
* E8: the bits table (usable information, complementarity) and the complementarity figure.
* E9: generative vs K-way fine-tuning figure; ratios against instruction-tuned prompting (last column of the ratio table).
* E10: H(X) ≤ (bits and bits per character) next to H(Y) and I(X;Y) ≥; length-t and scaling figures (guide).
* Scorecard (FRAMEWORK.md §7): every test, its statistic, interval and verdict.
