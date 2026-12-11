# E0: shrink ratios from published tables

**Status: done (2026-11-21).** Results: `results/e0_summary.md`, `results/e0_curves.png`, `results/e0_shrink_vs_target.png`.

## Goal and hypotheses
A first measurement of shrinkage on existing numbers, before any compute: does the shrink ratio differ across tasks
(H0), is it smaller when the answer needs knowledge not in the input (H1), and does it change toward the ceiling (H2)?

## Inputs
* General family: GPT-3, prompted, 8 sizes (125M, 350M, 760M, 1.3B, 2.7B, 6.7B, 13B, 175B), zero-, one- and few-shot
  (K = 32), SuperGLUE dev sets. Brown et al. 2020, Table H.1 → `03_data/raw/published/gpt3_tableH1_superglue.csv`.
* Decision family: T5 fine-tuned per task, 5 sizes (60M, 220M, 770M, 3B, 11B), SuperGLUE test sets. Raffel et al. 2020,
  Table 14 → `t5_table14_superglue.csv`.
* Floors (most-frequent-class), ceilings (max of human estimate and best published), split sizes, and the a priori
  "answer in input" label → `superglue_task_meta.csv`.

## Steps (`run_e0.py`)
1. General curve per task = best prompting setting at each size (generous to GPT-3, so R comes out conservative).
   Settings with a 0.00 entry (no usable answer format: CB and WiC zero-shot) are dropped. Few-shot-only is also
   computed (`general = few` in the CSVs).
2. **Nonparametric ratio** at each T5 size: monotone (isotonic) version of the GPT-3 curve, interpolated in log10 N to
   the T5 accuracy. If GPT-3 never gets there: lower bound ('>'). If GPT-3's smallest model is already better: upper
   bound ('<').
3. **Parametric law**: fit A(N) = f + (c − f)·σ(s(log10 N − m)) to each family (weights = binomial n/p(1−p)), giving
   Δ = m_gen − m_dec and δ = 1/s_gen − 1/s_dec. Fits that do not pin m inside 10⁵–10¹⁵ are flagged "not estimable".
4. **Uncertainty**: parametric bootstrap, 500 draws, each accuracy redrawn as Binomial(n, p)/n; 90% intervals.
5. **H1 check**: exact permutation test over all 70 splits of the 8 tasks into 4 + 4 (answer in input vs not), on the
   median log10 R per task. A post hoc format split (ReCoRD, COPA vs the rest; 28 splits) is reported and labelled as
   post hoc.

Run: `python 04_experiments/E0_published_tables/run_e0.py` (about 1 minute).

## Outputs
`e0_matched_ratios.csv` (every T5 point), `e0_law_fits.csv` (m, s, Δ, δ, R(u) and intervals per task and general
curve), `e0_task_medians.csv`, `e0_summary.md`, two figures. Copies of the summary, CSVs and figures go to `06_results/`.

## Result in brief
Shrinkage runs from below 1× (ReCoRD, COPA at small sizes: the prompted general model is better) to above 2,900×
(RTE, WiC: the largest GPT-3, 175B, never reaches T5-Small's 60M score, and 175B/60M ≈ 2,900). Label-word tasks with the answer in the input: Δ = 2.9–3.6 decades. ReCoRD and COPA: Δ = −0.5 and 0.3.
Shrinkage grows toward the ceiling (δ > 0) where it can be estimated. The a priori label explains part of the spread
(p = 0.13); the post hoc format label more (p = 0.036, hypothesis H1b). Discussion: `02_framework/FRAMEWORK.md` §6.

## How to read it, and its limits
log10 R = 3 means the fine-tuned model is 1,000× smaller at the same accuracy. The two families differ in training
data (~300B vs ~1T tokens, T5 also multi-task pre-trained), split (dev vs test) and architecture, so E0 motivates the
design but cannot isolate the output format. E1 does.

## E0b: the same question on Jev's own benchmark (typed-decisions leaderboard)

**Question.** On typed-decisions, how much smaller is a decision model than a prompted general model at the same
accuracy, and how much of that comes from training for typed decisions in general versus fitting this task's labels?

**Data.** About 90 published scores on the same 2,000 test decisions, with the size each source states
(`03_data/raw/published/typed_decisions_leaderboard.csv`): 6 prompted general LLMs (Qwen 0.6B–27B), 35 general
decision models (trained for typed decisions on other data, zero-shot here), 52 specialists (fitted on the
benchmark's train split). Ensembles, mixture-of-experts models, hand-built rules and unknown sizes are kept in the
file but left out of the analysis (column `frontier`).

**Method.** The families mix architectures and recipes, so each is summarised by its **frontier**: the best accuracy
of any listed model at or below a size. The size a family needs for accuracy a is read off its frontier (log-linear
interpolation; the step version is also saved). Then
`R_total = N_prompted / N_specialist = R_format × R_task`, with `R_format = N_prompted / N_general_decision` and
`R_task = N_general_decision / N_specialist`. Uncertainty: parametric bootstrap, each score redrawn as
Binomial(1,000, p)/1,000 (2,000 decisions, but 5 per case), frontiers recomputed each time.

**Run.** `python 04_experiments/E0_published_tables/run_e0b.py` (seconds). Outputs `results/e0b_summary.md`,
`e0b_ratios.csv`, `e0b_frontiers.csv`, `e0b_typed_decisions.png` (copied to `06_results/`).

**Result (2026-11-21).**
* At the teacher-agreement level (0.735) the specialist frontier needs about **0.11B** parameters, general decision
  models about **3.9B** and prompted general LLMs about **26B**: **R_total ≈ 230×** (90% interval 160–260×),
  **R_format ≈ 7×**, **R_task ≈ 34×**.
* R_total rises with the target, from 155× at 0.55 to 230× at 0.735 (δ > 0, as in E0).
* Jev 1.13.0 (0.727) sits where a prompted Qwen of about 24B, a general decision model of about 3.8B, or a
  specialist of about 0.1B would sit. These are effective sizes, not Jev's size.

**Limits.** The families differ in more than the output: pretraining data, architecture, generation (Qwen3 to
Qwen3.8), and most rows are reported by their creators. Specialists above 0.735 have partly learned the teacher's
habits. The frontier takes a maximum over many models, which favours families with more entries; the bootstrap
includes that selection but not differences in effort. E1 holds everything but the readout fixed.
