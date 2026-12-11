# E3: decision horizon

**Status: done 2026-11-22 on MIT Engaging** (8 reference models: prompted Pythia-12B on IMDB and AG News, the only
tasks where prompted Pythia is clearly above chance; fine-tuned Pythia-1.4B on IMDB, AG News, BoolQ, ANLI, typed_all,
typed_noul; `cluster/e3_horizon.sbatch`). Results: `results_cluster/horizon_summary.csv`, copied to
`06_results/tables/e3_horizon_summary.csv`. H3 is not supported: the typed tasks need nearly the whole case (h90 of
200–290 tokens) yet shrink the most, as does AG News (h90 17 tokens); see FRAMEWORK §6c and LAB_LOG 2026-11-22.
Inference only.

## Goal and hypothesis
H3: tasks whose answer is settled by the first few words of the input shrink most. The idea is borrowed from
Cagnetta et al. 2026, where the decay of next-token uncertainty with context length predicts data-limited scaling
exponents. Here the quantity is the uncertainty of the *decision* as more of the input is read.

## Definitions
* Main field: the long part of the input (review, article, passage, premise; the question for closed-book BoolQ and
  MMLU). Everything else, including the question and the answer options, is always kept.
* D(n): share of test items whose decision with only the first n tokens of the main field differs from the decision
  with the full input. D(full) = 0 by construction.
* h90: smallest n with D(n) ≤ 0.10 (log-linear interpolation between grid points): 90% of decisions are already
  settled. Units: tokens of the model's tokenizer.
* γ: slope of log D(n) against log n for n ≥ 4, i.e. D(n) ≈ n^(−γ).

Example: if a sentiment model's decisions stop changing after about 30 tokens of a 230-token review, h90 ≈ 30.

## Inputs and models
Test items of each E1 task (1,000, seed 0). Lengths n ∈ {0, 4, 8, 16, 32, 64, 128, 256}. Two reference models per
task, so the task ranking can be checked for agreement: the largest prompted Pythia that is clearly above chance, and
the largest fine-tuned decision model (saved by `run_finetune.py --save_dir`).

## Steps
```bash
python 04_experiments/E3_decision_horizon/run_horizon.py --task imdb --model EleutherAI/pythia-6.9b --family prompt
python 04_experiments/E3_decision_horizon/run_horizon.py --task imdb --model /content/ckpt/imdb/EleutherAI__pythia-1.4b --family finetune
```
Repeat for every task. `analyze.py` (E1) reads `results/horizon_summary.csv` and reports Spearman(h90, Δ).

## Outputs
`results/horizon_<task>_<family>_<model>.csv` (n, D(n), A(n)) and `results/horizon_summary.csv` (h90, γ, median field
length, full-input accuracy).

## How to read it
H3 predicts a negative rank correlation between h90 and Δ across tasks. With 4–6 tasks the test is weak; report it
as supporting evidence. Normalising h90 by the median field length gives a second view (how much of the input is
needed, not how many tokens).
