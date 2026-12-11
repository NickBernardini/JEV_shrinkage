# E4: task-aware pruning (stretch goal; protocol only)

## Goal
A top-down check of the same floor E1 measures bottom-up. Prune a fine-tuned decision model further and further,
using that task's examples to decide what to keep, and find where accuracy collapses. If a fraction p of weights can
go at little loss, then the task needs at most (1 − p) of the model: R ≥ 1/(1 − p) relative to that model.

Prediction (H1, and Ghita et al. 2026): knowledge tasks (MMLU, BoolQ without passage) collapse at smaller p than
reading tasks (IMDB, AG News, BoolQ with passage).

## Protocol
1. Start from the fine-tuned Pythia-1.4B of each task (`run_finetune.py --save_dir`).
2. Unstructured magnitude × activation pruning (Wanda: score |w| · ||x||, computed on 256 training inputs of the same
   task) at p ∈ {0.1, 0.2, …, 0.9}, layer by layer, without retraining.
3. Optional: a short recovery fine-tune (100 steps) after each level.
4. Record test accuracy at each p; collapse point p* = largest p with accuracy ≥ 0.95 × unpruned accuracy.

## Outputs (when run)
`results/pruning_<task>.csv` (p, accuracy), p* per task, and the bound 1/(1 − p*).

## Caveat
Unstructured sparsity reduces nonzero parameters, not dense matrix sizes; report it as "nonzero parameters". LLM-Sieve
(Reda et al. 2025) reports 20–75% removable at 1–5% loss on 3.8B–70B models, so expect bounds of roughly 1.25–4×.
