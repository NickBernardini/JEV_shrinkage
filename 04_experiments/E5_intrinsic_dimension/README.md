# E5: cost of specifying a decision (stretch goal; protocol only)

## Goal
Aghajanyan et al. 2021 found that about 200 free numbers reach 90% of full fine-tuning on MRPC: once a reader exists,
telling it which decision to make is cheap. E5 measures that cost per task, separately from storing facts, to support
the claim that R_infer can be removed almost for free.

## Protocol (simpler proxy than random-subspace training)
1. Fix one backbone (Pythia-410M).
2. Fine-tune with LoRA at ranks r ∈ {1, 2, 4, 8, 16, 64} (trainable parameters counted exactly) on each task, same
   data and schedule as E1.
3. d90 = smallest trainable-parameter count reaching 90% of full fine-tuning's headroom (u).
4. Compare d90 across tasks and with Δ_infer from E1.

## Outputs (when run)
`results/lora_rank_<task>.csv` (rank, trainable parameters, accuracy) and d90 per task.

## How to read it
If d90 is tiny (thousands of numbers) for every task, specifying the decision is not where the parameters go; the
cost sits in reading and stored facts, as FRAMEWORK.md §4 argues.
