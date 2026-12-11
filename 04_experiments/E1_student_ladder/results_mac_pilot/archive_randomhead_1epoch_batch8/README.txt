Superseded fine-tuning results (typed_noul only), kept as a record. Recipe: random head (PyTorch default init),
1 epoch, batch 8, full fine-tuning lr {5e-5, 1e-4} for 70M/160M, LoRA r=32 for 70M-410M.
Outcome: the models learned little beyond the per-question prior (validation accuracy about 0.60-0.68, below the
frozen-feature linear probe at about 0.75); the 160M lr=1e-4 run died of an MPS out-of-memory error (two models in
memory at once). Replaced on 2026-11-21 20:25 by LP-FT (head initialised from the linear probe), batch 16,
lr {1e-5, 3e-5}, one model in memory at a time; LoRA dropped from the Mac pilot (too slow; the probe family covers
70M-1.4B). See 05_process/LAB_LOG.md.
