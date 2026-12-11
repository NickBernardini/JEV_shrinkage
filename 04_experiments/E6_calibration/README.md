# E6: honesty of probabilities along the ladder

**Status: done 2026-11-22** on the cluster runs of E1 (`results_cluster/` for Pythia, `results_cluster_qwen/` for
Qwen2.5; copied to `06_results/tables/e6_*`). H4 is not supported as stated: smaller models rank worse too, and
fine-tuned Pythia grows *more* overconfident as it grows on ANLI and both BoolQ tasks; one temperature brings median
ECE from 0.08–0.15 to 0.02–0.04 at every size (FRAMEWORK §6c, LAB_LOG 2026-11-22). Uses E1's saved predictions; no
new model runs.

## Goal and hypothesis
H4: smaller students keep ranking quality (AUROC) but become overconfident (higher ECE, fitted temperature above 1)
faster than they lose accuracy. This carries round 1's finding (Jev's gap is ranking, not confidence; temperatures
1.03–1.59) into the size dimension.

## Metrics (round-1 conventions, `shrinklab/metrics.py`)
Accuracy; log loss (probabilities floored at 0.005); Brier; ECE with 15 equal-width confidence bins; AUROC of the top
probability for correctness; temperature cross-fitted on the test set (fit on one half, apply to the other) and the ECE
after scaling.

## Steps
`python 04_experiments/E6_calibration/run_calibration.py` after E1. For each task and family it fits each metric against
log10 size and bootstraps the slope (same resampled items for every model).

## Outputs
`results/calibration.csv` (every model), `results/slopes.csv` (slope per decade with 90% interval), `results/summary.md`.

## How to read it
A slope is the change per factor of 10 in size. H4 expects: error slope negative; ECE and log-temperature slopes
negative and large relative to their typical values; AUROC slope near 0. Compare families: prompted models may be
badly calibrated at every size (round 1 found Choice answers pushed to 0 or 1), fine-tuned ones mainly at small sizes.
