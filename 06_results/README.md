# Results used in the paper

Only final outputs live here; every file is produced by a script (never edited by hand). The paper cites only this
folder.

| File | Made by | What |
|---|---|---|
| `tables/e0_summary.md` | `04_experiments/E0_published_tables/run_e0.py` | E0 table: log10 R at every T5 size, Δ and δ with 90% intervals, H1 permutation tests |
| `tables/e0_matched_ratios.csv` | same | every T5 point: matched GPT-3 size, log10 R, bound type |
| `tables/e0_law_fits.csv` | same | per task: fitted m, s for both families, Δ, δ, R(u) with intervals |
| `figures/e0_curves.png` | same | accuracy vs size, GPT-3 prompted vs T5 fine-tuned, 8 tasks |
| `figures/e0_shrink_vs_target.png` | same | log10 R vs target u, fitted law and nonparametric points |
| `tables/e0b_summary.md` | `04_experiments/E0_published_tables/run_e0b.py` | E0b table: sizes each family needs on typed-decisions, R_total, R_format, R_task, Jev's effective sizes |
| `tables/e0b_ratios.csv` | same | per target accuracy: log10 sizes, log10 R (interpolated and step), 90% bootstrap intervals |
| `tables/e0b_frontiers.csv` | same | the models on each family's frontier (size, accuracy) |
| `figures/e0b_typed_decisions.png` | same | accuracy vs stated size, three families and their frontiers, Jev's level |
| `tables/e1_{pythia,qwen}_cross_task.md` | `04_experiments/E1_student_ladder/analyze.py` on the cluster runs, copied by `scripts/collect_results.py` | **start here for E1/E2**: matched-accuracy ratios (best decision model vs prompted, above the noise), fitted R(u) where both curves were measured, the half-way fits with extrapolations flagged |
| `tables/e1_{pythia,qwen}_summary_<task>.md` | same | per task: every model's accuracy, every matched ratio (with bound and noise flags), the fitted law and its decomposition, Jev's effective size |
| `tables/e1_{pythia,qwen}_law_fits.csv` | same | per task: Δ, δ, R(u) for every comparison, 90% intervals, `extrap_*` = decades outside the measured sizes |
| `tables/e1_{pythia,qwen}_matched_ratios.csv` | same | every decision model: matched general size, log10 R, bound type, `above_noise` |
| `tables/e1_{pythia,qwen}_jev_effective_size.csv` | same | size at which each family reaches Jev's published accuracy (never Jev's real size) |
| `tables/e1_{pythia,qwen}_bykind_typed_all.csv` | same | typed_all accuracy by question kind (yes/no, choice, score) for every model |
| `figures/e1_{pythia,qwen}_curves_<task>.png` | same | accuracy vs size, every family, floor, ceiling, Jev's level |
| `tables/e1_finetune_recipe_test.md` | `cluster/pick_recipe.py` (after `cluster/ft_diag.sbatch`) | the five fine-tuning recipes against the probe; the one chosen by the fixed rule |
| `tables/e3_horizon_summary.csv`, `tables/e3_curves/` | `04_experiments/E3_decision_horizon/run_horizon.py` on the cluster, merged by `scripts/merge_results.py` | h90, γ, median field length, full-input accuracy per task and reference model; D(n) and A(n) curves |
| `tables/e6_{pythia,qwen}_{summary.md,slopes.csv,calibration.csv}` | `04_experiments/E6_calibration/run_calibration.py` | calibration per model (ECE before/after temperature, AUROC, log loss, Brier) and slopes against log size |

Mac pilot outputs (`04_experiments/E1_student_ladder/results_mac_pilot/`) are kept for the record but not used.
