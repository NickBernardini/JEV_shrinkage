# Report: "How much smaller can a model be if it only has to decide?"

7-page project report (MIT 9.520/6.7910, Fall 2026, group 13), written 2026-11-22 from the E1–E6 results.

## Compile on Overleaf
1. Overleaf → New Project → Upload Project → choose `JEV_shrinkage_report_overleaf.zip`.
2. Compiler: pdfLaTeX (the default). `main.tex` is the main file. No BibTeX step: references are inline.
Packages used are all in TeX Live (geometry, lmodern, microtype, booktabs, tabularx, tikz, caption, titlesec,
enumitem, multicol, hyperref).

## Files
| File | What |
|---|---|
| `main.tex` | the report (text, tables, Figure 1 drawn in TikZ, references) |
| `figures/fig2_curves.pdf` | Figure 2: accuracy vs size, four task–family pairs |
| `figures/fig3_ratios.pdf` | Figure 3: shrink ratio per task and family |
| `make_figures.py` | draws Figures 2 and 3 from `data/` and prints the conservative ratios used in Table 2 |
| `data/curves.csv`, `data/matched.csv`, `data/refs.csv` | exported by `scripts/export_report_data.py` from the E1 analysis (`04_experiments/E1_student_ladder/results_cluster{,_qwen}/analysis/`) |

## Where every number comes from
* Table 2 "Measured" and "Lower bound": `make_figures.py` output (best decision model per size; ratio against the better
  of zero-shot and 5-shot prompting; only ratios above the noise).
* Table 2 "Fitted": `06_results/tables/e1_{pythia,qwen}_law_fits.csv` (`log10R_*_u*` columns with `_lo`/`_hi`), the
  smaller of the zero-shot and 5-shot comparisons where both curves were measured.
* Decomposition (36x / 1.4x / 1.07x): `e1_qwen_law_fits.csv`, typed_all, `Delta_infer`, `Delta_adapt`, `Delta_head`.
* Horizons: `06_results/tables/e3_horizon_summary.csv`. Calibration: `06_results/tables/e6_*`.
* Recipe test: `06_results/tables/e1_finetune_recipe_test.md`. Prior evidence (GPT-3 vs T5; leaderboard):
  `06_results/tables/e0_summary.md`, `e0b_summary.md`.

To regenerate the figures: `python make_figures.py` (needs pandas and matplotlib).
