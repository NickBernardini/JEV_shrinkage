# Final paper and step-by-step guide (updated 29 Nov 2026: E10 added)

* `paper.tex` / `paper.pdf`: the 8-page paper with all core results (E0–E10).
* `explainer.tex` / `explainer.pdf`: the 12-page plain-language guide to the whole study.
* `figures/`: vector figures. Both documents use `fig2_curves`, `fig3_ratios`, `fig4_bits_controls` and `fig5_depth`;
  the guide also uses `fig7_entropy` (E10). `fig6_labels` (label efficiency) is kept but no longer used by either
  document (the guide dropped it to stay at 12 pages; its numbers are in the depth table).
* `make_report_figures.py` (Figures 2–3, from `data/`), `make_new_figures.py` (Figures 4–6, from
  `06_results/tables/` and `07_paper/bundle/`) and `make_entropy_figure.py` (`fig7_entropy`, from `data_e10/`, copies
  of `06_results/tables/e10_*.csv`): run from this folder to regenerate `figures/`.
* `*_overleaf.zip`: each document with the figures it uses, ready to upload to Overleaf.

Compile: `pdflatex paper.tex` twice (same for `explainer.tex`). Every number was checked against `06_results/tables/`.
