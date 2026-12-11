# Paper (Dec 11) and presentation (Dec 1–4)

## Paper plan (main text 5–9 pages, about 8 expected; plus references and appendix)

Built around one figure: **Δ_T (decades of shrinkage) for each task, with its three factors**, next to the E0 figure.

| Section | Pages | Content | Source |
|---|---|---|---|
| 1. Introduction | 1 | The question; Jev as the motivating System One model; contribution: shrinkage as a law over tasks and targets, not one number | RESEARCH_QUESTION.md |
| 2. Background | 1 | Capacity per parameter (2 / 3.6 bits); why size helps (manifold, quanta); measured shrink factors; closest work | PAPERS_READ.md |
| 3. Framework | 1.5 | Definitions; log10 R = Δ + δ·logit(u); R = R_head × R_infer × R_adapt; knowledge floor; hypotheses | FRAMEWORK.md §1–5 |
| 4. Evidence from published tables (E0) | 1 | GPT-3 vs T5: spread over three decades; format and knowledge | FRAMEWORK.md §6 |
| 5. Controlled ladder (E1, E2) | 2 | Curves per family; law table; BoolQ with vs without passage | E1, E2 |
| 6. Mechanisms and honesty (E3, E6) | 0.5–1 | Decision horizon; calibration along the ladder | E3, E6 |
| 7. Discussion and limits | 0.5 | What it means for models like Jev; black-box sizes; contamination; accuracy = agreement with labels | |
| Appendix | — | Prompts, hyperparameters, all fits, scorecard of tests, AI-use statement | |

## Slides (8 minutes sharp, at most 10 content slides)

1. The question and Jev. 2. Why the output alone cannot explain it: R_head table. 3. The law in one picture
(Δ, δ). 4. E0 figure. 5. Design: one family, three readouts. 6. E1 curves for a reading task. 7. E1 curves for a
knowledge task. 8. E2 result (BoolQ with vs without passage). 9. Decomposition and scorecard. 10. Takeaways and limits.

## Course requirements to tick
* Public code repository (push `JEV_shrinkage/` without `results/preds` or checkpoints; see `.gitignore`).
* Colab notebook with a small runnable experiment: `notebooks/colab_small_experiment.ipynb`.
* AI-use disclosure in the paper and slides.
* LaTeX: start from round 1's `~/Desktop/JEV/report/preamble.tex` for a consistent style; compile on Overleaf (no
  LaTeX on the Mac).
