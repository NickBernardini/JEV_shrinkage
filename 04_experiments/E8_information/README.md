# E8: the shrinkage study in bits

**Question.** Accuracy only looks at the top answer. How much does each model actually *know* about the answer, in
bits per decision, and does the shrinkage look the same when models are matched on information instead of accuracy?
Does the big prompted model know anything the small decision model does not?

**Data.** No model is run: everything comes from the per-item predictions E1 saved (same 2,000 test items, 600 for
Jev yes/no). Definitions in `shrinklab/info.py`; tests in `tests/test_info.py`.

| Quantity | Meaning |
|---|---|
| H(Y) | Shannon entropy of the test answers (per question type for Jev's tasks): what a perfect model must supply |
| H_floor | cross-entropy of the training answer frequencies on the test items: what is left after ignoring the input |
| I = H_floor − CE | usable information (V-information, Xu et al. 2020), after a cross-fitted temperature |
| I, bias-corrected | prompted models only: temperature plus one bias per answer, cross-fitted on labelled test halves (an upper bound in prompting's favour) |
| format bits | prompted models: −log2 of the probability put on the answer words at all |
| information-matched R | E1's matched ratio with bits instead of accuracy; noise rule: I > 2 s.e. and > 10% of H_floor; lower bounds must beat the best prompted model by 2 s.e. of the paired difference; the smaller ratio of zero- and 5-shot |
| complementarity | pool two models (one weight each + one bias per answer, cross-fitted); bits one adds to the other |
| passage bits | BoolQ: CE without the passage − CE with it, same questions and model |

**Run** (from the project root, after E1's analysis):
`python 04_experiments/E8_information/run_information.py --results 04_experiments/E1_student_ladder/results_cluster 04_experiments/E1_student_ladder/results_cluster_qwen`,
then `python 04_experiments/E8_information/make_figures.py`. Outputs: `results_pythia/`, `results_qwen/`
(`summary.md` and CSVs), `figures/` (`fig_bits`, `fig_complement`, `fig_format`). Run on 2026-11-24 (LAB_LOG).
