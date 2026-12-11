# E1/E2 cross-task results

## Matched-accuracy ratios: best decision model vs prompted model

For each base model, its best decision model (probe or fine-tuned, chosen on validation) against the prompted size that reaches the same test accuracy. Measured: the prompted curve reaches that accuracy inside the ladder. Lower bound: it never does, so R is at least the value shown (largest bound listed). Only ratios above the noise (see summary_<task>.md) are listed; '-' = none.

| task | general family | measured R (at accuracy) | largest lower bound (at accuracy) |
|---|---|---|---|
| boolq | prompt | 13x (0.817), 2.9x (0.823) | >2.7x (0.867) |
| boolq | prompt_k5 | 9.8x (0.817), 4.4x (0.848), 2.2x (0.823) | - |
| boolq_closed | prompt | - | >9.6x (0.675) |
| boolq_closed | prompt_k5 | 6.8x (0.675), 3.7x (0.660), 1.7x (0.690) | - |
| mmlu | prompt | 1.9x (0.482), 1.6x (0.599), 0.9x (0.606), 0.9x (0.644), 0.6x (0.663) | - |
| mmlu | prompt_k5 | 1.2x (0.482), 1.2x (0.599), 0.6x (0.606), 0.6x (0.644), 0.4x (0.663) | - |
| typed_all | prompt | - | >30x (0.688) |
| typed_all | prompt_k5 | 29x (0.688) | >9.6x (0.783) |
| typed_noul | prompt | 29x (0.775) | >9.6x (0.843) |
| typed_noul | prompt_k5 | 30x (0.775) | >9.6x (0.843) |

## Fitted law: R at a given share u of the headroom, where both curves were measured

log10 R(u) from the fitted curves at u = 0.25, 0.5, 0.75 of the way from floor to ceiling (90% bootstrap interval), shown only where both curves' points at that u lie within 0.5 decades of the sizes we ran and neither fit sits at a bound.

| task | comparison | u | log10 R | 90% CI | R |
|---|---|---|---|---|---|
| boolq | total | 0.75 | 1.16 | [0.86, 1.40] | 15x |
| boolq | total_best | 0.75 | 1.00 | [0.76, 1.27] | 10x |
| boolq | total_k5 | 0.75 | 0.77 | [0.48, 0.98] | 6x |
| boolq | total_best_k5 | 0.75 | 0.61 | [0.41, 0.84] | 4x |
| boolq_closed | total_k5 | 0.25 | 1.21 | [0.92, 2.10] | 16x |
| boolq_closed | total_k5 | 0.5 | 0.80 | [0.18, 1.04] | 6x |
| boolq_closed | total_best_k5 | 0.25 | 0.95 | [0.64, 1.28] | 9x |
| boolq_closed | total_best_k5 | 0.5 | 0.58 | [0.36, 0.81] | 4x |
| boolq_closed | total_best_k5 | 0.75 | 0.20 | [-0.03, 0.39] | 2x |
| mmlu | total | 0.25 | 0.30 | [0.20, 0.45] | 2x |
| mmlu | total | 0.5 | 0.33 | [0.27, 0.39] | 2x |
| mmlu | total_best | 0.5 | 0.12 | [0.05, 0.18] | 1x |
| mmlu | total_k5 | 0.25 | -0.02 | [-0.12, 0.11] | 1x |
| mmlu | total_k5 | 0.5 | 0.12 | [0.06, 0.18] | 1x |
| mmlu | total_best_k5 | 0.5 | -0.10 | [-0.15, -0.03] | 1x |
| typed_all | total | 0.25 | 1.84 | [1.73, 1.98] | 70x |
| typed_all | total | 0.5 | 1.61 | [1.55, 1.68] | 41x |
| typed_all | total | 0.75 | 1.38 | [1.30, 1.48] | 24x |
| typed_all | total_best | 0.75 | 0.94 | [0.57, 1.32] | 9x |
| typed_all | total_k5 | 0.25 | 1.54 | [1.41, 1.68] | 34x |
| typed_all | total_k5 | 0.5 | 1.48 | [1.41, 1.57] | 31x |
| typed_all | total_k5 | 0.75 | 1.43 | [1.34, 1.53] | 27x |
| typed_all | total_best_k5 | 0.75 | 1.00 | [0.62, 1.35] | 10x |
| typed_noul | total | 0.25 | 1.68 | [1.39, 2.18] | 47x |
| typed_noul | total | 0.5 | 1.55 | [1.41, 1.83] | 35x |
| typed_noul | total | 0.75 | 1.42 | [1.23, 1.52] | 26x |
| typed_noul | total_best | 0.5 | 1.86 | [1.42, 3.50] | 72x |
| typed_noul | total_best | 0.75 | 1.35 | [1.06, 1.73] | 22x |
| typed_noul | total_k5 | 0.25 | 1.55 | [1.23, 2.08] | 35x |
| typed_noul | total_k5 | 0.5 | 1.50 | [1.35, 1.80] | 32x |
| typed_noul | total_k5 | 0.75 | 1.45 | [1.27, 1.58] | 28x |
| typed_noul | total_best_k5 | 0.5 | 1.81 | [1.36, 3.44] | 64x |
| typed_noul | total_best_k5 | 0.75 | 1.38 | [1.10, 1.76] | 24x |

## Fitted law at half-way accuracy (all tasks, extrapolations flagged)

| task | knowledge | floor | ceiling | Delta_total | Delta_total_lo | Delta_total_hi | extrap_total | delta_total | Delta_total_k5 | Delta_infer | Delta_adapt | Delta_head |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| boolq | input | 0.62 | 0.91 | 1.46 | 1.09 | 2.31 | 0.67 | -0.27 | 1.31 | 0.2 | 1.24 | 0.01 |
| boolq_closed | memory | 0.62 | 0.74 | 1.07 | 0.77 | 5.9 | 0.16 | -0.43 | 0.8 | 2.07 | 0.5 | -1.5 |
| mmlu | memory | 0.27 | 0.92 | 0.33 | 0.27 | 0.39 | 0.0 | 0.03 | 0.12 | -0.04 | 0.36 | 0.01 |
| typed_all | input | 0.48 | 0.83 | 1.61 | 1.55 | 1.68 | 0.13 | -0.21 | 1.48 | 1.44 | 0.15 | 0.02 |
| typed_noul | input | 0.62 | 0.85 | 1.55 | 1.41 | 1.83 | 0.13 | -0.12 | 1.5 | 1.23 | 0.3 | 0.02 |

extrap_total: decades by which a half-way point lies outside the measured sizes; rows above 0.5 are extrapolations and are left out of the tests below (quote their matched ratios, usually lower bounds, instead).
Tasks with a measured Delta_total: mmlu, typed_all, typed_noul. Left out of the tests: extrapolated boolq; a fit at a bound boolq_closed.

H0 (same Delta for every task): Q = 522.3 on 2 df, p = 3.88e-114.
Leave-one-task-out error of Delta (decades): knowledge-label law 0.46, constant (H0) 0.83  (lower is better; n = 3 tasks).
