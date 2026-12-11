# E1/E2 cross-task results

## Matched-accuracy ratios: best decision model vs prompted model

For each base model, its best decision model (probe or fine-tuned, chosen on validation) against the prompted size that reaches the same test accuracy. Measured: the prompted curve reaches that accuracy inside the ladder. Lower bound: it never does, so R is at least the value shown (largest bound listed). Only ratios above the noise (see summary_<task>.md) are listed; '-' = none.

| task | general family | measured R (at accuracy) | largest lower bound (at accuracy) |
|---|---|---|---|
| boolq | prompt | 12x (0.813), 5.9x (0.845) | - |
| boolq | prompt_k5 | 5.5x (0.813), 3.1x (0.845) | - |
| boolq_closed | prompt | 24x (0.643), 8.8x (0.683) | - |
| boolq_closed | prompt_k5 | 12x (0.643), 5.6x (0.683) | - |
| mmlu | prompt | 1.1x (0.620) | - |
| mmlu | prompt_k5 | 1.0x (0.620) | - |
| typed_all | prompt | - | >30x (0.714) |
| typed_all | prompt_k5 | - | >30x (0.714) |
| typed_noul | prompt | - | >30x (0.822) |
| typed_noul | prompt_k5 | - | >30x (0.822) |

## Fitted law: R at a given share u of the headroom, where both curves were measured

log10 R(u) from the fitted curves at u = 0.25, 0.5, 0.75 of the way from floor to ceiling (90% bootstrap interval), shown only where both curves' points at that u lie within 0.5 decades of the sizes we ran and neither fit sits at a bound.

| task | comparison | u | log10 R | 90% CI | R |
|---|---|---|---|---|---|
| boolq | total | 0.75 | 0.75 | [0.46, 0.94] | 6x |
| boolq | total_best | 0.75 | 0.75 | [0.46, 0.94] | 6x |
| boolq | total_k5 | 0.75 | 0.51 | [0.24, 0.68] | 3x |
| boolq | total_best_k5 | 0.75 | 0.51 | [0.24, 0.68] | 3x |
| mmlu | total | 0.25 | -0.21 | [-0.34, -0.09] | 1x |
| mmlu | total | 0.5 | 0.07 | [0.01, 0.12] | 1x |
| mmlu | total_best | 0.25 | -0.21 | [-0.34, -0.09] | 1x |
| mmlu | total_best | 0.5 | 0.07 | [0.01, 0.12] | 1x |
| mmlu | total_k5 | 0.25 | -0.21 | [-0.34, -0.09] | 1x |
| mmlu | total_k5 | 0.5 | 0.07 | [0.01, 0.12] | 1x |
| mmlu | total_best_k5 | 0.25 | -0.21 | [-0.34, -0.09] | 1x |
| mmlu | total_best_k5 | 0.5 | 0.07 | [0.01, 0.12] | 1x |
| typed_all | total | 0.5 | 1.86 | [1.77, 1.97] | 73x |
| typed_all | total | 0.75 | 1.62 | [1.50, 1.74] | 42x |
| typed_all | total_best | 0.5 | 1.86 | [1.77, 1.97] | 73x |
| typed_all | total_best | 0.75 | 1.62 | [1.50, 1.74] | 42x |
| typed_all | total_k5 | 0.5 | 1.90 | [1.79, 2.04] | 79x |
| typed_all | total_best_k5 | 0.5 | 1.90 | [1.79, 2.04] | 79x |
| typed_noul | total_k5 | 0.75 | 1.88 | [1.54, 4.42] | 75x |
| typed_noul | total_best_k5 | 0.75 | 1.88 | [1.54, 4.42] | 75x |

## Fitted law at half-way accuracy (all tasks, extrapolations flagged)

| task | knowledge | floor | ceiling | Delta_total | Delta_total_lo | Delta_total_hi | extrap_total | delta_total | Delta_total_k5 |
|---|---|---|---|---|---|---|---|---|---|
| boolq | input | 0.62 | 0.91 | 1.48 | 1.19 | 2.19 | 0.61 | -0.67 | 1.18 |
| boolq_closed | memory | 0.62 | 0.74 | 0.99 | 0.8 | 1.18 | 0.0 | -0.26 | 0.75 |
| mmlu | memory | 0.27 | 0.92 | 0.07 | 0.01 | 0.12 | 0.0 | 0.25 | 0.07 |
| typed_all | input | 0.48 | 0.83 | 1.86 | 1.77 | 1.97 | 0.26 | -0.22 | 1.9 |
| typed_noul | input | 0.62 | 0.84 | 6.73 | 1.77 | 9.81 | 4.6 | -0.24 | 2.02 |

extrap_total: decades by which a half-way point lies outside the measured sizes; rows above 0.5 are extrapolations and are left out of the tests below (quote their matched ratios, usually lower bounds, instead).
Tasks with a measured Delta_total: mmlu, typed_all. Left out of the tests: extrapolated boolq, typed_noul; a fit at a bound boolq_closed.

H0 (same Delta for every task): Q = 618.2 on 1 df, p = 1.8e-136.
