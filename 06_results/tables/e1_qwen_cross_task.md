# E1/E2 cross-task results

## Matched-accuracy ratios: best decision model vs prompted model

For each base model, its best decision model (probe or fine-tuned, chosen on validation) against the prompted size that reaches the same test accuracy. Measured: the prompted curve reaches that accuracy inside the ladder. Lower bound: it never does, so R is at least the value shown (largest bound listed). Only ratios above the noise (see summary_<task>.md) are listed; '-' = none.

| task | general family | measured R (at accuracy) | largest lower bound (at accuracy) |
|---|---|---|---|
| boolq | prompt | 12x (0.817), 6.3x (0.848), 2.7x (0.823), 2.5x (0.867) | - |
| boolq | prompt_k5 | 5.7x (0.817), 3.3x (0.848), 1.2x (0.823), 1.5x (0.867), 0.7x (0.876) | - |
| boolq_closed | prompt | 8.6x (0.675), 5.2x (0.660), 2.0x (0.690) | >1.1x (0.732) |
| boolq_closed | prompt_k5 | 5.1x (0.675), 2.9x (0.660), 1.3x (0.690) | - |
| mmlu | prompt | 0.9x (0.599), 0.5x (0.606), 0.5x (0.644), 0.3x (0.663) | - |
| mmlu | prompt_k5 | 0.8x (0.599), 0.4x (0.606), 0.5x (0.644), 0.3x (0.663) | - |
| typed_all | prompt | - | >30x (0.688) |
| typed_all | prompt_k5 | - | >30x (0.688) |
| typed_noul | prompt | - | >30x (0.775) |
| typed_noul | prompt_k5 | - | >9.6x (0.843) |

## Fitted law: R at a given share u of the headroom, where both curves were measured

log10 R(u) from the fitted curves at u = 0.25, 0.5, 0.75 of the way from floor to ceiling (90% bootstrap interval), shown only where both curves' points at that u lie within 0.5 decades of the sizes we ran and neither fit sits at a bound.

| task | comparison | u | log10 R | 90% CI | R |
|---|---|---|---|---|---|
| boolq | total | 0.75 | 0.80 | [0.52, 0.99] | 6x |
| boolq | total_best | 0.75 | 0.64 | [0.44, 0.87] | 4x |
| boolq | total_k5 | 0.75 | 0.56 | [0.30, 0.73] | 4x |
| boolq | total_best_k5 | 0.75 | 0.40 | [0.21, 0.62] | 3x |
| mmlu | total | 0.25 | -0.22 | [-0.35, -0.09] | 1x |
| mmlu | total | 0.5 | -0.01 | [-0.07, 0.05] | 1x |
| mmlu | total_best | 0.5 | -0.22 | [-0.28, -0.17] | 1x |
| mmlu | total_k5 | 0.25 | -0.23 | [-0.36, -0.09] | 1x |
| mmlu | total_k5 | 0.5 | -0.01 | [-0.07, 0.05] | 1x |
| mmlu | total_best_k5 | 0.5 | -0.22 | [-0.28, -0.16] | 1x |
| typed_all | total | 0.25 | 1.94 | [1.84, 2.08] | 88x |
| typed_all | total | 0.5 | 1.73 | [1.65, 1.82] | 54x |
| typed_all | total | 0.75 | 1.52 | [1.39, 1.63] | 33x |
| typed_all | total_best | 0.75 | 1.08 | [0.69, 1.44] | 12x |
| typed_all | total_k5 | 0.25 | 1.76 | [1.62, 1.91] | 58x |
| typed_all | total_k5 | 0.5 | 1.77 | [1.67, 1.89] | 59x |
| typed_noul | total_k5 | 0.25 | 1.53 | [1.22, 1.94] | 34x |
| typed_noul | total_k5 | 0.5 | 1.52 | [1.35, 1.74] | 33x |
| typed_noul | total_k5 | 0.75 | 1.50 | [1.31, 1.63] | 32x |
| typed_noul | total_best_k5 | 0.5 | 1.82 | [1.39, 3.20] | 66x |
| typed_noul | total_best_k5 | 0.75 | 1.43 | [1.14, 1.79] | 27x |

## Fitted law at half-way accuracy (all tasks, extrapolations flagged)

| task | knowledge | floor | ceiling | Delta_total | Delta_total_lo | Delta_total_hi | extrap_total | delta_total | Delta_total_k5 | Delta_infer | Delta_adapt | Delta_head |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| boolq | input | 0.62 | 0.91 | 1.54 | 1.22 | 2.3 | 0.67 | -0.67 | 1.24 | 0.29 | 1.24 | 0.01 |
| boolq_closed | memory | 0.62 | 0.74 | 0.87 | -0.08 | 1.14 | 0.07 | -0.43 | 0.64 | 0.35 | 0.5 | 0.02 |
| mmlu | memory | 0.27 | 0.92 | -0.01 | -0.07 | 0.05 | 0.0 | 0.2 | -0.01 | -0.37 | 0.36 | 0.0 |
| typed_all | input | 0.48 | 0.83 | 1.73 | 1.65 | 1.82 | 0.13 | -0.19 | 1.77 | 1.56 | 0.15 | 0.03 |
| typed_noul | input | 0.62 | 0.85 | 6.17 | 1.65 | 6.43 | 4.57 | -0.13 | 1.52 | 5.88 | 0.3 | -0.01 |

extrap_total: decades by which a half-way point lies outside the measured sizes; rows above 0.5 are extrapolations and are left out of the tests below (quote their matched ratios, usually lower bounds, instead).
Tasks with a measured Delta_total: mmlu, typed_all. Left out of the tests: extrapolated boolq, typed_noul; a fit at a bound boolq_closed.

H0 (same Delta for every task): Q = 788.2 on 1 df, p = 1.96e-173.
