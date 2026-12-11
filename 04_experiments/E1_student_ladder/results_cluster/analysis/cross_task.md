# E1/E2 cross-task results

## Matched-accuracy ratios: best decision model vs prompted model

For each base model, its best decision model (probe or fine-tuned, chosen on validation) against the prompted size that reaches the same test accuracy. Measured: the prompted curve reaches that accuracy inside the ladder. Lower bound: it never does, so R is at least the value shown (largest bound listed). Only ratios above the noise (see summary_<task>.md) are listed; '-' = none.

| task | general family | measured R (at accuracy) | largest lower bound (at accuracy) |
|---|---|---|---|
| ag_news | prompt | - | >265x (0.902) |
| ag_news | prompt_k5 | - | >265x (0.902) |
| anli | prompt | - | >33x (0.406) |
| anli | prompt_k5 | - | >33x (0.406) |
| boolq | prompt | - | >96x (0.676) |
| boolq | prompt_k5 | - | >33x (0.754) |
| boolq_closed | prompt | - | - |
| boolq_closed | prompt_k5 | - | - |
| imdb | prompt | 69x (0.844), 49x (0.904) | >1.4x (0.950) |
| imdb | prompt_k5 | 61x (0.844), 82x (0.904) | >1.4x (0.950) |
| mmlu | prompt | - | - |
| mmlu | prompt_k5 | - | - |
| typed_all | prompt | - | >265x (0.597) |
| typed_all | prompt_k5 | - | >265x (0.597) |
| typed_noul | prompt | - | >265x (0.727) |
| typed_noul | prompt_k5 | - | >265x (0.727) |

## Fitted law: R at a given share u of the headroom, where both curves were measured

log10 R(u) from the fitted curves at u = 0.25, 0.5, 0.75 of the way from floor to ceiling (90% bootstrap interval), shown only where both curves' points at that u lie within 0.5 decades of the sizes we ran and neither fit sits at a bound.

| task | comparison | u | log10 R | 90% CI | R |
|---|---|---|---|---|---|
| boolq | total_k5 | 0.25 | 1.90 | [1.74, 2.10] | 80x |
| boolq | total_k5 | 0.5 | 1.20 | [1.01, 1.39] | 16x |
| boolq | total_best_k5 | 0.25 | 2.06 | [1.73, 2.48] | 115x |
| boolq | total_best_k5 | 0.5 | 0.29 | [-0.12, 0.62] | 2x |
| imdb | total | 0.75 | 1.88 | [1.77, 1.99] | 75x |
| imdb | total_best | 0.75 | 2.00 | [1.85, 2.15] | 100x |
| imdb | total_k5 | 0.75 | 1.95 | [1.82, 2.07] | 90x |
| imdb | total_best_k5 | 0.75 | 2.08 | [1.90, 2.25] | 120x |

## Fitted law at half-way accuracy (all tasks, extrapolations flagged)

| task | knowledge | floor | ceiling | Delta_total | Delta_total_lo | Delta_total_hi | extrap_total | delta_total | Delta_total_k5 | Delta_infer | Delta_adapt | Delta_head |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ag_news | input | 0.26 | 0.93 | 9.32 | 7.11 | 10.0 | 4.65 | 3.8 | 4.96 | 10.0 | -0.4 | -0.28 |
| anli | input | 0.35 | 0.75 | 4.6 | 3.53 | 4.99 | 4.92 | -0.82 | 4.6 | 1.32 | 3.28 | 0.0 |
| boolq | input | 0.62 | 0.91 | 1.16 | 1.04 | 3.07 | 0.13 | -0.68 | 1.2 | -0.42 | 1.57 | 0.01 |
| boolq_closed | memory | 0.62 | 0.65 | 0.0 | -2.85 | 8.42 | 5.87 | -9.75 | -1.1 | 4.9 | -4.89 | 0.0 |
| imdb | input | 0.52 | 0.97 | 2.13 | 1.93 | 2.34 | 0.85 | -0.23 | 2.52 | 1.66 | 0.41 | 0.06 |
| mmlu | memory | 0.27 | 0.92 | -0.4 | -0.8 | 5.65 | 5.58 | 0.02 | -0.39 | 0.05 | -0.48 | 0.03 |
| typed_all | input | 0.48 | 0.83 | 6.32 | 6.03 | 6.62 | 4.74 | -1.67 | 5.99 | 5.3 | 1.02 | 0.01 |
| typed_noul | input | 0.62 | 0.84 | 6.97 | 6.35 | 8.29 | 4.58 | -1.34 | 7.12 | 6.84 | 0.13 | 0.0 |

extrap_total: decades by which a half-way point lies outside the measured sizes; rows above 0.5 are extrapolations and are left out of the tests below (quote their matched ratios, usually lower bounds, instead).
Tasks with a measured Delta_total: none. Left out of the tests: extrapolated ag_news, imdb, mmlu, typed_all, typed_noul; a fit at a bound anli, boolq, boolq_closed.
