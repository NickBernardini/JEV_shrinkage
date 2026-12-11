# E1/E2 cross-task results

## Matched-accuracy ratios: best decision model vs prompted model

For each base model, its best decision model (probe or fine-tuned, chosen on validation) against the prompted size that reaches the same test accuracy. Measured: the prompted curve reaches that accuracy inside the ladder. Lower bound: it never does, so R is at least the value shown (largest bound listed). Only ratios above the noise (see summary_<task>.md) are listed; '-' = none.

| task | general family | measured R (at accuracy) | largest lower bound (at accuracy) |
|---|---|---|---|
| ag_news | prompt | - | >168x (0.896) |
| ag_news | prompt_k5 | - | >168x (0.896) |
| anli | prompt | - | >73x (0.416) |
| anli | prompt_k5 | - | >73x (0.416) |
| boolq | prompt | - | >73x (0.679) |
| boolq | prompt_k5 | - | >29x (0.776) |
| boolq_closed | prompt | - | - |
| boolq_closed | prompt_k5 | - | - |
| imdb | prompt | 68x (0.883), 38x (0.906), 24x (0.921) | - |
| imdb | prompt_k5 | 124x (0.883), 63x (0.906), 28x (0.921) | - |
| mmlu | prompt | - | >12x (0.357) |
| mmlu | prompt_k5 | - | >12x (0.357) |
| typed_all | prompt | - | >168x (0.514) |
| typed_all | prompt_k5 | - | >168x (0.514) |
| typed_noul | prompt | - | >73x (0.770) |
| typed_noul | prompt_k5 | - | >168x (0.693) |

## Fitted law: R at a given share u of the headroom, where both curves were measured

log10 R(u) from the fitted curves at u = 0.25, 0.5, 0.75 of the way from floor to ceiling (90% bootstrap interval), shown only where both curves' points at that u lie within 0.5 decades of the sizes we ran and neither fit sits at a bound.

| task | comparison | u | log10 R | 90% CI | R |
|---|---|---|---|---|---|
| boolq | total_k5 | 0.25 | 1.95 | [1.81, 2.12] | 89x |
| boolq | total_k5 | 0.5 | 1.37 | [1.20, 1.55] | 24x |
| boolq | total_k5 | 0.75 | 0.80 | [0.54, 1.02] | 6x |
| boolq | total_best_k5 | 0.25 | 1.95 | [1.81, 2.12] | 89x |
| boolq | total_best_k5 | 0.5 | 1.37 | [1.20, 1.55] | 24x |
| boolq | total_best_k5 | 0.75 | 0.80 | [0.54, 1.02] | 6x |
| imdb | total | 0.75 | 2.11 | [1.90, 2.39] | 130x |
| imdb | total_best | 0.75 | 2.11 | [1.90, 2.39] | 130x |
| imdb | total_k5 | 0.75 | 2.19 | [1.98, 2.47] | 156x |
| imdb | total_best_k5 | 0.75 | 2.19 | [1.98, 2.47] | 156x |

## Fitted law at half-way accuracy (all tasks, extrapolations flagged)

| task | knowledge | floor | ceiling | Delta_total | Delta_total_lo | Delta_total_hi | extrap_total | delta_total | Delta_total_k5 |
|---|---|---|---|---|---|---|---|---|---|
| ag_news | input | 0.26 | 0.93 | 8.89 | 6.95 | 10.0 | 4.62 | 3.83 | 4.55 |
| anli | input | 0.35 | 0.75 | 4.31 | 3.05 | 4.75 | 4.92 | -1.22 | 4.31 |
| boolq | input | 0.62 | 0.91 | 1.33 | 1.23 | 2.99 | 0.13 | -0.57 | 1.37 |
| boolq_closed | memory | 0.62 | 0.64 | 5.95 | -1.48 | 6.62 | 4.93 | -0.03 | 4.99 |
| imdb | input | 0.52 | 0.97 | 2.73 | 2.32 | 3.31 | 1.64 | -0.56 | 3.11 |
| mmlu | memory | 0.27 | 0.92 | 4.46 | 2.75 | 5.26 | 4.22 | -0.32 | 4.48 |
| typed_all | input | 0.48 | 0.83 | 6.3 | 6.21 | 6.42 | 4.74 | -0.46 | 5.97 |
| typed_noul | input | 0.62 | 0.84 | 6.72 | 6.29 | 7.24 | 4.58 | -0.72 | 6.87 |

extrap_total: decades by which a half-way point lies outside the measured sizes; rows above 0.5 are extrapolations and are left out of the tests below (quote their matched ratios, usually lower bounds, instead).
Tasks with a measured Delta_total: none. Left out of the tests: extrapolated ag_news, imdb, mmlu, typed_all, typed_noul; a fit at a bound anli, boolq, boolq_closed.
