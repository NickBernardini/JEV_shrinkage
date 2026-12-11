# E1 boolq_closed: general vs decision models

Test items: 2000. Floor 0.622 (most frequent label); ceiling 0.737.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | Qwen2.5-0.5B-Instruct | prompt | 494M | 0.456 |  |
| prompt | Qwen2.5-1.5B-Instruct | prompt | 1.54B | 0.628 |  |
| prompt | Qwen2.5-3B-Instruct | prompt | 3.09B | 0.444 |  |
| prompt | Qwen2.5-7B-Instruct | prompt | 7.62B | 0.604 |  |
| prompt | Qwen2.5-14B-Instruct | prompt | 14.77B | 0.626 |  |
| prompt_k5 | Qwen2.5-0.5B-Instruct | prompt_k5 | 494M | 0.438 |  |
| prompt_k5 | Qwen2.5-1.5B-Instruct | prompt_k5 | 1.54B | 0.616 |  |
| prompt_k5 | Qwen2.5-3B-Instruct | prompt_k5 | 3.09B | 0.474 |  |
| prompt_k5 | Qwen2.5-7B-Instruct | prompt_k5 | 7.62B | 0.645 |  |
| prompt_k5 | Qwen2.5-14B-Instruct | prompt_k5 | 14.77B | 0.708 |  |
| probe_full | Qwen2.5-0.5B | probe_full | 494M | 0.617 | 0.591 |
| probe_full | Qwen2.5-1.5B | probe_full | 1.54B | 0.634 | 0.613 |
| probe_full | Qwen2.5-3B | probe_full | 3.09B | 0.641 | 0.623 |
| probe_full | Qwen2.5-7B | probe_full | 7.07B | 0.690 | 0.690 |
| probe_full | Qwen2.5-14B | probe_full | 13.99B | 0.732 | 0.728 |
| probe_best | Qwen2.5-0.5B | probe_L18 | 405M | 0.636 | 0.621 |
| probe_best | Qwen2.5-1.5B | probe_L21 | 1.22B | 0.640 | 0.628 |
| probe_best | Qwen2.5-3B | probe_L27 | 2.39B | 0.660 | 0.666 |
| probe_best | Qwen2.5-7B | probe_L28 | 7.07B | 0.690 | 0.690 |
| probe_best | Qwen2.5-14B | probe_L48 | 13.99B | 0.732 | 0.728 |
| finetune | Qwen2.5-0.5B | finetune | 494M | 0.648 | 0.619 |
| finetune | Qwen2.5-1.5B | finetune | 1.54B | 0.675 | 0.671 |
| decision_best | Qwen2.5-0.5B | probe_L18 | 405M | 0.636 | 0.621 |
| decision_best | Qwen2.5-1.5B | finetune | 1.54B | 0.675 | 0.671 |
| decision_best | Qwen2.5-3B | probe_L27 | 2.39B | 0.660 | 0.666 |
| decision_best | Qwen2.5-7B | probe_L28 | 7.07B | 0.690 | 0.690 |
| decision_best | Qwen2.5-14B | probe_L48 | 13.99B | 0.732 | 0.728 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | Qwen2.5-0.5B | 494M | 0.648 | >14.77B | >29.9x | no |
| prompt | finetune | Qwen2.5-1.5B | 1.54B | 0.675 | >14.77B | >9.6x | yes |
| prompt | probe_best | Qwen2.5-0.5B | 405M | 0.636 | >14.77B | >36.5x | no |
| prompt | probe_best | Qwen2.5-1.5B | 1.22B | 0.640 | >14.77B | >12.1x | no |
| prompt | probe_best | Qwen2.5-3B | 2.39B | 0.660 | >14.77B | >6.2x | yes |
| prompt | probe_best | Qwen2.5-7B | 7.07B | 0.690 | >14.77B | >2.1x | yes |
| prompt | probe_best | Qwen2.5-14B | 13.99B | 0.732 | >14.77B | >1.1x | yes |
| prompt | probe_full | Qwen2.5-0.5B | 494M | 0.617 | 11.17B | 22.6x | no |
| prompt | probe_full | Qwen2.5-1.5B | 1.54B | 0.634 | >14.77B | >9.6x | no |
| prompt | probe_full | Qwen2.5-3B | 3.09B | 0.641 | >14.77B | >4.8x | no |
| prompt | probe_full | Qwen2.5-7B | 7.07B | 0.690 | >14.77B | >2.1x | yes |
| prompt | probe_full | Qwen2.5-14B | 13.99B | 0.732 | >14.77B | >1.1x | yes |
| prompt | decision_best | Qwen2.5-0.5B | 405M | 0.636 | >14.77B | >36.5x | no |
| prompt | decision_best | Qwen2.5-1.5B | 1.54B | 0.675 | >14.77B | >9.6x | yes |
| prompt | decision_best | Qwen2.5-3B | 2.39B | 0.660 | >14.77B | >6.2x | yes |
| prompt | decision_best | Qwen2.5-7B | 7.07B | 0.690 | >14.77B | >2.1x | yes |
| prompt | decision_best | Qwen2.5-14B | 13.99B | 0.732 | >14.77B | >1.1x | yes |
| prompt_k5 | finetune | Qwen2.5-0.5B | 494M | 0.648 | 7.86B | 15.9x | yes |
| prompt_k5 | finetune | Qwen2.5-1.5B | 1.54B | 0.675 | 10.44B | 6.8x | yes |
| prompt_k5 | probe_best | Qwen2.5-0.5B | 405M | 0.636 | 7.02B | 17.4x | no |
| prompt_k5 | probe_best | Qwen2.5-1.5B | 1.22B | 0.640 | 7.28B | 6.0x | no |
| prompt_k5 | probe_best | Qwen2.5-3B | 2.39B | 0.660 | 8.89B | 3.7x | yes |
| prompt_k5 | probe_best | Qwen2.5-7B | 7.07B | 0.690 | 12.25B | 1.7x | yes |
| prompt_k5 | probe_best | Qwen2.5-14B | 13.99B | 0.732 | >14.77B | >1.1x | no |
| prompt_k5 | probe_full | Qwen2.5-0.5B | 494M | 0.617 | 5.86B | 11.9x | no |
| prompt_k5 | probe_full | Qwen2.5-1.5B | 1.54B | 0.634 | 6.90B | 4.5x | no |
| prompt_k5 | probe_full | Qwen2.5-3B | 3.09B | 0.641 | 7.31B | 2.4x | no |
| prompt_k5 | probe_full | Qwen2.5-7B | 7.07B | 0.690 | 12.25B | 1.7x | yes |
| prompt_k5 | probe_full | Qwen2.5-14B | 13.99B | 0.732 | >14.77B | >1.1x | no |
| prompt_k5 | decision_best | Qwen2.5-0.5B | 405M | 0.636 | 7.02B | 17.4x | no |
| prompt_k5 | decision_best | Qwen2.5-1.5B | 1.54B | 0.675 | 10.44B | 6.8x | yes |
| prompt_k5 | decision_best | Qwen2.5-3B | 2.39B | 0.660 | 8.89B | 3.7x | yes |
| prompt_k5 | decision_best | Qwen2.5-7B | 7.07B | 0.690 | 12.25B | 1.7x | yes |
| prompt_k5 | decision_best | Qwen2.5-14B | 13.99B | 0.732 | >14.77B | >1.1x | no |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 1.07 | [0.77, 5.90] | -0.43 | yes (read as a bound) | 0.16 |
| infer | 2.07 | [0.44, 5.29] | -0.06 | no | 1.68 (extrapolation) |
| adapt | 0.50 | [-0.04, 0.73] | -0.30 | no | 0.07 |
| prefix | 0.73 | [0.56, 5.52] | -0.27 | yes (read as a bound) | 0.16 |
| total_k5 | 0.80 | [0.18, 1.04] | -0.38 | no | 0.07 |
| prefix_k5 | 0.45 | [0.27, 0.66] | -0.22 | no | 0.00 |
| total_best | 0.85 | [0.68, 5.65] | -0.39 | yes (read as a bound) | 0.16 |
| total_best_k5 | 0.58 | [0.36, 0.81] | -0.34 | no | 0.00 |
| head (by subtraction) | -1.50 | | | |
