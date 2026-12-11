# E1 boolq_closed: general vs decision models

Test items: 2000. Floor 0.622 (most frequent label); ceiling 0.737.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | Qwen2.5-0.5B | prompt | 494M | 0.380 |  |
| prompt | Qwen2.5-1.5B | prompt | 1.54B | 0.626 |  |
| prompt | Qwen2.5-3B | prompt | 3.09B | 0.497 |  |
| prompt | Qwen2.5-7B | prompt | 7.62B | 0.488 |  |
| prompt | Qwen2.5-14B | prompt | 14.77B | 0.703 |  |
| prompt_k5 | Qwen2.5-0.5B | prompt_k5 | 494M | 0.550 |  |
| prompt_k5 | Qwen2.5-1.5B | prompt_k5 | 1.54B | 0.599 |  |
| prompt_k5 | Qwen2.5-3B | prompt_k5 | 3.09B | 0.535 |  |
| prompt_k5 | Qwen2.5-7B | prompt_k5 | 7.62B | 0.671 |  |
| prompt_k5 | Qwen2.5-14B | prompt_k5 | 14.77B | 0.731 |  |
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
| prompt | finetune | Qwen2.5-0.5B | 494M | 0.648 | 11.88B | 24.0x | yes |
| prompt | finetune | Qwen2.5-1.5B | 1.54B | 0.675 | 13.21B | 8.6x | yes |
| prompt | probe_best | Qwen2.5-0.5B | 405M | 0.636 | 11.32B | 28.0x | no |
| prompt | probe_best | Qwen2.5-1.5B | 1.22B | 0.640 | 11.51B | 9.5x | no |
| prompt | probe_best | Qwen2.5-3B | 2.39B | 0.660 | 12.44B | 5.2x | yes |
| prompt | probe_best | Qwen2.5-7B | 7.07B | 0.690 | 14.02B | 2.0x | yes |
| prompt | probe_best | Qwen2.5-14B | 13.99B | 0.732 | >14.77B | >1.1x | yes |
| prompt | probe_full | Qwen2.5-0.5B | 494M | 0.617 | 10.46B | 21.2x | no |
| prompt | probe_full | Qwen2.5-1.5B | 1.54B | 0.634 | 11.23B | 7.3x | no |
| prompt | probe_full | Qwen2.5-3B | 3.09B | 0.641 | 11.53B | 3.7x | no |
| prompt | probe_full | Qwen2.5-7B | 7.07B | 0.690 | 14.02B | 2.0x | yes |
| prompt | probe_full | Qwen2.5-14B | 13.99B | 0.732 | >14.77B | >1.1x | yes |
| prompt | decision_best | Qwen2.5-0.5B | 405M | 0.636 | 11.32B | 28.0x | no |
| prompt | decision_best | Qwen2.5-1.5B | 1.54B | 0.675 | 13.21B | 8.6x | yes |
| prompt | decision_best | Qwen2.5-3B | 2.39B | 0.660 | 12.44B | 5.2x | yes |
| prompt | decision_best | Qwen2.5-7B | 7.07B | 0.690 | 14.02B | 2.0x | yes |
| prompt | decision_best | Qwen2.5-14B | 13.99B | 0.732 | >14.77B | >1.1x | yes |
| prompt_k5 | finetune | Qwen2.5-0.5B | 494M | 0.648 | 6.24B | 12.6x | yes |
| prompt_k5 | finetune | Qwen2.5-1.5B | 1.54B | 0.675 | 7.92B | 5.1x | yes |
| prompt_k5 | probe_best | Qwen2.5-0.5B | 405M | 0.636 | 5.63B | 13.9x | no |
| prompt_k5 | probe_best | Qwen2.5-1.5B | 1.22B | 0.640 | 5.83B | 4.8x | no |
| prompt_k5 | probe_best | Qwen2.5-3B | 2.39B | 0.660 | 6.89B | 2.9x | yes |
| prompt_k5 | probe_best | Qwen2.5-7B | 7.07B | 0.690 | 9.36B | 1.3x | yes |
| prompt_k5 | probe_best | Qwen2.5-14B | 13.99B | 0.732 | >14.77B | >1.1x | no |
| prompt_k5 | probe_full | Qwen2.5-0.5B | 494M | 0.617 | 4.73B | 9.6x | no |
| prompt_k5 | probe_full | Qwen2.5-1.5B | 1.54B | 0.634 | 5.53B | 3.6x | no |
| prompt_k5 | probe_full | Qwen2.5-3B | 3.09B | 0.641 | 5.85B | 1.9x | no |
| prompt_k5 | probe_full | Qwen2.5-7B | 7.07B | 0.690 | 9.36B | 1.3x | yes |
| prompt_k5 | probe_full | Qwen2.5-14B | 13.99B | 0.732 | >14.77B | >1.1x | no |
| prompt_k5 | decision_best | Qwen2.5-0.5B | 405M | 0.636 | 5.63B | 13.9x | no |
| prompt_k5 | decision_best | Qwen2.5-1.5B | 1.54B | 0.675 | 7.92B | 5.1x | yes |
| prompt_k5 | decision_best | Qwen2.5-3B | 2.39B | 0.660 | 6.89B | 2.9x | yes |
| prompt_k5 | decision_best | Qwen2.5-7B | 7.07B | 0.690 | 9.36B | 1.3x | yes |
| prompt_k5 | decision_best | Qwen2.5-14B | 13.99B | 0.732 | >14.77B | >1.1x | no |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 0.87 | [-0.08, 1.14] | -0.43 | yes (read as a bound) | 0.07 |
| infer | 0.35 | [0.24, 0.46] | -0.12 | yes (read as a bound) | 0.00 |
| adapt | 0.50 | [-0.40, 0.73] | -0.30 | no | 0.07 |
| prefix | 0.53 | [0.34, 0.71] | -0.27 | yes (read as a bound) | 0.00 |
| total_k5 | 0.64 | [-0.28, 0.90] | -0.43 | yes (read as a bound) | 0.07 |
| prefix_k5 | 0.29 | [0.13, 0.49] | -0.27 | yes (read as a bound) | 0.00 |
| total_best | 0.66 | [0.45, 0.87] | -0.39 | yes (read as a bound) | 0.00 |
| total_best_k5 | 0.42 | [0.22, 0.64] | -0.39 | yes (read as a bound) | 0.00 |
| head (by subtraction) | 0.02 | | | |
