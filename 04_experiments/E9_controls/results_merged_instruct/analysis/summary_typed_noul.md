# E1 typed_noul: general vs decision models

Test items: 600. Floor 0.625 (most frequent answer per question type (train)); ceiling 0.852.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | Qwen2.5-0.5B-Instruct | prompt | 494M | 0.495 |  |
| prompt | Qwen2.5-1.5B-Instruct | prompt | 1.54B | 0.640 |  |
| prompt | Qwen2.5-3B-Instruct | prompt | 3.09B | 0.607 |  |
| prompt | Qwen2.5-7B-Instruct | prompt | 7.62B | 0.635 |  |
| prompt | Qwen2.5-14B-Instruct | prompt | 14.77B | 0.778 |  |
| prompt_k5 | Qwen2.5-0.5B-Instruct | prompt_k5 | 494M | 0.518 |  |
| prompt_k5 | Qwen2.5-1.5B-Instruct | prompt_k5 | 1.54B | 0.605 |  |
| prompt_k5 | Qwen2.5-3B-Instruct | prompt_k5 | 3.09B | 0.633 |  |
| prompt_k5 | Qwen2.5-7B-Instruct | prompt_k5 | 7.62B | 0.675 |  |
| prompt_k5 | Qwen2.5-14B-Instruct | prompt_k5 | 14.77B | 0.777 |  |
| probe_full | Qwen2.5-0.5B | probe_full | 494M | 0.715 | 0.703 |
| probe_full | Qwen2.5-1.5B | probe_full | 1.54B | 0.777 | 0.784 |
| probe_full | Qwen2.5-3B | probe_full | 3.09B | 0.807 | 0.807 |
| probe_full | Qwen2.5-7B | probe_full | 7.07B | 0.820 | 0.788 |
| probe_full | Qwen2.5-14B | probe_full | 13.99B | 0.828 | 0.820 |
| probe_best | Qwen2.5-0.5B | probe_L18 | 405M | 0.750 | 0.742 |
| probe_best | Qwen2.5-1.5B | probe_L28 | 1.54B | 0.777 | 0.784 |
| probe_best | Qwen2.5-3B | probe_L27 | 2.39B | 0.800 | 0.810 |
| probe_best | Qwen2.5-7B | probe_L21 | 5.44B | 0.847 | 0.814 |
| probe_best | Qwen2.5-14B | probe_L48 | 13.99B | 0.828 | 0.820 |
| finetune | Qwen2.5-0.5B | finetune | 494M | 0.775 | 0.758 |
| finetune | Qwen2.5-1.5B | finetune | 1.54B | 0.843 | 0.801 |
| decision_best | Qwen2.5-0.5B | finetune | 494M | 0.775 | 0.758 |
| decision_best | Qwen2.5-1.5B | finetune | 1.54B | 0.843 | 0.801 |
| decision_best | Qwen2.5-3B | probe_L27 | 2.39B | 0.800 | 0.810 |
| decision_best | Qwen2.5-7B | probe_L21 | 5.44B | 0.847 | 0.814 |
| decision_best | Qwen2.5-14B | probe_L48 | 13.99B | 0.828 | 0.820 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | Qwen2.5-0.5B | 494M | 0.775 | 14.54B | 29.4x | yes |
| prompt | finetune | Qwen2.5-1.5B | 1.54B | 0.843 | >14.77B | >9.6x | yes |
| prompt | probe_best | Qwen2.5-0.5B | 405M | 0.750 | 12.96B | 32.0x | yes |
| prompt | probe_best | Qwen2.5-1.5B | 1.54B | 0.777 | 14.66B | 9.5x | yes |
| prompt | probe_best | Qwen2.5-3B | 2.39B | 0.800 | >14.77B | >6.2x | no |
| prompt | probe_best | Qwen2.5-7B | 5.44B | 0.847 | >14.77B | >2.7x | yes |
| prompt | probe_best | Qwen2.5-14B | 13.99B | 0.828 | >14.77B | >1.1x | yes |
| prompt | probe_full | Qwen2.5-0.5B | 494M | 0.715 | 11.02B | 22.3x | yes |
| prompt | probe_full | Qwen2.5-1.5B | 1.54B | 0.777 | 14.66B | 9.5x | yes |
| prompt | probe_full | Qwen2.5-3B | 3.09B | 0.807 | >14.77B | >4.8x | no |
| prompt | probe_full | Qwen2.5-7B | 7.07B | 0.820 | >14.77B | >2.1x | no |
| prompt | probe_full | Qwen2.5-14B | 13.99B | 0.828 | >14.77B | >1.1x | yes |
| prompt | decision_best | Qwen2.5-0.5B | 494M | 0.775 | 14.54B | 29.4x | yes |
| prompt | decision_best | Qwen2.5-1.5B | 1.54B | 0.843 | >14.77B | >9.6x | yes |
| prompt | decision_best | Qwen2.5-3B | 2.39B | 0.800 | >14.77B | >6.2x | no |
| prompt | decision_best | Qwen2.5-7B | 5.44B | 0.847 | >14.77B | >2.7x | yes |
| prompt | decision_best | Qwen2.5-14B | 13.99B | 0.828 | >14.77B | >1.1x | yes |
| prompt_k5 | finetune | Qwen2.5-0.5B | 494M | 0.775 | 14.61B | 29.6x | yes |
| prompt_k5 | finetune | Qwen2.5-1.5B | 1.54B | 0.843 | >14.77B | >9.6x | yes |
| prompt_k5 | probe_best | Qwen2.5-0.5B | 405M | 0.750 | 12.41B | 30.7x | yes |
| prompt_k5 | probe_best | Qwen2.5-1.5B | 1.54B | 0.777 | 14.77B | 9.6x | yes |
| prompt_k5 | probe_best | Qwen2.5-3B | 2.39B | 0.800 | >14.77B | >6.2x | no |
| prompt_k5 | probe_best | Qwen2.5-7B | 5.44B | 0.847 | >14.77B | >2.7x | yes |
| prompt_k5 | probe_best | Qwen2.5-14B | 13.99B | 0.828 | >14.77B | >1.1x | yes |
| prompt_k5 | probe_full | Qwen2.5-0.5B | 494M | 0.715 | 9.88B | 20.0x | yes |
| prompt_k5 | probe_full | Qwen2.5-1.5B | 1.54B | 0.777 | 14.77B | 9.6x | yes |
| prompt_k5 | probe_full | Qwen2.5-3B | 3.09B | 0.807 | >14.77B | >4.8x | no |
| prompt_k5 | probe_full | Qwen2.5-7B | 7.07B | 0.820 | >14.77B | >2.1x | no |
| prompt_k5 | probe_full | Qwen2.5-14B | 13.99B | 0.828 | >14.77B | >1.1x | yes |
| prompt_k5 | decision_best | Qwen2.5-0.5B | 494M | 0.775 | 14.61B | 29.6x | yes |
| prompt_k5 | decision_best | Qwen2.5-1.5B | 1.54B | 0.843 | >14.77B | >9.6x | yes |
| prompt_k5 | decision_best | Qwen2.5-3B | 2.39B | 0.800 | >14.77B | >6.2x | no |
| prompt_k5 | decision_best | Qwen2.5-7B | 5.44B | 0.847 | >14.77B | >2.7x | yes |
| prompt_k5 | decision_best | Qwen2.5-14B | 13.99B | 0.828 | >14.77B | >1.1x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 1.55 | [1.41, 1.83] | -0.12 | no | 0.13 |
| infer | 1.23 | [1.00, 1.46] | -0.43 | no | 0.00 |
| adapt | 0.30 | [0.03, 0.63] | 0.32 | no | 0.13 |
| prefix | 1.56 | [1.31, 1.96] | -0.52 | no | 0.05 |
| total_k5 | 1.50 | [1.35, 1.80] | -0.04 | no | 0.13 |
| prefix_k5 | 1.51 | [1.27, 1.92] | -0.45 | no | 0.05 |
| total_best | 1.86 | [1.42, 3.50] | -0.46 | no | 0.44 |
| total_best_k5 | 1.81 | [1.36, 3.44] | -0.39 | no | 0.44 |
| head (by subtraction) | 0.02 | | | |

## Jev's effective size (Jev's accuracy 0.775; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | 14.54B |
| prompt_k5 | 14.61B |
| probe_full | 1.50B |
| probe_best | 1.42B |
| finetune | <494M |
| decision_best | <494M |
