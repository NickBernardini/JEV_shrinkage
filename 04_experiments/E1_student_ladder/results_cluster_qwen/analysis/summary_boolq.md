# E1 boolq: general vs decision models

Test items: 2000. Floor 0.622 (most frequent label); ceiling 0.912.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | Qwen2.5-0.5B | prompt | 494M | 0.428 |  |
| prompt | Qwen2.5-1.5B | prompt | 1.54B | 0.712 |  |
| prompt | Qwen2.5-3B | prompt | 3.09B | 0.766 |  |
| prompt | Qwen2.5-7B | prompt | 7.62B | 0.834 |  |
| prompt | Qwen2.5-14B | prompt | 14.77B | 0.872 |  |
| prompt_k5 | Qwen2.5-0.5B | prompt_k5 | 494M | 0.639 |  |
| prompt_k5 | Qwen2.5-1.5B | prompt_k5 | 1.54B | 0.755 |  |
| prompt_k5 | Qwen2.5-3B | prompt_k5 | 3.09B | 0.826 |  |
| prompt_k5 | Qwen2.5-7B | prompt_k5 | 7.62B | 0.865 |  |
| prompt_k5 | Qwen2.5-14B | prompt_k5 | 14.77B | 0.893 |  |
| probe_full | Qwen2.5-0.5B | probe_full | 494M | 0.669 | 0.682 |
| probe_full | Qwen2.5-1.5B | probe_full | 1.54B | 0.764 | 0.753 |
| probe_full | Qwen2.5-3B | probe_full | 3.09B | 0.803 | 0.821 |
| probe_full | Qwen2.5-7B | probe_full | 7.07B | 0.857 | 0.861 |
| probe_full | Qwen2.5-14B | probe_full | 13.99B | 0.876 | 0.891 |
| probe_best | Qwen2.5-0.5B | probe_L18 | 405M | 0.698 | 0.703 |
| probe_best | Qwen2.5-1.5B | probe_L21 | 1.22B | 0.790 | 0.782 |
| probe_best | Qwen2.5-3B | probe_L27 | 2.39B | 0.823 | 0.831 |
| probe_best | Qwen2.5-7B | probe_L21 | 5.44B | 0.867 | 0.865 |
| probe_best | Qwen2.5-14B | probe_L48 | 13.99B | 0.876 | 0.891 |
| finetune | Qwen2.5-0.5B | finetune | 494M | 0.817 | 0.796 |
| finetune | Qwen2.5-1.5B | finetune | 1.54B | 0.848 | 0.843 |
| decision_best | Qwen2.5-0.5B | finetune | 494M | 0.817 | 0.796 |
| decision_best | Qwen2.5-1.5B | finetune | 1.54B | 0.848 | 0.843 |
| decision_best | Qwen2.5-3B | probe_L27 | 2.39B | 0.823 | 0.831 |
| decision_best | Qwen2.5-7B | probe_L21 | 5.44B | 0.867 | 0.865 |
| decision_best | Qwen2.5-14B | probe_L48 | 13.99B | 0.876 | 0.891 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | Qwen2.5-0.5B | 494M | 0.817 | 6.07B | 12.3x | yes |
| prompt | finetune | Qwen2.5-1.5B | 1.54B | 0.848 | 9.67B | 6.3x | yes |
| prompt | probe_best | Qwen2.5-0.5B | 405M | 0.698 | 1.46B | 3.6x | yes |
| prompt | probe_best | Qwen2.5-1.5B | 1.22B | 0.790 | 4.25B | 3.5x | yes |
| prompt | probe_best | Qwen2.5-3B | 2.39B | 0.823 | 6.53B | 2.7x | yes |
| prompt | probe_best | Qwen2.5-7B | 5.44B | 0.867 | 13.64B | 2.5x | yes |
| prompt | probe_best | Qwen2.5-14B | 13.99B | 0.876 | >14.77B | >1.1x | no |
| prompt | probe_full | Qwen2.5-0.5B | 494M | 0.669 | 1.30B | 2.6x | yes |
| prompt | probe_full | Qwen2.5-1.5B | 1.54B | 0.764 | 2.99B | 1.9x | yes |
| prompt | probe_full | Qwen2.5-3B | 3.09B | 0.803 | 5.06B | 1.6x | yes |
| prompt | probe_full | Qwen2.5-7B | 7.07B | 0.857 | 11.33B | 1.6x | yes |
| prompt | probe_full | Qwen2.5-14B | 13.99B | 0.876 | >14.77B | >1.1x | no |
| prompt | decision_best | Qwen2.5-0.5B | 494M | 0.817 | 6.07B | 12.3x | yes |
| prompt | decision_best | Qwen2.5-1.5B | 1.54B | 0.848 | 9.67B | 6.3x | yes |
| prompt | decision_best | Qwen2.5-3B | 2.39B | 0.823 | 6.53B | 2.7x | yes |
| prompt | decision_best | Qwen2.5-7B | 5.44B | 0.867 | 13.64B | 2.5x | yes |
| prompt | decision_best | Qwen2.5-14B | 13.99B | 0.876 | >14.77B | >1.1x | no |
| prompt_k5 | finetune | Qwen2.5-0.5B | 494M | 0.817 | 2.82B | 5.7x | yes |
| prompt_k5 | finetune | Qwen2.5-1.5B | 1.54B | 0.848 | 5.08B | 3.3x | yes |
| prompt_k5 | probe_best | Qwen2.5-0.5B | 405M | 0.698 | 878M | 2.2x | yes |
| prompt_k5 | probe_best | Qwen2.5-1.5B | 1.22B | 0.790 | 2.18B | 1.8x | yes |
| prompt_k5 | probe_best | Qwen2.5-3B | 2.39B | 0.823 | 2.98B | 1.2x | yes |
| prompt_k5 | probe_best | Qwen2.5-7B | 5.44B | 0.867 | 7.98B | 1.5x | yes |
| prompt_k5 | probe_best | Qwen2.5-14B | 13.99B | 0.876 | 9.95B | 0.7x | yes |
| prompt_k5 | probe_full | Qwen2.5-0.5B | 494M | 0.669 | 660M | 1.3x | yes |
| prompt_k5 | probe_full | Qwen2.5-1.5B | 1.54B | 0.764 | 1.68B | 1.1x | yes |
| prompt_k5 | probe_full | Qwen2.5-3B | 3.09B | 0.803 | 2.47B | 0.8x | yes |
| prompt_k5 | probe_full | Qwen2.5-7B | 7.07B | 0.857 | 6.25B | 0.9x | yes |
| prompt_k5 | probe_full | Qwen2.5-14B | 13.99B | 0.876 | 9.95B | 0.7x | yes |
| prompt_k5 | decision_best | Qwen2.5-0.5B | 494M | 0.817 | 2.82B | 5.7x | yes |
| prompt_k5 | decision_best | Qwen2.5-1.5B | 1.54B | 0.848 | 5.08B | 3.3x | yes |
| prompt_k5 | decision_best | Qwen2.5-3B | 2.39B | 0.823 | 2.98B | 1.2x | yes |
| prompt_k5 | decision_best | Qwen2.5-7B | 5.44B | 0.867 | 7.98B | 1.5x | yes |
| prompt_k5 | decision_best | Qwen2.5-14B | 13.99B | 0.876 | 9.95B | 0.7x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 1.54 | [1.22, 2.30] | -0.67 | no | 0.67 (extrapolation) |
| infer | 0.29 | [0.23, 0.34] | -0.16 | no | 0.00 |
| adapt | 1.24 | [0.92, 2.00] | -0.52 | no | 0.67 (extrapolation) |
| prefix | 0.57 | [0.49, 0.64] | -0.21 | no | 0.00 |
| total_k5 | 1.24 | [0.92, 2.02] | -0.62 | no | 0.67 (extrapolation) |
| prefix_k5 | 0.27 | [0.20, 0.34] | -0.16 | no | 0.00 |
| total_best | 1.69 | [1.32, 2.25] | -0.95 | no | 0.82 (extrapolation) |
| total_best_k5 | 1.39 | [1.04, 1.96] | -0.90 | no | 0.82 (extrapolation) |
| head (by subtraction) | 0.01 | | | |

## Jev's effective size (Jev's accuracy 0.912; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >14.77B |
| prompt_k5 | >14.77B |
| probe_full | >13.99B |
| probe_best | >13.99B |
| finetune | >1.54B |
| decision_best | >13.99B |
