# E1 boolq: general vs decision models

Test items: 2000. Floor 0.622 (most frequent label); ceiling 0.912.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | Qwen2.5-0.5B-Instruct | prompt | 494M | 0.675 |  |
| prompt | Qwen2.5-1.5B-Instruct | prompt | 1.54B | 0.776 |  |
| prompt | Qwen2.5-3B-Instruct | prompt | 3.09B | 0.710 |  |
| prompt | Qwen2.5-7B-Instruct | prompt | 7.62B | 0.831 |  |
| prompt | Qwen2.5-14B-Instruct | prompt | 14.77B | 0.830 |  |
| prompt_k5 | Qwen2.5-0.5B-Instruct | prompt_k5 | 494M | 0.648 |  |
| prompt_k5 | Qwen2.5-1.5B-Instruct | prompt_k5 | 1.54B | 0.770 |  |
| prompt_k5 | Qwen2.5-3B-Instruct | prompt_k5 | 3.09B | 0.776 |  |
| prompt_k5 | Qwen2.5-7B-Instruct | prompt_k5 | 7.62B | 0.858 |  |
| prompt_k5 | Qwen2.5-14B-Instruct | prompt_k5 | 14.77B | 0.862 |  |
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
| prompt | finetune | Qwen2.5-0.5B | 494M | 0.817 | 6.62B | 13.4x | yes |
| prompt | finetune | Qwen2.5-1.5B | 1.54B | 0.848 | >14.77B | >9.6x | no |
| prompt | probe_best | Qwen2.5-0.5B | 405M | 0.698 | 722M | 1.8x | yes |
| prompt | probe_best | Qwen2.5-1.5B | 1.22B | 0.790 | 5.04B | 4.1x | yes |
| prompt | probe_best | Qwen2.5-3B | 2.39B | 0.823 | 7.01B | 2.9x | yes |
| prompt | probe_best | Qwen2.5-7B | 5.44B | 0.867 | >14.77B | >2.7x | yes |
| prompt | probe_best | Qwen2.5-14B | 13.99B | 0.876 | >14.77B | >1.1x | yes |
| prompt | probe_full | Qwen2.5-0.5B | 494M | 0.669 | <494M | <1.0x | yes |
| prompt | probe_full | Qwen2.5-1.5B | 1.54B | 0.764 | 3.83B | 2.5x | yes |
| prompt | probe_full | Qwen2.5-3B | 3.09B | 0.803 | 5.76B | 1.9x | yes |
| prompt | probe_full | Qwen2.5-7B | 7.07B | 0.857 | >14.77B | >2.1x | yes |
| prompt | probe_full | Qwen2.5-14B | 13.99B | 0.876 | >14.77B | >1.1x | yes |
| prompt | decision_best | Qwen2.5-0.5B | 494M | 0.817 | 6.62B | 13.4x | yes |
| prompt | decision_best | Qwen2.5-1.5B | 1.54B | 0.848 | >14.77B | >9.6x | no |
| prompt | decision_best | Qwen2.5-3B | 2.39B | 0.823 | 7.01B | 2.9x | yes |
| prompt | decision_best | Qwen2.5-7B | 5.44B | 0.867 | >14.77B | >2.7x | yes |
| prompt | decision_best | Qwen2.5-14B | 13.99B | 0.876 | >14.77B | >1.1x | yes |
| prompt_k5 | finetune | Qwen2.5-0.5B | 494M | 0.817 | 4.86B | 9.8x | yes |
| prompt_k5 | finetune | Qwen2.5-1.5B | 1.54B | 0.848 | 6.82B | 4.4x | yes |
| prompt_k5 | probe_best | Qwen2.5-0.5B | 405M | 0.698 | 787M | 1.9x | yes |
| prompt_k5 | probe_best | Qwen2.5-1.5B | 1.22B | 0.790 | 3.62B | 3.0x | yes |
| prompt_k5 | probe_best | Qwen2.5-3B | 2.39B | 0.823 | 5.17B | 2.2x | yes |
| prompt_k5 | probe_best | Qwen2.5-7B | 5.44B | 0.867 | >14.77B | >2.7x | no |
| prompt_k5 | probe_best | Qwen2.5-14B | 13.99B | 0.876 | >14.77B | >1.1x | no |
| prompt_k5 | probe_full | Qwen2.5-0.5B | 494M | 0.669 | 601M | 1.2x | yes |
| prompt_k5 | probe_full | Qwen2.5-1.5B | 1.54B | 0.764 | 1.45B | 0.9x | yes |
| prompt_k5 | probe_full | Qwen2.5-3B | 3.09B | 0.803 | 4.19B | 1.4x | yes |
| prompt_k5 | probe_full | Qwen2.5-7B | 7.07B | 0.857 | 7.53B | 1.1x | yes |
| prompt_k5 | probe_full | Qwen2.5-14B | 13.99B | 0.876 | >14.77B | >1.1x | no |
| prompt_k5 | decision_best | Qwen2.5-0.5B | 494M | 0.817 | 4.86B | 9.8x | yes |
| prompt_k5 | decision_best | Qwen2.5-1.5B | 1.54B | 0.848 | 6.82B | 4.4x | yes |
| prompt_k5 | decision_best | Qwen2.5-3B | 2.39B | 0.823 | 5.17B | 2.2x | yes |
| prompt_k5 | decision_best | Qwen2.5-7B | 5.44B | 0.867 | >14.77B | >2.7x | no |
| prompt_k5 | decision_best | Qwen2.5-14B | 13.99B | 0.876 | >14.77B | >1.1x | no |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 1.46 | [1.09, 2.31] | -0.27 | no | 0.67 (extrapolation) |
| infer | 0.20 | [0.12, 0.29] | 0.24 | no | 0.00 |
| adapt | 1.24 | [0.90, 2.07] | -0.52 | no | 0.67 (extrapolation) |
| prefix | 0.48 | [0.38, 0.58] | 0.20 | no | 0.00 |
| total_k5 | 1.31 | [0.97, 2.18] | -0.50 | no | 0.67 (extrapolation) |
| prefix_k5 | 0.34 | [0.26, 0.42] | -0.03 | no | 0.00 |
| total_best | 1.60 | [1.20, 2.16] | -0.55 | no | 0.82 (extrapolation) |
| total_best_k5 | 1.46 | [1.08, 2.03] | -0.78 | no | 0.82 (extrapolation) |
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
