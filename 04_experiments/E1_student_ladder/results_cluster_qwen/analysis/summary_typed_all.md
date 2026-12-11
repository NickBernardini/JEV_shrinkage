# E1 typed_all: general vs decision models

Test items: 2000. Floor 0.478 (most frequent answer per question type (train)); ceiling 0.830.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | Qwen2.5-0.5B | prompt | 494M | 0.417 |  |
| prompt | Qwen2.5-1.5B | prompt | 1.54B | 0.453 |  |
| prompt | Qwen2.5-3B | prompt | 3.09B | 0.418 |  |
| prompt | Qwen2.5-7B | prompt | 7.62B | 0.505 |  |
| prompt | Qwen2.5-14B | prompt | 14.77B | 0.576 |  |
| prompt_k5 | Qwen2.5-0.5B | prompt_k5 | 494M | 0.431 |  |
| prompt_k5 | Qwen2.5-1.5B | prompt_k5 | 1.54B | 0.505 |  |
| prompt_k5 | Qwen2.5-3B | prompt_k5 | 3.09B | 0.511 |  |
| prompt_k5 | Qwen2.5-7B | prompt_k5 | 7.62B | 0.547 |  |
| prompt_k5 | Qwen2.5-14B | prompt_k5 | 14.77B | 0.612 |  |
| probe_full | Qwen2.5-0.5B | probe_full | 494M | 0.644 | 0.636 |
| probe_full | Qwen2.5-1.5B | probe_full | 1.54B | 0.706 | 0.703 |
| probe_full | Qwen2.5-3B | probe_full | 3.09B | 0.716 | 0.696 |
| probe_full | Qwen2.5-7B | probe_full | 7.07B | 0.755 | 0.739 |
| probe_full | Qwen2.5-14B | probe_full | 13.99B | 0.749 | 0.749 |
| probe_best | Qwen2.5-0.5B | probe_L24 | 494M | 0.644 | 0.636 |
| probe_best | Qwen2.5-1.5B | probe_L28 | 1.54B | 0.706 | 0.703 |
| probe_best | Qwen2.5-3B | probe_L27 | 2.39B | 0.728 | 0.704 |
| probe_best | Qwen2.5-7B | probe_L21 | 5.44B | 0.744 | 0.745 |
| probe_best | Qwen2.5-14B | probe_L36 | 10.69B | 0.759 | 0.750 |
| finetune | Qwen2.5-0.5B | finetune | 494M | 0.688 | 0.712 |
| finetune | Qwen2.5-1.5B | finetune | 1.54B | 0.783 | 0.756 |
| decision_best | Qwen2.5-0.5B | finetune | 494M | 0.688 | 0.712 |
| decision_best | Qwen2.5-1.5B | finetune | 1.54B | 0.783 | 0.756 |
| decision_best | Qwen2.5-3B | probe_L27 | 2.39B | 0.728 | 0.704 |
| decision_best | Qwen2.5-7B | probe_L21 | 5.44B | 0.744 | 0.745 |
| decision_best | Qwen2.5-14B | probe_L36 | 10.69B | 0.759 | 0.750 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | Qwen2.5-0.5B | 494M | 0.688 | >14.77B | >29.9x | yes |
| prompt | finetune | Qwen2.5-1.5B | 1.54B | 0.783 | >14.77B | >9.6x | yes |
| prompt | probe_best | Qwen2.5-0.5B | 494M | 0.644 | >14.77B | >29.9x | yes |
| prompt | probe_best | Qwen2.5-1.5B | 1.54B | 0.706 | >14.77B | >9.6x | yes |
| prompt | probe_best | Qwen2.5-3B | 2.39B | 0.728 | >14.77B | >6.2x | yes |
| prompt | probe_best | Qwen2.5-7B | 5.44B | 0.744 | >14.77B | >2.7x | yes |
| prompt | probe_best | Qwen2.5-14B | 10.69B | 0.759 | >14.77B | >1.4x | yes |
| prompt | probe_full | Qwen2.5-0.5B | 494M | 0.644 | >14.77B | >29.9x | yes |
| prompt | probe_full | Qwen2.5-1.5B | 1.54B | 0.706 | >14.77B | >9.6x | yes |
| prompt | probe_full | Qwen2.5-3B | 3.09B | 0.716 | >14.77B | >4.8x | yes |
| prompt | probe_full | Qwen2.5-7B | 7.07B | 0.755 | >14.77B | >2.1x | yes |
| prompt | probe_full | Qwen2.5-14B | 13.99B | 0.749 | >14.77B | >1.1x | yes |
| prompt | decision_best | Qwen2.5-0.5B | 494M | 0.688 | >14.77B | >29.9x | yes |
| prompt | decision_best | Qwen2.5-1.5B | 1.54B | 0.783 | >14.77B | >9.6x | yes |
| prompt | decision_best | Qwen2.5-3B | 2.39B | 0.728 | >14.77B | >6.2x | yes |
| prompt | decision_best | Qwen2.5-7B | 5.44B | 0.744 | >14.77B | >2.7x | yes |
| prompt | decision_best | Qwen2.5-14B | 10.69B | 0.759 | >14.77B | >1.4x | yes |
| prompt_k5 | finetune | Qwen2.5-0.5B | 494M | 0.688 | >14.77B | >29.9x | yes |
| prompt_k5 | finetune | Qwen2.5-1.5B | 1.54B | 0.783 | >14.77B | >9.6x | yes |
| prompt_k5 | probe_best | Qwen2.5-0.5B | 494M | 0.644 | >14.77B | >29.9x | yes |
| prompt_k5 | probe_best | Qwen2.5-1.5B | 1.54B | 0.706 | >14.77B | >9.6x | yes |
| prompt_k5 | probe_best | Qwen2.5-3B | 2.39B | 0.728 | >14.77B | >6.2x | yes |
| prompt_k5 | probe_best | Qwen2.5-7B | 5.44B | 0.744 | >14.77B | >2.7x | yes |
| prompt_k5 | probe_best | Qwen2.5-14B | 10.69B | 0.759 | >14.77B | >1.4x | yes |
| prompt_k5 | probe_full | Qwen2.5-0.5B | 494M | 0.644 | >14.77B | >29.9x | yes |
| prompt_k5 | probe_full | Qwen2.5-1.5B | 1.54B | 0.706 | >14.77B | >9.6x | yes |
| prompt_k5 | probe_full | Qwen2.5-3B | 3.09B | 0.716 | >14.77B | >4.8x | yes |
| prompt_k5 | probe_full | Qwen2.5-7B | 7.07B | 0.755 | >14.77B | >2.1x | yes |
| prompt_k5 | probe_full | Qwen2.5-14B | 13.99B | 0.749 | >14.77B | >1.1x | yes |
| prompt_k5 | decision_best | Qwen2.5-0.5B | 494M | 0.688 | >14.77B | >29.9x | yes |
| prompt_k5 | decision_best | Qwen2.5-1.5B | 1.54B | 0.783 | >14.77B | >9.6x | yes |
| prompt_k5 | decision_best | Qwen2.5-3B | 2.39B | 0.728 | >14.77B | >6.2x | yes |
| prompt_k5 | decision_best | Qwen2.5-7B | 5.44B | 0.744 | >14.77B | >2.7x | yes |
| prompt_k5 | decision_best | Qwen2.5-14B | 10.69B | 0.759 | >14.77B | >1.4x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 1.73 | [1.65, 1.82] | -0.19 | no | 0.13 |
| infer | 1.56 | [1.39, 1.74] | -0.87 | no | 0.13 |
| adapt | 0.15 | [-0.02, 0.29] | 0.67 | no | 0.13 |
| prefix | 1.58 | [1.43, 1.74] | -0.74 | no | 0.13 |
| total_k5 | 1.77 | [1.67, 1.89] | 0.01 | no | 0.17 |
| prefix_k5 | 1.62 | [1.47, 1.82] | -0.54 | no | 0.17 |
| total_best | 2.77 | [2.31, 3.82] | -1.53 | no | 1.16 (extrapolation) |
| total_best_k5 | 2.81 | [2.34, 3.86] | -1.33 | no | 1.16 (extrapolation) |
| head (by subtraction) | 0.03 | | | |

## Jev's effective size (Jev's accuracy 0.727; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >14.77B |
| prompt_k5 | >14.77B |
| probe_full | 3.98B |
| probe_best | 2.37B |
| finetune | 790M |
| decision_best | 998M |
