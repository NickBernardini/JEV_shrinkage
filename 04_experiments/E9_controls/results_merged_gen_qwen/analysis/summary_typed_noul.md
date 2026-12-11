# E1 typed_noul: general vs decision models

Test items: 600. Floor 0.625 (most frequent answer per question type (train)); ceiling 0.845.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | Qwen2.5-0.5B | prompt | 494M | 0.375 |  |
| prompt | Qwen2.5-1.5B | prompt | 1.54B | 0.540 |  |
| prompt | Qwen2.5-3B | prompt | 3.09B | 0.583 |  |
| prompt | Qwen2.5-7B | prompt | 7.62B | 0.520 |  |
| prompt | Qwen2.5-14B | prompt | 14.77B | 0.617 |  |
| prompt_k5 | Qwen2.5-0.5B | prompt_k5 | 494M | 0.508 |  |
| prompt_k5 | Qwen2.5-1.5B | prompt_k5 | 1.54B | 0.443 |  |
| prompt_k5 | Qwen2.5-3B | prompt_k5 | 3.09B | 0.630 |  |
| prompt_k5 | Qwen2.5-7B | prompt_k5 | 7.62B | 0.700 |  |
| prompt_k5 | Qwen2.5-14B | prompt_k5 | 14.77B | 0.757 |  |
| finetune | Qwen2.5-0.5B | finetune | 494M | 0.822 | 0.791 |
| finetune | Qwen2.5-1.5B | finetune | 1.54B | 0.840 | 0.817 |
| decision_best | Qwen2.5-0.5B | finetune | 494M | 0.822 | 0.791 |
| decision_best | Qwen2.5-1.5B | finetune | 1.54B | 0.840 | 0.817 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | Qwen2.5-0.5B | 494M | 0.822 | >14.77B | >29.9x | yes |
| prompt | finetune | Qwen2.5-1.5B | 1.54B | 0.840 | >14.77B | >9.6x | yes |
| prompt | decision_best | Qwen2.5-0.5B | 494M | 0.822 | >14.77B | >29.9x | yes |
| prompt | decision_best | Qwen2.5-1.5B | 1.54B | 0.840 | >14.77B | >9.6x | yes |
| prompt_k5 | finetune | Qwen2.5-0.5B | 494M | 0.822 | >14.77B | >29.9x | yes |
| prompt_k5 | finetune | Qwen2.5-1.5B | 1.54B | 0.840 | >14.77B | >9.6x | yes |
| prompt_k5 | decision_best | Qwen2.5-0.5B | 494M | 0.822 | >14.77B | >29.9x | yes |
| prompt_k5 | decision_best | Qwen2.5-1.5B | 1.54B | 0.840 | >14.77B | >9.6x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 6.73 | [1.77, 9.81] | -0.24 | no | 4.60 (extrapolation) |
| total_k5 | 2.02 | [1.44, 5.08] | -0.13 | no | 0.65 (extrapolation) |
| total_best | 6.73 | [1.77, 9.81] | -0.24 | no | 4.60 (extrapolation) |
| total_best_k5 | 2.02 | [1.44, 5.08] | -0.13 | no | 0.65 (extrapolation) |

## Jev's effective size (Jev's accuracy 0.775; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >14.77B |
| prompt_k5 | >14.77B |
| finetune | <494M |
| decision_best | <494M |
