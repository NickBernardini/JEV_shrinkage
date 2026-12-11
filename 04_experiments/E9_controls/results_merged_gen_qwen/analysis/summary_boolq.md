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
| finetune | Qwen2.5-0.5B | finetune | 494M | 0.813 | 0.804 |
| finetune | Qwen2.5-1.5B | finetune | 1.54B | 0.845 | 0.853 |
| decision_best | Qwen2.5-0.5B | finetune | 494M | 0.813 | 0.804 |
| decision_best | Qwen2.5-1.5B | finetune | 1.54B | 0.845 | 0.853 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | Qwen2.5-0.5B | 494M | 0.813 | 5.75B | 11.6x | yes |
| prompt | finetune | Qwen2.5-1.5B | 1.54B | 0.845 | 9.17B | 5.9x | yes |
| prompt | decision_best | Qwen2.5-0.5B | 494M | 0.813 | 5.75B | 11.6x | yes |
| prompt | decision_best | Qwen2.5-1.5B | 1.54B | 0.845 | 9.17B | 5.9x | yes |
| prompt_k5 | finetune | Qwen2.5-0.5B | 494M | 0.813 | 2.72B | 5.5x | yes |
| prompt_k5 | finetune | Qwen2.5-1.5B | 1.54B | 0.845 | 4.74B | 3.1x | yes |
| prompt_k5 | decision_best | Qwen2.5-0.5B | 494M | 0.813 | 2.72B | 5.5x | yes |
| prompt_k5 | decision_best | Qwen2.5-1.5B | 1.54B | 0.845 | 4.74B | 3.1x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 1.48 | [1.19, 2.19] | -0.67 | no | 0.61 (extrapolation) |
| total_k5 | 1.18 | [0.89, 1.84] | -0.62 | no | 0.61 (extrapolation) |
| total_best | 1.48 | [1.19, 2.19] | -0.67 | no | 0.61 (extrapolation) |
| total_best_k5 | 1.18 | [0.89, 1.84] | -0.62 | no | 0.61 (extrapolation) |

## Jev's effective size (Jev's accuracy 0.912; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >14.77B |
| prompt_k5 | >14.77B |
| finetune | >1.54B |
| decision_best | >1.54B |
