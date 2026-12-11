# E1 mmlu: general vs decision models

Test items: 2000. Floor 0.267 (most frequent label); ceiling 0.920.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | Qwen2.5-0.5B | prompt | 494M | 0.496 |  |
| prompt | Qwen2.5-1.5B | prompt | 1.54B | 0.611 |  |
| prompt | Qwen2.5-3B | prompt | 3.09B | 0.661 |  |
| prompt | Qwen2.5-7B | prompt | 7.62B | 0.715 |  |
| prompt | Qwen2.5-14B | prompt | 14.77B | 0.763 |  |
| prompt_k5 | Qwen2.5-0.5B | prompt_k5 | 494M | 0.494 |  |
| prompt_k5 | Qwen2.5-1.5B | prompt_k5 | 1.54B | 0.621 |  |
| prompt_k5 | Qwen2.5-3B | prompt_k5 | 3.09B | 0.651 |  |
| prompt_k5 | Qwen2.5-7B | prompt_k5 | 7.62B | 0.713 |  |
| prompt_k5 | Qwen2.5-14B | prompt_k5 | 14.77B | 0.766 |  |
| finetune | Qwen2.5-0.5B | finetune | 494M | 0.491 | 0.440 |
| finetune | Qwen2.5-1.5B | finetune | 1.54B | 0.620 | 0.608 |
| decision_best | Qwen2.5-0.5B | finetune | 494M | 0.491 | 0.440 |
| decision_best | Qwen2.5-1.5B | finetune | 1.54B | 0.620 | 0.608 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | Qwen2.5-0.5B | 494M | 0.491 | <494M | <1.0x | yes |
| prompt | finetune | Qwen2.5-1.5B | 1.54B | 0.620 | 1.74B | 1.1x | yes |
| prompt | decision_best | Qwen2.5-0.5B | 494M | 0.491 | <494M | <1.0x | yes |
| prompt | decision_best | Qwen2.5-1.5B | 1.54B | 0.620 | 1.74B | 1.1x | yes |
| prompt_k5 | finetune | Qwen2.5-0.5B | 494M | 0.491 | <494M | <1.0x | yes |
| prompt_k5 | finetune | Qwen2.5-1.5B | 1.54B | 0.620 | 1.52B | 1.0x | yes |
| prompt_k5 | decision_best | Qwen2.5-0.5B | 494M | 0.491 | <494M | <1.0x | yes |
| prompt_k5 | decision_best | Qwen2.5-1.5B | 1.54B | 0.620 | 1.52B | 1.0x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 0.07 | [0.01, 0.12] | 0.25 | no | 0.00 |
| total_k5 | 0.07 | [0.01, 0.12] | 0.25 | no | 0.00 |
| total_best | 0.07 | [0.01, 0.12] | 0.25 | no | 0.00 |
| total_best_k5 | 0.07 | [0.01, 0.12] | 0.25 | no | 0.00 |

## Jev's effective size (Jev's accuracy 0.918; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >14.77B |
| prompt_k5 | >14.77B |
| finetune | >1.54B |
| decision_best | >1.54B |
