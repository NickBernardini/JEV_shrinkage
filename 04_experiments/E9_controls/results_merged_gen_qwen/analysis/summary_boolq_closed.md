# E1 boolq_closed: general vs decision models

Test items: 2000. Floor 0.622 (most frequent label); ceiling 0.736.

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
| finetune | Qwen2.5-0.5B | finetune | 494M | 0.643 | 0.635 |
| finetune | Qwen2.5-1.5B | finetune | 1.54B | 0.683 | 0.668 |
| decision_best | Qwen2.5-0.5B | finetune | 494M | 0.643 | 0.635 |
| decision_best | Qwen2.5-1.5B | finetune | 1.54B | 0.683 | 0.668 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | Qwen2.5-0.5B | 494M | 0.643 | 11.62B | 23.5x | yes |
| prompt | finetune | Qwen2.5-1.5B | 1.54B | 0.683 | 13.64B | 8.8x | yes |
| prompt | decision_best | Qwen2.5-0.5B | 494M | 0.643 | 11.62B | 23.5x | yes |
| prompt | decision_best | Qwen2.5-1.5B | 1.54B | 0.683 | 13.64B | 8.8x | yes |
| prompt_k5 | finetune | Qwen2.5-0.5B | 494M | 0.643 | 5.95B | 12.0x | yes |
| prompt_k5 | finetune | Qwen2.5-1.5B | 1.54B | 0.683 | 8.66B | 5.6x | yes |
| prompt_k5 | decision_best | Qwen2.5-0.5B | 494M | 0.643 | 5.95B | 12.0x | yes |
| prompt_k5 | decision_best | Qwen2.5-1.5B | 1.54B | 0.683 | 8.66B | 5.6x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 0.99 | [0.80, 1.18] | -0.26 | yes (read as a bound) | 0.00 |
| total_k5 | 0.75 | [0.59, 0.96] | -0.26 | yes (read as a bound) | 0.00 |
| total_best | 0.99 | [0.80, 1.18] | -0.26 | yes (read as a bound) | 0.00 |
| total_best_k5 | 0.75 | [0.59, 0.96] | -0.26 | yes (read as a bound) | 0.00 |
