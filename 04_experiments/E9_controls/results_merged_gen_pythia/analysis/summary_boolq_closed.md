# E1 boolq_closed: general vs decision models

Test items: 2000. Floor 0.622 (most frequent label); ceiling 0.643.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | pythia-70m | prompt | 70M | 0.617 |  |
| prompt | pythia-160m | prompt | 162M | 0.621 |  |
| prompt | pythia-410m | prompt | 405M | 0.549 |  |
| prompt | pythia-1b | prompt | 1.01B | 0.622 |  |
| prompt | pythia-1.4b | prompt | 1.41B | 0.621 |  |
| prompt | pythia-2.8b | prompt | 2.78B | 0.523 |  |
| prompt | pythia-6.9b | prompt | 6.86B | 0.618 |  |
| prompt | pythia-12b | prompt | 11.85B | 0.621 |  |
| prompt_k5 | pythia-70m | prompt_k5 | 70M | 0.619 |  |
| prompt_k5 | pythia-160m | prompt_k5 | 162M | 0.579 |  |
| prompt_k5 | pythia-410m | prompt_k5 | 405M | 0.480 |  |
| prompt_k5 | pythia-1b | prompt_k5 | 1.01B | 0.500 |  |
| prompt_k5 | pythia-1.4b | prompt_k5 | 1.41B | 0.597 |  |
| prompt_k5 | pythia-2.8b | prompt_k5 | 2.78B | 0.600 |  |
| prompt_k5 | pythia-6.9b | prompt_k5 | 6.86B | 0.471 |  |
| prompt_k5 | pythia-12b | prompt_k5 | 11.85B | 0.580 |  |
| finetune | pythia-70m | finetune | 70M | 0.624 | 0.632 |
| finetune | pythia-160m | finetune | 162M | 0.626 | 0.644 |
| finetune | pythia-410m | finetune | 405M | 0.613 | 0.640 |
| finetune | pythia-1b | finetune | 1.01B | 0.629 | 0.635 |
| finetune | pythia-1.4b | finetune | 1.41B | 0.638 | 0.647 |
| decision_best | pythia-70m | finetune | 70M | 0.624 | 0.632 |
| decision_best | pythia-160m | finetune | 162M | 0.626 | 0.644 |
| decision_best | pythia-410m | finetune | 405M | 0.613 | 0.640 |
| decision_best | pythia-1b | finetune | 1.01B | 0.629 | 0.635 |
| decision_best | pythia-1.4b | finetune | 1.41B | 0.638 | 0.647 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 70M | 0.624 | >11.85B | >168.2x | no |
| prompt | finetune | pythia-160m | 162M | 0.626 | >11.85B | >73.0x | no |
| prompt | finetune | pythia-410m | 405M | 0.613 | 5.76B | 14.2x | no |
| prompt | finetune | pythia-1b | 1.01B | 0.629 | >11.85B | >11.7x | no |
| prompt | finetune | pythia-1.4b | 1.41B | 0.638 | >11.85B | >8.4x | no |
| prompt | decision_best | pythia-70m | 70M | 0.624 | >11.85B | >168.2x | no |
| prompt | decision_best | pythia-160m | 162M | 0.626 | >11.85B | >73.0x | no |
| prompt | decision_best | pythia-410m | 405M | 0.613 | 5.76B | 14.2x | no |
| prompt | decision_best | pythia-1b | 1.01B | 0.629 | >11.85B | >11.7x | no |
| prompt | decision_best | pythia-1.4b | 1.41B | 0.638 | >11.85B | >8.4x | no |
| prompt_k5 | finetune | pythia-70m | 70M | 0.624 | >11.85B | >168.2x | no |
| prompt_k5 | finetune | pythia-160m | 162M | 0.626 | >11.85B | >73.0x | no |
| prompt_k5 | finetune | pythia-410m | 405M | 0.613 | >11.85B | >29.2x | no |
| prompt_k5 | finetune | pythia-1b | 1.01B | 0.629 | >11.85B | >11.7x | no |
| prompt_k5 | finetune | pythia-1.4b | 1.41B | 0.638 | >11.85B | >8.4x | no |
| prompt_k5 | decision_best | pythia-70m | 70M | 0.624 | >11.85B | >168.2x | no |
| prompt_k5 | decision_best | pythia-160m | 162M | 0.626 | >11.85B | >73.0x | no |
| prompt_k5 | decision_best | pythia-410m | 405M | 0.613 | >11.85B | >29.2x | no |
| prompt_k5 | decision_best | pythia-1b | 1.01B | 0.629 | >11.85B | >11.7x | no |
| prompt_k5 | decision_best | pythia-1.4b | 1.41B | 0.638 | >11.85B | >8.4x | no |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 5.95 | [-1.48, 6.62] | -0.03 | yes (read as a bound) | 4.93 (extrapolation) |
| total_k5 | 4.99 | [-0.66, 7.67] | 0.02 | no | 3.97 (extrapolation) |
| total_best | 5.95 | [-1.48, 6.62] | -0.03 | yes (read as a bound) | 4.93 (extrapolation) |
| total_best_k5 | 4.99 | [-0.66, 7.67] | 0.02 | no | 3.97 (extrapolation) |
