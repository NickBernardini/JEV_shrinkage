# E1 boolq: general vs decision models

Test items: 2000. Floor 0.622 (most frequent label); ceiling 0.912.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | pythia-70m | prompt | 70M | 0.608 |  |
| prompt | pythia-160m | prompt | 162M | 0.596 |  |
| prompt | pythia-410m | prompt | 405M | 0.582 |  |
| prompt | pythia-1b | prompt | 1.01B | 0.619 |  |
| prompt | pythia-1.4b | prompt | 1.41B | 0.624 |  |
| prompt | pythia-2.8b | prompt | 2.78B | 0.620 |  |
| prompt | pythia-6.9b | prompt | 6.86B | 0.621 |  |
| prompt | pythia-12b | prompt | 11.85B | 0.641 |  |
| prompt_k5 | pythia-70m | prompt_k5 | 70M | 0.512 |  |
| prompt_k5 | pythia-160m | prompt_k5 | 162M | 0.601 |  |
| prompt_k5 | pythia-410m | prompt_k5 | 405M | 0.493 |  |
| prompt_k5 | pythia-1b | prompt_k5 | 1.01B | 0.436 |  |
| prompt_k5 | pythia-1.4b | prompt_k5 | 1.41B | 0.584 |  |
| prompt_k5 | pythia-2.8b | prompt_k5 | 2.78B | 0.594 |  |
| prompt_k5 | pythia-6.9b | prompt_k5 | 6.86B | 0.626 |  |
| prompt_k5 | pythia-12b | prompt_k5 | 11.85B | 0.661 |  |
| finetune | pythia-70m | finetune | 70M | 0.650 | 0.645 |
| finetune | pythia-160m | finetune | 162M | 0.679 | 0.688 |
| finetune | pythia-410m | finetune | 405M | 0.776 | 0.742 |
| finetune | pythia-1b | finetune | 1.01B | 0.770 | 0.777 |
| finetune | pythia-1.4b | finetune | 1.41B | 0.790 | 0.789 |
| decision_best | pythia-70m | finetune | 70M | 0.650 | 0.645 |
| decision_best | pythia-160m | finetune | 162M | 0.679 | 0.688 |
| decision_best | pythia-410m | finetune | 405M | 0.776 | 0.742 |
| decision_best | pythia-1b | finetune | 1.01B | 0.770 | 0.777 |
| decision_best | pythia-1.4b | finetune | 1.41B | 0.790 | 0.789 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 70M | 0.650 | >11.85B | >168.2x | no |
| prompt | finetune | pythia-160m | 162M | 0.679 | >11.85B | >73.0x | yes |
| prompt | finetune | pythia-410m | 405M | 0.776 | >11.85B | >29.2x | yes |
| prompt | finetune | pythia-1b | 1.01B | 0.770 | >11.85B | >11.7x | yes |
| prompt | finetune | pythia-1.4b | 1.41B | 0.790 | >11.85B | >8.4x | yes |
| prompt | decision_best | pythia-70m | 70M | 0.650 | >11.85B | >168.2x | no |
| prompt | decision_best | pythia-160m | 162M | 0.679 | >11.85B | >73.0x | yes |
| prompt | decision_best | pythia-410m | 405M | 0.776 | >11.85B | >29.2x | yes |
| prompt | decision_best | pythia-1b | 1.01B | 0.770 | >11.85B | >11.7x | yes |
| prompt | decision_best | pythia-1.4b | 1.41B | 0.790 | >11.85B | >8.4x | yes |
| prompt_k5 | finetune | pythia-70m | 70M | 0.650 | 9.90B | 140.5x | no |
| prompt_k5 | finetune | pythia-160m | 162M | 0.679 | >11.85B | >73.0x | no |
| prompt_k5 | finetune | pythia-410m | 405M | 0.776 | >11.85B | >29.2x | yes |
| prompt_k5 | finetune | pythia-1b | 1.01B | 0.770 | >11.85B | >11.7x | yes |
| prompt_k5 | finetune | pythia-1.4b | 1.41B | 0.790 | >11.85B | >8.4x | yes |
| prompt_k5 | decision_best | pythia-70m | 70M | 0.650 | 9.90B | 140.5x | no |
| prompt_k5 | decision_best | pythia-160m | 162M | 0.679 | >11.85B | >73.0x | no |
| prompt_k5 | decision_best | pythia-410m | 405M | 0.776 | >11.85B | >29.2x | yes |
| prompt_k5 | decision_best | pythia-1b | 1.01B | 0.770 | >11.85B | >11.7x | yes |
| prompt_k5 | decision_best | pythia-1.4b | 1.41B | 0.790 | >11.85B | >8.4x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 1.33 | [1.23, 2.99] | -0.57 | yes (read as a bound) | 0.13 |
| total_k5 | 1.37 | [1.20, 1.55] | -0.52 | no | 0.17 |
| total_best | 1.33 | [1.23, 2.99] | -0.57 | yes (read as a bound) | 0.13 |
| total_best_k5 | 1.37 | [1.20, 1.55] | -0.52 | no | 0.17 |

## Jev's effective size (Jev's accuracy 0.912; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| finetune | >1.41B |
| decision_best | >1.41B |
