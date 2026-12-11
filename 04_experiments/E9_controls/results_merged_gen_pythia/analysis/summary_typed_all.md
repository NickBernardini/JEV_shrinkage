# E1 typed_all: general vs decision models

Test items: 2000. Floor 0.478 (most frequent answer per question type (train)); ceiling 0.830.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | pythia-70m | prompt | 70M | 0.265 |  |
| prompt | pythia-160m | prompt | 162M | 0.269 |  |
| prompt | pythia-410m | prompt | 405M | 0.306 |  |
| prompt | pythia-1b | prompt | 1.01B | 0.272 |  |
| prompt | pythia-1.4b | prompt | 1.41B | 0.388 |  |
| prompt | pythia-2.8b | prompt | 2.78B | 0.298 |  |
| prompt | pythia-6.9b | prompt | 6.86B | 0.345 |  |
| prompt | pythia-12b | prompt | 11.85B | 0.362 |  |
| prompt_k5 | pythia-70m | prompt_k5 | 70M | 0.310 |  |
| prompt_k5 | pythia-160m | prompt_k5 | 162M | 0.327 |  |
| prompt_k5 | pythia-410m | prompt_k5 | 405M | 0.368 |  |
| prompt_k5 | pythia-1b | prompt_k5 | 1.01B | 0.386 |  |
| prompt_k5 | pythia-1.4b | prompt_k5 | 1.41B | 0.364 |  |
| prompt_k5 | pythia-2.8b | prompt_k5 | 2.78B | 0.357 |  |
| prompt_k5 | pythia-6.9b | prompt_k5 | 6.86B | 0.381 |  |
| prompt_k5 | pythia-12b | prompt_k5 | 11.85B | 0.334 |  |
| finetune | pythia-70m | finetune | 70M | 0.514 | 0.524 |
| finetune | pythia-160m | finetune | 162M | 0.610 | 0.589 |
| finetune | pythia-410m | finetune | 405M | 0.724 | 0.707 |
| finetune | pythia-1b | finetune | 1.01B | 0.705 | 0.692 |
| finetune | pythia-1.4b | finetune | 1.41B | 0.731 | 0.717 |
| decision_best | pythia-70m | finetune | 70M | 0.514 | 0.524 |
| decision_best | pythia-160m | finetune | 162M | 0.610 | 0.589 |
| decision_best | pythia-410m | finetune | 405M | 0.724 | 0.707 |
| decision_best | pythia-1b | finetune | 1.01B | 0.705 | 0.692 |
| decision_best | pythia-1.4b | finetune | 1.41B | 0.731 | 0.717 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 70M | 0.514 | >11.85B | >168.2x | yes |
| prompt | finetune | pythia-160m | 162M | 0.610 | >11.85B | >73.0x | yes |
| prompt | finetune | pythia-410m | 405M | 0.724 | >11.85B | >29.2x | yes |
| prompt | finetune | pythia-1b | 1.01B | 0.705 | >11.85B | >11.7x | yes |
| prompt | finetune | pythia-1.4b | 1.41B | 0.731 | >11.85B | >8.4x | yes |
| prompt | decision_best | pythia-70m | 70M | 0.514 | >11.85B | >168.2x | yes |
| prompt | decision_best | pythia-160m | 162M | 0.610 | >11.85B | >73.0x | yes |
| prompt | decision_best | pythia-410m | 405M | 0.724 | >11.85B | >29.2x | yes |
| prompt | decision_best | pythia-1b | 1.01B | 0.705 | >11.85B | >11.7x | yes |
| prompt | decision_best | pythia-1.4b | 1.41B | 0.731 | >11.85B | >8.4x | yes |
| prompt_k5 | finetune | pythia-70m | 70M | 0.514 | >11.85B | >168.2x | yes |
| prompt_k5 | finetune | pythia-160m | 162M | 0.610 | >11.85B | >73.0x | yes |
| prompt_k5 | finetune | pythia-410m | 405M | 0.724 | >11.85B | >29.2x | yes |
| prompt_k5 | finetune | pythia-1b | 1.01B | 0.705 | >11.85B | >11.7x | yes |
| prompt_k5 | finetune | pythia-1.4b | 1.41B | 0.731 | >11.85B | >8.4x | yes |
| prompt_k5 | decision_best | pythia-70m | 70M | 0.514 | >11.85B | >168.2x | yes |
| prompt_k5 | decision_best | pythia-160m | 162M | 0.610 | >11.85B | >73.0x | yes |
| prompt_k5 | decision_best | pythia-410m | 405M | 0.724 | >11.85B | >29.2x | yes |
| prompt_k5 | decision_best | pythia-1b | 1.01B | 0.705 | >11.85B | >11.7x | yes |
| prompt_k5 | decision_best | pythia-1.4b | 1.41B | 0.731 | >11.85B | >8.4x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 6.30 | [6.21, 6.42] | -0.46 | no | 4.74 (extrapolation) |
| total_k5 | 5.97 | [5.84, 6.10] | -0.44 | no | 4.41 (extrapolation) |
| total_best | 6.30 | [6.21, 6.42] | -0.46 | no | 4.74 (extrapolation) |
| total_best_k5 | 5.97 | [5.84, 6.10] | -0.44 | no | 4.41 (extrapolation) |

## Jev's effective size (Jev's accuracy 0.727; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| finetune | 1.32B |
| decision_best | 1.32B |
