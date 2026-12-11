# E1 typed_noul: general vs decision models

Test items: 600. Floor 0.625 (most frequent answer per question type (train)); ceiling 0.840.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | pythia-70m | prompt | 70M | 0.645 |  |
| prompt | pythia-160m | prompt | 162M | 0.508 |  |
| prompt | pythia-410m | prompt | 405M | 0.508 |  |
| prompt | pythia-1b | prompt | 1.01B | 0.508 |  |
| prompt | pythia-1.4b | prompt | 1.41B | 0.503 |  |
| prompt | pythia-2.8b | prompt | 2.78B | 0.635 |  |
| prompt | pythia-6.9b | prompt | 6.86B | 0.508 |  |
| prompt | pythia-12b | prompt | 11.85B | 0.507 |  |
| prompt_k5 | pythia-70m | prompt_k5 | 70M | 0.598 |  |
| prompt_k5 | pythia-160m | prompt_k5 | 162M | 0.508 |  |
| prompt_k5 | pythia-410m | prompt_k5 | 405M | 0.508 |  |
| prompt_k5 | pythia-1b | prompt_k5 | 1.01B | 0.492 |  |
| prompt_k5 | pythia-1.4b | prompt_k5 | 1.41B | 0.513 |  |
| prompt_k5 | pythia-2.8b | prompt_k5 | 2.78B | 0.498 |  |
| prompt_k5 | pythia-6.9b | prompt_k5 | 6.86B | 0.513 |  |
| prompt_k5 | pythia-12b | prompt_k5 | 11.85B | 0.565 |  |
| finetune | pythia-70m | finetune | 70M | 0.693 | 0.699 |
| finetune | pythia-160m | finetune | 162M | 0.770 | 0.761 |
| finetune | pythia-410m | finetune | 405M | 0.810 | 0.778 |
| finetune | pythia-1b | finetune | 1.01B | 0.790 | 0.758 |
| finetune | pythia-1.4b | finetune | 1.41B | 0.765 | 0.794 |
| decision_best | pythia-70m | finetune | 70M | 0.693 | 0.699 |
| decision_best | pythia-160m | finetune | 162M | 0.770 | 0.761 |
| decision_best | pythia-410m | finetune | 405M | 0.810 | 0.778 |
| decision_best | pythia-1b | finetune | 1.01B | 0.790 | 0.758 |
| decision_best | pythia-1.4b | finetune | 1.41B | 0.765 | 0.794 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 70M | 0.693 | >11.85B | >168.2x | no |
| prompt | finetune | pythia-160m | 162M | 0.770 | >11.85B | >73.0x | yes |
| prompt | finetune | pythia-410m | 405M | 0.810 | >11.85B | >29.2x | yes |
| prompt | finetune | pythia-1b | 1.01B | 0.790 | >11.85B | >11.7x | yes |
| prompt | finetune | pythia-1.4b | 1.41B | 0.765 | >11.85B | >8.4x | yes |
| prompt | decision_best | pythia-70m | 70M | 0.693 | >11.85B | >168.2x | no |
| prompt | decision_best | pythia-160m | 162M | 0.770 | >11.85B | >73.0x | yes |
| prompt | decision_best | pythia-410m | 405M | 0.810 | >11.85B | >29.2x | yes |
| prompt | decision_best | pythia-1b | 1.01B | 0.790 | >11.85B | >11.7x | yes |
| prompt | decision_best | pythia-1.4b | 1.41B | 0.765 | >11.85B | >8.4x | yes |
| prompt_k5 | finetune | pythia-70m | 70M | 0.693 | >11.85B | >168.2x | yes |
| prompt_k5 | finetune | pythia-160m | 162M | 0.770 | >11.85B | >73.0x | yes |
| prompt_k5 | finetune | pythia-410m | 405M | 0.810 | >11.85B | >29.2x | yes |
| prompt_k5 | finetune | pythia-1b | 1.01B | 0.790 | >11.85B | >11.7x | yes |
| prompt_k5 | finetune | pythia-1.4b | 1.41B | 0.765 | >11.85B | >8.4x | yes |
| prompt_k5 | decision_best | pythia-70m | 70M | 0.693 | >11.85B | >168.2x | yes |
| prompt_k5 | decision_best | pythia-160m | 162M | 0.770 | >11.85B | >73.0x | yes |
| prompt_k5 | decision_best | pythia-410m | 405M | 0.810 | >11.85B | >29.2x | yes |
| prompt_k5 | decision_best | pythia-1b | 1.01B | 0.790 | >11.85B | >11.7x | yes |
| prompt_k5 | decision_best | pythia-1.4b | 1.41B | 0.765 | >11.85B | >8.4x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 6.72 | [6.29, 7.24] | -0.72 | no | 4.58 (extrapolation) |
| total_k5 | 6.87 | [6.52, 7.27] | -0.73 | no | 4.74 (extrapolation) |
| total_best | 6.72 | [6.29, 7.24] | -0.72 | no | 4.58 (extrapolation) |
| total_best_k5 | 6.87 | [6.52, 7.27] | -0.73 | no | 4.74 (extrapolation) |

## Jev's effective size (Jev's accuracy 0.775; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| finetune | 208M |
| decision_best | 208M |
