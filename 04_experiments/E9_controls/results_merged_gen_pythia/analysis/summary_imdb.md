# E1 imdb: general vs decision models

Test items: 2000. Floor 0.517 (most frequent label); ceiling 0.970.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | pythia-70m | prompt | 70M | 0.579 |  |
| prompt | pythia-160m | prompt | 162M | 0.676 |  |
| prompt | pythia-410m | prompt | 405M | 0.676 |  |
| prompt | pythia-1b | prompt | 1.01B | 0.753 |  |
| prompt | pythia-1.4b | prompt | 1.41B | 0.716 |  |
| prompt | pythia-2.8b | prompt | 2.78B | 0.834 |  |
| prompt | pythia-6.9b | prompt | 6.86B | 0.916 |  |
| prompt | pythia-12b | prompt | 11.85B | 0.924 |  |
| prompt_k5 | pythia-70m | prompt_k5 | 70M | 0.527 |  |
| prompt_k5 | pythia-160m | prompt_k5 | 162M | 0.526 |  |
| prompt_k5 | pythia-410m | prompt_k5 | 405M | 0.627 |  |
| prompt_k5 | pythia-1b | prompt_k5 | 1.01B | 0.483 |  |
| prompt_k5 | pythia-1.4b | prompt_k5 | 1.41B | 0.675 |  |
| prompt_k5 | pythia-2.8b | prompt_k5 | 2.78B | 0.875 |  |
| prompt_k5 | pythia-6.9b | prompt_k5 | 6.86B | 0.825 |  |
| prompt_k5 | pythia-12b | prompt_k5 | 11.85B | 0.925 |  |
| finetune | pythia-70m | finetune | 70M | 0.883 | 0.881 |
| finetune | pythia-160m | finetune | 162M | 0.906 | 0.911 |
| finetune | pythia-410m | finetune | 405M | 0.921 | 0.937 |
| finetune | pythia-1b | finetune | 1.01B | 0.937 | 0.945 |
| finetune | pythia-1.4b | finetune | 1.41B | 0.936 | 0.951 |
| decision_best | pythia-70m | finetune | 70M | 0.883 | 0.881 |
| decision_best | pythia-160m | finetune | 162M | 0.906 | 0.911 |
| decision_best | pythia-410m | finetune | 405M | 0.921 | 0.937 |
| decision_best | pythia-1b | finetune | 1.01B | 0.937 | 0.945 |
| decision_best | pythia-1.4b | finetune | 1.41B | 0.936 | 0.951 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 70M | 0.883 | 4.76B | 67.7x | yes |
| prompt | finetune | pythia-160m | 162M | 0.906 | 6.14B | 37.8x | yes |
| prompt | finetune | pythia-410m | 405M | 0.921 | 9.65B | 23.8x | yes |
| prompt | finetune | pythia-1b | 1.01B | 0.937 | >11.85B | >11.7x | no |
| prompt | finetune | pythia-1.4b | 1.41B | 0.936 | >11.85B | >8.4x | no |
| prompt | decision_best | pythia-70m | 70M | 0.883 | 4.76B | 67.7x | yes |
| prompt | decision_best | pythia-160m | 162M | 0.906 | 6.14B | 37.8x | yes |
| prompt | decision_best | pythia-410m | 405M | 0.921 | 9.65B | 23.8x | yes |
| prompt | decision_best | pythia-1b | 1.01B | 0.937 | >11.85B | >11.7x | no |
| prompt | decision_best | pythia-1.4b | 1.41B | 0.936 | >11.85B | >8.4x | no |
| prompt_k5 | finetune | pythia-70m | 70M | 0.883 | 8.72B | 123.8x | yes |
| prompt_k5 | finetune | pythia-160m | 162M | 0.906 | 10.29B | 63.4x | yes |
| prompt_k5 | finetune | pythia-410m | 405M | 0.921 | 11.47B | 28.3x | yes |
| prompt_k5 | finetune | pythia-1b | 1.01B | 0.937 | >11.85B | >11.7x | no |
| prompt_k5 | finetune | pythia-1.4b | 1.41B | 0.936 | >11.85B | >8.4x | no |
| prompt_k5 | decision_best | pythia-70m | 70M | 0.883 | 8.72B | 123.8x | yes |
| prompt_k5 | decision_best | pythia-160m | 162M | 0.906 | 10.29B | 63.4x | yes |
| prompt_k5 | decision_best | pythia-410m | 405M | 0.921 | 11.47B | 28.3x | yes |
| prompt_k5 | decision_best | pythia-1b | 1.01B | 0.937 | >11.85B | >11.7x | no |
| prompt_k5 | decision_best | pythia-1.4b | 1.41B | 0.936 | >11.85B | >8.4x | no |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 2.73 | [2.32, 3.31] | -0.56 | no | 1.64 (extrapolation) |
| total_k5 | 3.11 | [2.70, 3.70] | -0.83 | no | 1.64 (extrapolation) |
| total_best | 2.73 | [2.32, 3.31] | -0.56 | no | 1.64 (extrapolation) |
| total_best_k5 | 3.11 | [2.70, 3.70] | -0.83 | no | 1.64 (extrapolation) |

## Jev's effective size (Jev's accuracy 0.965; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| finetune | >1.41B |
| decision_best | >1.41B |
