# E1 anli: general vs decision models

Test items: 2000. Floor 0.347 (most frequent label); ceiling 0.750.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | pythia-70m | prompt | 70M | 0.368 |  |
| prompt | pythia-160m | prompt | 162M | 0.335 |  |
| prompt | pythia-410m | prompt | 405M | 0.364 |  |
| prompt | pythia-1b | prompt | 1.01B | 0.324 |  |
| prompt | pythia-1.4b | prompt | 1.41B | 0.330 |  |
| prompt | pythia-2.8b | prompt | 2.78B | 0.313 |  |
| prompt | pythia-6.9b | prompt | 6.86B | 0.317 |  |
| prompt | pythia-12b | prompt | 11.85B | 0.319 |  |
| prompt_k5 | pythia-70m | prompt_k5 | 70M | 0.345 |  |
| prompt_k5 | pythia-160m | prompt_k5 | 162M | 0.327 |  |
| prompt_k5 | pythia-410m | prompt_k5 | 405M | 0.311 |  |
| prompt_k5 | pythia-1b | prompt_k5 | 1.01B | 0.314 |  |
| prompt_k5 | pythia-1.4b | prompt_k5 | 1.41B | 0.336 |  |
| prompt_k5 | pythia-2.8b | prompt_k5 | 2.78B | 0.311 |  |
| prompt_k5 | pythia-6.9b | prompt_k5 | 6.86B | 0.343 |  |
| prompt_k5 | pythia-12b | prompt_k5 | 11.85B | 0.311 |  |
| finetune | pythia-70m | finetune | 70M | 0.366 | 0.359 |
| finetune | pythia-160m | finetune | 162M | 0.416 | 0.392 |
| finetune | pythia-410m | finetune | 405M | 0.422 | 0.411 |
| finetune | pythia-1b | finetune | 1.01B | 0.426 | 0.406 |
| finetune | pythia-1.4b | finetune | 1.41B | 0.438 | 0.411 |
| decision_best | pythia-70m | finetune | 70M | 0.366 | 0.359 |
| decision_best | pythia-160m | finetune | 162M | 0.416 | 0.392 |
| decision_best | pythia-410m | finetune | 405M | 0.422 | 0.411 |
| decision_best | pythia-1b | finetune | 1.01B | 0.426 | 0.406 |
| decision_best | pythia-1.4b | finetune | 1.41B | 0.438 | 0.411 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 70M | 0.366 | >11.85B | >168.2x | no |
| prompt | finetune | pythia-160m | 162M | 0.416 | >11.85B | >73.0x | yes |
| prompt | finetune | pythia-410m | 405M | 0.422 | >11.85B | >29.2x | yes |
| prompt | finetune | pythia-1b | 1.01B | 0.426 | >11.85B | >11.7x | yes |
| prompt | finetune | pythia-1.4b | 1.41B | 0.438 | >11.85B | >8.4x | yes |
| prompt | decision_best | pythia-70m | 70M | 0.366 | >11.85B | >168.2x | no |
| prompt | decision_best | pythia-160m | 162M | 0.416 | >11.85B | >73.0x | yes |
| prompt | decision_best | pythia-410m | 405M | 0.422 | >11.85B | >29.2x | yes |
| prompt | decision_best | pythia-1b | 1.01B | 0.426 | >11.85B | >11.7x | yes |
| prompt | decision_best | pythia-1.4b | 1.41B | 0.438 | >11.85B | >8.4x | yes |
| prompt_k5 | finetune | pythia-70m | 70M | 0.366 | >11.85B | >168.2x | no |
| prompt_k5 | finetune | pythia-160m | 162M | 0.416 | >11.85B | >73.0x | yes |
| prompt_k5 | finetune | pythia-410m | 405M | 0.422 | >11.85B | >29.2x | yes |
| prompt_k5 | finetune | pythia-1b | 1.01B | 0.426 | >11.85B | >11.7x | yes |
| prompt_k5 | finetune | pythia-1.4b | 1.41B | 0.438 | >11.85B | >8.4x | yes |
| prompt_k5 | decision_best | pythia-70m | 70M | 0.366 | >11.85B | >168.2x | no |
| prompt_k5 | decision_best | pythia-160m | 162M | 0.416 | >11.85B | >73.0x | yes |
| prompt_k5 | decision_best | pythia-410m | 405M | 0.422 | >11.85B | >29.2x | yes |
| prompt_k5 | decision_best | pythia-1b | 1.01B | 0.426 | >11.85B | >11.7x | yes |
| prompt_k5 | decision_best | pythia-1.4b | 1.41B | 0.438 | >11.85B | >8.4x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 4.31 | [3.05, 4.75] | -1.22 | yes (read as a bound) | 4.92 (extrapolation) |
| total_k5 | 4.31 | [2.67, 4.69] | -1.22 | yes (read as a bound) | 4.93 (extrapolation) |
| total_best | 4.31 | [3.05, 4.75] | -1.22 | yes (read as a bound) | 4.92 (extrapolation) |
| total_best_k5 | 4.31 | [2.67, 4.69] | -1.22 | yes (read as a bound) | 4.93 (extrapolation) |

## Jev's effective size (Jev's accuracy 0.740; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| finetune | >1.41B |
| decision_best | >1.41B |
