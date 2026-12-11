# E1 mmlu: general vs decision models

Test items: 2000. Floor 0.267 (most frequent label); ceiling 0.920.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | pythia-70m | prompt | 70M | 0.233 |  |
| prompt | pythia-160m | prompt | 162M | 0.235 |  |
| prompt | pythia-410m | prompt | 405M | 0.241 |  |
| prompt | pythia-1b | prompt | 1.01B | 0.238 |  |
| prompt | pythia-1.4b | prompt | 1.41B | 0.261 |  |
| prompt | pythia-2.8b | prompt | 2.78B | 0.267 |  |
| prompt | pythia-6.9b | prompt | 6.86B | 0.244 |  |
| prompt | pythia-12b | prompt | 11.85B | 0.253 |  |
| prompt_k5 | pythia-70m | prompt_k5 | 70M | 0.245 |  |
| prompt_k5 | pythia-160m | prompt_k5 | 162M | 0.241 |  |
| prompt_k5 | pythia-410m | prompt_k5 | 405M | 0.251 |  |
| prompt_k5 | pythia-1b | prompt_k5 | 1.01B | 0.247 |  |
| prompt_k5 | pythia-1.4b | prompt_k5 | 1.41B | 0.260 |  |
| prompt_k5 | pythia-2.8b | prompt_k5 | 2.78B | 0.274 |  |
| prompt_k5 | pythia-6.9b | prompt_k5 | 6.86B | 0.256 |  |
| prompt_k5 | pythia-12b | prompt_k5 | 11.85B | 0.262 |  |
| finetune | pythia-70m | finetune | 70M | 0.254 | 0.258 |
| finetune | pythia-160m | finetune | 162M | 0.269 | 0.263 |
| finetune | pythia-410m | finetune | 405M | 0.300 | 0.296 |
| finetune | pythia-1b | finetune | 1.01B | 0.357 | 0.326 |
| finetune | pythia-1.4b | finetune | 1.41B | 0.355 | 0.359 |
| decision_best | pythia-70m | finetune | 70M | 0.254 | 0.258 |
| decision_best | pythia-160m | finetune | 162M | 0.269 | 0.263 |
| decision_best | pythia-410m | finetune | 405M | 0.300 | 0.296 |
| decision_best | pythia-1b | finetune | 1.01B | 0.357 | 0.326 |
| decision_best | pythia-1.4b | finetune | 1.41B | 0.355 | 0.359 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 70M | 0.254 | 1.34B | 19.0x | no |
| prompt | finetune | pythia-160m | 162M | 0.269 | >11.85B | >73.0x | no |
| prompt | finetune | pythia-410m | 405M | 0.300 | >11.85B | >29.2x | no |
| prompt | finetune | pythia-1b | 1.01B | 0.357 | >11.85B | >11.7x | yes |
| prompt | finetune | pythia-1.4b | 1.41B | 0.355 | >11.85B | >8.4x | yes |
| prompt | decision_best | pythia-70m | 70M | 0.254 | 1.34B | 19.0x | no |
| prompt | decision_best | pythia-160m | 162M | 0.269 | >11.85B | >73.0x | no |
| prompt | decision_best | pythia-410m | 405M | 0.300 | >11.85B | >29.2x | no |
| prompt | decision_best | pythia-1b | 1.01B | 0.357 | >11.85B | >11.7x | yes |
| prompt | decision_best | pythia-1.4b | 1.41B | 0.355 | >11.85B | >8.4x | yes |
| prompt_k5 | finetune | pythia-70m | 70M | 0.254 | 1.17B | 16.6x | no |
| prompt_k5 | finetune | pythia-160m | 162M | 0.269 | >11.85B | >73.0x | no |
| prompt_k5 | finetune | pythia-410m | 405M | 0.300 | >11.85B | >29.2x | no |
| prompt_k5 | finetune | pythia-1b | 1.01B | 0.357 | >11.85B | >11.7x | yes |
| prompt_k5 | finetune | pythia-1.4b | 1.41B | 0.355 | >11.85B | >8.4x | yes |
| prompt_k5 | decision_best | pythia-70m | 70M | 0.254 | 1.17B | 16.6x | no |
| prompt_k5 | decision_best | pythia-160m | 162M | 0.269 | >11.85B | >73.0x | no |
| prompt_k5 | decision_best | pythia-410m | 405M | 0.300 | >11.85B | >29.2x | no |
| prompt_k5 | decision_best | pythia-1b | 1.01B | 0.357 | >11.85B | >11.7x | yes |
| prompt_k5 | decision_best | pythia-1.4b | 1.41B | 0.355 | >11.85B | >8.4x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 4.46 | [2.75, 5.26] | -0.32 | no | 4.22 (extrapolation) |
| total_k5 | 4.48 | [0.38, 5.24] | -0.31 | no | 4.24 (extrapolation) |
| total_best | 4.46 | [2.75, 5.26] | -0.32 | no | 4.22 (extrapolation) |
| total_best_k5 | 4.48 | [0.38, 5.24] | -0.31 | no | 4.24 (extrapolation) |

## Jev's effective size (Jev's accuracy 0.918; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| finetune | >1.41B |
| decision_best | >1.41B |
