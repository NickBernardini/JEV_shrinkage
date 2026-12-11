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
| probe_full | pythia-70m | probe_full | 45M | 0.369 | 0.340 |
| probe_full | pythia-160m | probe_full | 124M | 0.333 | 0.345 |
| probe_full | pythia-410m | probe_full | 354M | 0.353 | 0.366 |
| probe_full | pythia-1b | probe_full | 909M | 0.371 | 0.366 |
| probe_full | pythia-1.4b | probe_full | 1.31B | 0.376 | 0.365 |
| probe_full | pythia-2.8b | probe_full | 2.65B | 0.389 | 0.356 |
| probe_full | pythia-6.9b | probe_full | 6.65B | 0.381 | 0.359 |
| probe_full | pythia-12b | probe_full | 11.59B | 0.373 | 0.376 |
| probe_best | pythia-70m | probe_L3 | 35M | 0.368 | 0.363 |
| probe_best | pythia-160m | probe_L9 | 102M | 0.341 | 0.373 |
| probe_best | pythia-410m | probe_L18 | 278M | 0.361 | 0.373 |
| probe_best | pythia-1b | probe_L8 | 506M | 0.369 | 0.381 |
| probe_best | pythia-1.4b | probe_L12 | 707M | 0.371 | 0.377 |
| probe_best | pythia-2.8b | probe_L8 | 758M | 0.380 | 0.381 |
| probe_best | pythia-6.9b | probe_L24 | 5.04B | 0.389 | 0.403 |
| probe_best | pythia-12b | probe_L18 | 5.92B | 0.429 | 0.423 |
| finetune | pythia-70m | finetune | 45M | 0.364 | 0.355 |
| finetune | pythia-160m | finetune | 124M | 0.362 | 0.365 |
| finetune | pythia-410m | finetune | 354M | 0.406 | 0.388 |
| finetune | pythia-1b | finetune | 909M | 0.407 | 0.404 |
| finetune | pythia-1.4b | finetune | 1.31B | 0.421 | 0.410 |
| decision_best | pythia-70m | probe_L3 | 35M | 0.368 | 0.363 |
| decision_best | pythia-160m | probe_L9 | 102M | 0.341 | 0.373 |
| decision_best | pythia-410m | finetune | 354M | 0.406 | 0.388 |
| decision_best | pythia-2.8b | probe_L8 | 758M | 0.380 | 0.381 |
| decision_best | pythia-1b | finetune | 909M | 0.407 | 0.404 |
| decision_best | pythia-1.4b | finetune | 1.31B | 0.421 | 0.410 |
| decision_best | pythia-6.9b | probe_L24 | 5.04B | 0.389 | 0.403 |
| decision_best | pythia-12b | probe_L18 | 5.92B | 0.429 | 0.423 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 45M | 0.364 | >11.85B | >265.2x | no |
| prompt | finetune | pythia-160m | 124M | 0.362 | >11.85B | >95.8x | no |
| prompt | finetune | pythia-410m | 354M | 0.406 | >11.85B | >33.5x | yes |
| prompt | finetune | pythia-1b | 909M | 0.407 | >11.85B | >13.0x | yes |
| prompt | finetune | pythia-1.4b | 1.31B | 0.421 | >11.85B | >9.0x | yes |
| prompt | probe_best | pythia-70m | 35M | 0.368 | >11.85B | >336.4x | no |
| prompt | probe_best | pythia-160m | 102M | 0.341 | >11.85B | >115.7x | no |
| prompt | probe_best | pythia-410m | 278M | 0.361 | >11.85B | >42.6x | no |
| prompt | probe_best | pythia-1b | 506M | 0.369 | >11.85B | >23.4x | no |
| prompt | probe_best | pythia-1.4b | 707M | 0.371 | >11.85B | >16.7x | no |
| prompt | probe_best | pythia-2.8b | 758M | 0.380 | >11.85B | >15.6x | no |
| prompt | probe_best | pythia-6.9b | 5.04B | 0.389 | >11.85B | >2.4x | no |
| prompt | probe_best | pythia-12b | 5.92B | 0.429 | >11.85B | >2.0x | yes |
| prompt | probe_full | pythia-70m | 45M | 0.369 | >11.85B | >265.2x | no |
| prompt | probe_full | pythia-160m | 124M | 0.333 | <70M | <0.6x | no |
| prompt | probe_full | pythia-410m | 354M | 0.353 | >11.85B | >33.5x | no |
| prompt | probe_full | pythia-1b | 909M | 0.371 | >11.85B | >13.0x | no |
| prompt | probe_full | pythia-1.4b | 1.31B | 0.376 | >11.85B | >9.0x | no |
| prompt | probe_full | pythia-2.8b | 2.65B | 0.389 | >11.85B | >4.5x | no |
| prompt | probe_full | pythia-6.9b | 6.65B | 0.381 | >11.85B | >1.8x | no |
| prompt | probe_full | pythia-12b | 11.59B | 0.373 | >11.85B | >1.0x | no |
| prompt | decision_best | pythia-70m | 35M | 0.368 | >11.85B | >336.4x | no |
| prompt | decision_best | pythia-160m | 102M | 0.341 | >11.85B | >115.7x | no |
| prompt | decision_best | pythia-410m | 354M | 0.406 | >11.85B | >33.5x | yes |
| prompt | decision_best | pythia-2.8b | 758M | 0.380 | >11.85B | >15.6x | no |
| prompt | decision_best | pythia-1b | 909M | 0.407 | >11.85B | >13.0x | yes |
| prompt | decision_best | pythia-1.4b | 1.31B | 0.421 | >11.85B | >9.0x | yes |
| prompt | decision_best | pythia-6.9b | 5.04B | 0.389 | >11.85B | >2.4x | no |
| prompt | decision_best | pythia-12b | 5.92B | 0.429 | >11.85B | >2.0x | yes |
| prompt_k5 | finetune | pythia-70m | 45M | 0.364 | >11.85B | >265.2x | no |
| prompt_k5 | finetune | pythia-160m | 124M | 0.362 | >11.85B | >95.8x | no |
| prompt_k5 | finetune | pythia-410m | 354M | 0.406 | >11.85B | >33.5x | yes |
| prompt_k5 | finetune | pythia-1b | 909M | 0.407 | >11.85B | >13.0x | yes |
| prompt_k5 | finetune | pythia-1.4b | 1.31B | 0.421 | >11.85B | >9.0x | yes |
| prompt_k5 | probe_best | pythia-70m | 35M | 0.368 | >11.85B | >336.4x | no |
| prompt_k5 | probe_best | pythia-160m | 102M | 0.341 | >11.85B | >115.7x | no |
| prompt_k5 | probe_best | pythia-410m | 278M | 0.361 | >11.85B | >42.6x | no |
| prompt_k5 | probe_best | pythia-1b | 506M | 0.369 | >11.85B | >23.4x | no |
| prompt_k5 | probe_best | pythia-1.4b | 707M | 0.371 | >11.85B | >16.7x | no |
| prompt_k5 | probe_best | pythia-2.8b | 758M | 0.380 | >11.85B | >15.6x | no |
| prompt_k5 | probe_best | pythia-6.9b | 5.04B | 0.389 | >11.85B | >2.4x | yes |
| prompt_k5 | probe_best | pythia-12b | 5.92B | 0.429 | >11.85B | >2.0x | yes |
| prompt_k5 | probe_full | pythia-70m | 45M | 0.369 | >11.85B | >265.2x | no |
| prompt_k5 | probe_full | pythia-160m | 124M | 0.333 | >11.85B | >95.8x | no |
| prompt_k5 | probe_full | pythia-410m | 354M | 0.353 | >11.85B | >33.5x | no |
| prompt_k5 | probe_full | pythia-1b | 909M | 0.371 | >11.85B | >13.0x | no |
| prompt_k5 | probe_full | pythia-1.4b | 1.31B | 0.376 | >11.85B | >9.0x | no |
| prompt_k5 | probe_full | pythia-2.8b | 2.65B | 0.389 | >11.85B | >4.5x | yes |
| prompt_k5 | probe_full | pythia-6.9b | 6.65B | 0.381 | >11.85B | >1.8x | no |
| prompt_k5 | probe_full | pythia-12b | 11.59B | 0.373 | >11.85B | >1.0x | no |
| prompt_k5 | decision_best | pythia-70m | 35M | 0.368 | >11.85B | >336.4x | no |
| prompt_k5 | decision_best | pythia-160m | 102M | 0.341 | >11.85B | >115.7x | no |
| prompt_k5 | decision_best | pythia-410m | 354M | 0.406 | >11.85B | >33.5x | yes |
| prompt_k5 | decision_best | pythia-2.8b | 758M | 0.380 | >11.85B | >15.6x | no |
| prompt_k5 | decision_best | pythia-1b | 909M | 0.407 | >11.85B | >13.0x | yes |
| prompt_k5 | decision_best | pythia-1.4b | 1.31B | 0.421 | >11.85B | >9.0x | yes |
| prompt_k5 | decision_best | pythia-6.9b | 5.04B | 0.389 | >11.85B | >2.4x | yes |
| prompt_k5 | decision_best | pythia-12b | 5.92B | 0.429 | >11.85B | >2.0x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 4.60 | [3.53, 4.99] | -0.82 | yes (read as a bound) | 4.92 (extrapolation) |
| infer | 1.32 | [-0.29, 2.73] | -1.51 | yes (read as a bound) | 4.93 (extrapolation) |
| adapt | 3.28 | [1.67, 4.75] | 0.70 | no | 3.61 (extrapolation) |
| prefix | 3.84 | [2.49, 4.36] | -0.79 | yes (read as a bound) | 4.92 (extrapolation) |
| total_k5 | 4.60 | [3.19, 4.98] | -0.82 | yes (read as a bound) | 4.93 (extrapolation) |
| prefix_k5 | 3.84 | [2.32, 4.36] | -0.79 | yes (read as a bound) | 4.93 (extrapolation) |
| total_best | 2.81 | [1.08, 3.48] | -1.52 | yes (read as a bound) | 4.92 (extrapolation) |
| total_best_k5 | 2.81 | [0.92, 3.45] | -1.52 | yes (read as a bound) | 4.93 (extrapolation) |
| head (by subtraction) | 0.00 | | | |

## Jev's effective size (Jev's accuracy 0.740; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| probe_full | >11.59B |
| probe_best | >5.92B |
| finetune | >1.31B |
| decision_best | >5.92B |
