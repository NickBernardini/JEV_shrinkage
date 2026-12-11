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
| probe_full | pythia-70m | probe_full | 45M | 0.597 | 0.595 |
| probe_full | pythia-160m | probe_full | 124M | 0.588 | 0.580 |
| probe_full | pythia-410m | probe_full | 354M | 0.630 | 0.644 |
| probe_full | pythia-1b | probe_full | 909M | 0.641 | 0.632 |
| probe_full | pythia-1.4b | probe_full | 1.31B | 0.648 | 0.637 |
| probe_full | pythia-2.8b | probe_full | 2.65B | 0.654 | 0.630 |
| probe_full | pythia-6.9b | probe_full | 6.65B | 0.656 | 0.632 |
| probe_full | pythia-12b | probe_full | 11.59B | 0.671 | 0.658 |
| probe_best | pythia-70m | probe_L6 | 45M | 0.597 | 0.595 |
| probe_best | pythia-160m | probe_L6 | 81M | 0.596 | 0.618 |
| probe_best | pythia-410m | probe_L24 | 354M | 0.630 | 0.644 |
| probe_best | pythia-1.4b | probe_L12 | 707M | 0.644 | 0.667 |
| probe_best | pythia-1b | probe_L12 | 707M | 0.646 | 0.644 |
| probe_best | pythia-2.8b | probe_L16 | 1.39B | 0.668 | 0.652 |
| probe_best | pythia-12b | probe_L9 | 3.09B | 0.654 | 0.670 |
| probe_best | pythia-6.9b | probe_L16 | 3.43B | 0.662 | 0.641 |
| finetune | pythia-70m | finetune | 45M | 0.598 | 0.576 |
| finetune | pythia-160m | finetune | 124M | 0.638 | 0.623 |
| finetune | pythia-410m | finetune | 354M | 0.690 | 0.663 |
| finetune | pythia-1b | finetune | 909M | 0.643 | 0.622 |
| finetune | pythia-1.4b | finetune | 1.31B | 0.693 | 0.670 |
| decision_best | pythia-70m | probe_L6 | 45M | 0.597 | 0.595 |
| decision_best | pythia-160m | finetune | 124M | 0.638 | 0.623 |
| decision_best | pythia-410m | finetune | 354M | 0.690 | 0.663 |
| decision_best | pythia-1b | probe_L12 | 707M | 0.646 | 0.644 |
| decision_best | pythia-1.4b | finetune | 1.31B | 0.693 | 0.670 |
| decision_best | pythia-2.8b | probe_L16 | 1.39B | 0.668 | 0.652 |
| decision_best | pythia-12b | probe_L9 | 3.09B | 0.654 | 0.670 |
| decision_best | pythia-6.9b | probe_L16 | 3.43B | 0.662 | 0.641 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 45M | 0.598 | >11.85B | >265.2x | yes |
| prompt | finetune | pythia-160m | 124M | 0.638 | >11.85B | >95.8x | yes |
| prompt | finetune | pythia-410m | 354M | 0.690 | >11.85B | >33.5x | yes |
| prompt | finetune | pythia-1b | 909M | 0.643 | >11.85B | >13.0x | yes |
| prompt | finetune | pythia-1.4b | 1.31B | 0.693 | >11.85B | >9.0x | yes |
| prompt | probe_best | pythia-70m | 45M | 0.597 | >11.85B | >265.2x | yes |
| prompt | probe_best | pythia-160m | 81M | 0.596 | >11.85B | >145.9x | yes |
| prompt | probe_best | pythia-410m | 354M | 0.630 | >11.85B | >33.5x | yes |
| prompt | probe_best | pythia-1.4b | 707M | 0.644 | >11.85B | >16.7x | yes |
| prompt | probe_best | pythia-1b | 707M | 0.646 | >11.85B | >16.7x | yes |
| prompt | probe_best | pythia-2.8b | 1.39B | 0.668 | >11.85B | >8.5x | yes |
| prompt | probe_best | pythia-12b | 3.09B | 0.654 | >11.85B | >3.8x | yes |
| prompt | probe_best | pythia-6.9b | 3.43B | 0.662 | >11.85B | >3.5x | yes |
| prompt | probe_full | pythia-70m | 45M | 0.597 | >11.85B | >265.2x | yes |
| prompt | probe_full | pythia-160m | 124M | 0.588 | >11.85B | >95.8x | yes |
| prompt | probe_full | pythia-410m | 354M | 0.630 | >11.85B | >33.5x | yes |
| prompt | probe_full | pythia-1b | 909M | 0.641 | >11.85B | >13.0x | yes |
| prompt | probe_full | pythia-1.4b | 1.31B | 0.648 | >11.85B | >9.0x | yes |
| prompt | probe_full | pythia-2.8b | 2.65B | 0.654 | >11.85B | >4.5x | yes |
| prompt | probe_full | pythia-6.9b | 6.65B | 0.656 | >11.85B | >1.8x | yes |
| prompt | probe_full | pythia-12b | 11.59B | 0.671 | >11.85B | >1.0x | yes |
| prompt | decision_best | pythia-70m | 45M | 0.597 | >11.85B | >265.2x | yes |
| prompt | decision_best | pythia-160m | 124M | 0.638 | >11.85B | >95.8x | yes |
| prompt | decision_best | pythia-410m | 354M | 0.690 | >11.85B | >33.5x | yes |
| prompt | decision_best | pythia-1b | 707M | 0.646 | >11.85B | >16.7x | yes |
| prompt | decision_best | pythia-1.4b | 1.31B | 0.693 | >11.85B | >9.0x | yes |
| prompt | decision_best | pythia-2.8b | 1.39B | 0.668 | >11.85B | >8.5x | yes |
| prompt | decision_best | pythia-12b | 3.09B | 0.654 | >11.85B | >3.8x | yes |
| prompt | decision_best | pythia-6.9b | 3.43B | 0.662 | >11.85B | >3.5x | yes |
| prompt_k5 | finetune | pythia-70m | 45M | 0.598 | >11.85B | >265.2x | yes |
| prompt_k5 | finetune | pythia-160m | 124M | 0.638 | >11.85B | >95.8x | yes |
| prompt_k5 | finetune | pythia-410m | 354M | 0.690 | >11.85B | >33.5x | yes |
| prompt_k5 | finetune | pythia-1b | 909M | 0.643 | >11.85B | >13.0x | yes |
| prompt_k5 | finetune | pythia-1.4b | 1.31B | 0.693 | >11.85B | >9.0x | yes |
| prompt_k5 | probe_best | pythia-70m | 45M | 0.597 | >11.85B | >265.2x | yes |
| prompt_k5 | probe_best | pythia-160m | 81M | 0.596 | >11.85B | >145.9x | yes |
| prompt_k5 | probe_best | pythia-410m | 354M | 0.630 | >11.85B | >33.5x | yes |
| prompt_k5 | probe_best | pythia-1.4b | 707M | 0.644 | >11.85B | >16.7x | yes |
| prompt_k5 | probe_best | pythia-1b | 707M | 0.646 | >11.85B | >16.7x | yes |
| prompt_k5 | probe_best | pythia-2.8b | 1.39B | 0.668 | >11.85B | >8.5x | yes |
| prompt_k5 | probe_best | pythia-12b | 3.09B | 0.654 | >11.85B | >3.8x | yes |
| prompt_k5 | probe_best | pythia-6.9b | 3.43B | 0.662 | >11.85B | >3.5x | yes |
| prompt_k5 | probe_full | pythia-70m | 45M | 0.597 | >11.85B | >265.2x | yes |
| prompt_k5 | probe_full | pythia-160m | 124M | 0.588 | >11.85B | >95.8x | yes |
| prompt_k5 | probe_full | pythia-410m | 354M | 0.630 | >11.85B | >33.5x | yes |
| prompt_k5 | probe_full | pythia-1b | 909M | 0.641 | >11.85B | >13.0x | yes |
| prompt_k5 | probe_full | pythia-1.4b | 1.31B | 0.648 | >11.85B | >9.0x | yes |
| prompt_k5 | probe_full | pythia-2.8b | 2.65B | 0.654 | >11.85B | >4.5x | yes |
| prompt_k5 | probe_full | pythia-6.9b | 6.65B | 0.656 | >11.85B | >1.8x | yes |
| prompt_k5 | probe_full | pythia-12b | 11.59B | 0.671 | >11.85B | >1.0x | yes |
| prompt_k5 | decision_best | pythia-70m | 45M | 0.597 | >11.85B | >265.2x | yes |
| prompt_k5 | decision_best | pythia-160m | 124M | 0.638 | >11.85B | >95.8x | yes |
| prompt_k5 | decision_best | pythia-410m | 354M | 0.690 | >11.85B | >33.5x | yes |
| prompt_k5 | decision_best | pythia-1b | 707M | 0.646 | >11.85B | >16.7x | yes |
| prompt_k5 | decision_best | pythia-1.4b | 1.31B | 0.693 | >11.85B | >9.0x | yes |
| prompt_k5 | decision_best | pythia-2.8b | 1.39B | 0.668 | >11.85B | >8.5x | yes |
| prompt_k5 | decision_best | pythia-12b | 3.09B | 0.654 | >11.85B | >3.8x | yes |
| prompt_k5 | decision_best | pythia-6.9b | 3.43B | 0.662 | >11.85B | >3.5x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 6.32 | [6.03, 6.62] | -1.67 | no | 4.74 (extrapolation) |
| infer | 5.30 | [4.86, 5.68] | -2.51 | no | 4.75 (extrapolation) |
| adapt | 1.02 | [0.78, 1.28] | 0.83 | no | 0.00 |
| prefix | 5.63 | [5.26, 5.96] | -2.18 | no | 4.74 (extrapolation) |
| total_k5 | 5.99 | [5.71, 6.24] | -1.65 | no | 4.41 (extrapolation) |
| prefix_k5 | 5.30 | [4.92, 5.62] | -2.16 | no | 4.41 (extrapolation) |
| total_best | 6.10 | [5.65, 6.55] | -3.03 | no | 4.74 (extrapolation) |
| total_best_k5 | 5.77 | [5.34, 6.22] | -3.01 | no | 4.41 (extrapolation) |
| head (by subtraction) | 0.01 | | | |

## Jev's effective size (Jev's accuracy 0.727; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| probe_full | >11.59B |
| probe_best | >3.43B |
| finetune | >1.31B |
| decision_best | >3.43B |
