# E1 boolq_closed: general vs decision models

Test items: 2000. Floor 0.622 (most frequent label); ceiling 0.648.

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
| probe_full | pythia-70m | probe_full | 45M | 0.625 | 0.621 |
| probe_full | pythia-160m | probe_full | 124M | 0.615 | 0.615 |
| probe_full | pythia-410m | probe_full | 354M | 0.635 | 0.606 |
| probe_full | pythia-1b | probe_full | 909M | 0.619 | 0.611 |
| probe_full | pythia-1.4b | probe_full | 1.31B | 0.613 | 0.637 |
| probe_full | pythia-2.8b | probe_full | 2.65B | 0.610 | 0.607 |
| probe_full | pythia-6.9b | probe_full | 6.65B | 0.621 | 0.594 |
| probe_full | pythia-12b | probe_full | 11.59B | 0.630 | 0.607 |
| probe_best | pythia-70m | probe_L4 | 38M | 0.603 | 0.627 |
| probe_best | pythia-160m | probe_L3 | 60M | 0.625 | 0.625 |
| probe_best | pythia-410m | probe_L6 | 127M | 0.632 | 0.616 |
| probe_best | pythia-1b | probe_L8 | 506M | 0.625 | 0.619 |
| probe_best | pythia-1.4b | probe_L24 | 1.31B | 0.613 | 0.637 |
| probe_best | pythia-2.8b | probe_L24 | 2.02B | 0.608 | 0.617 |
| probe_best | pythia-6.9b | probe_L16 | 3.43B | 0.617 | 0.611 |
| probe_best | pythia-12b | probe_L27 | 8.75B | 0.621 | 0.613 |
| finetune | pythia-70m | finetune | 45M | 0.635 | 0.653 |
| finetune | pythia-160m | finetune | 124M | 0.617 | 0.624 |
| finetune | pythia-410m | finetune | 354M | 0.643 | 0.609 |
| finetune | pythia-1b | finetune | 909M | 0.623 | 0.631 |
| finetune | pythia-1.4b | finetune | 1.31B | 0.634 | 0.616 |
| decision_best | pythia-70m | finetune | 45M | 0.635 | 0.653 |
| decision_best | pythia-160m | probe_L3 | 60M | 0.625 | 0.625 |
| decision_best | pythia-410m | probe_L6 | 127M | 0.632 | 0.616 |
| decision_best | pythia-1b | finetune | 909M | 0.623 | 0.631 |
| decision_best | pythia-1.4b | probe_L24 | 1.31B | 0.613 | 0.637 |
| decision_best | pythia-2.8b | probe_L24 | 2.02B | 0.608 | 0.617 |
| decision_best | pythia-6.9b | probe_L16 | 3.43B | 0.617 | 0.611 |
| decision_best | pythia-12b | probe_L27 | 8.75B | 0.621 | 0.613 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 45M | 0.635 | >11.85B | >265.2x | no |
| prompt | finetune | pythia-160m | 124M | 0.617 | 6.51B | 52.6x | no |
| prompt | finetune | pythia-410m | 354M | 0.643 | >11.85B | >33.5x | no |
| prompt | finetune | pythia-1b | 909M | 0.623 | >11.85B | >13.0x | no |
| prompt | finetune | pythia-1.4b | 1.31B | 0.634 | >11.85B | >9.0x | no |
| prompt | probe_best | pythia-70m | 38M | 0.603 | 4.00B | 104.2x | no |
| prompt | probe_best | pythia-160m | 60M | 0.625 | >11.85B | >197.8x | no |
| prompt | probe_best | pythia-410m | 127M | 0.632 | >11.85B | >93.2x | no |
| prompt | probe_best | pythia-1b | 506M | 0.625 | >11.85B | >23.4x | no |
| prompt | probe_best | pythia-1.4b | 1.31B | 0.613 | 5.66B | 4.3x | no |
| prompt | probe_best | pythia-2.8b | 2.02B | 0.608 | 4.84B | 2.4x | no |
| prompt | probe_best | pythia-6.9b | 3.43B | 0.617 | 6.51B | 1.9x | no |
| prompt | probe_best | pythia-12b | 8.75B | 0.621 | 10.81B | 1.2x | no |
| prompt | probe_full | pythia-70m | 45M | 0.625 | >11.85B | >265.2x | no |
| prompt | probe_full | pythia-160m | 124M | 0.615 | 6.18B | 49.9x | no |
| prompt | probe_full | pythia-410m | 354M | 0.635 | >11.85B | >33.5x | no |
| prompt | probe_full | pythia-1b | 909M | 0.619 | 8.23B | 9.1x | no |
| prompt | probe_full | pythia-1.4b | 1.31B | 0.613 | 5.66B | 4.3x | no |
| prompt | probe_full | pythia-2.8b | 2.65B | 0.610 | 5.19B | 2.0x | no |
| prompt | probe_full | pythia-6.9b | 6.65B | 0.621 | 10.81B | 1.6x | no |
| prompt | probe_full | pythia-12b | 11.59B | 0.630 | >11.85B | >1.0x | no |
| prompt | decision_best | pythia-70m | 45M | 0.635 | >11.85B | >265.2x | no |
| prompt | decision_best | pythia-160m | 60M | 0.625 | >11.85B | >197.8x | no |
| prompt | decision_best | pythia-410m | 127M | 0.632 | >11.85B | >93.2x | no |
| prompt | decision_best | pythia-1b | 909M | 0.623 | >11.85B | >13.0x | no |
| prompt | decision_best | pythia-1.4b | 1.31B | 0.613 | 5.66B | 4.3x | no |
| prompt | decision_best | pythia-2.8b | 2.02B | 0.608 | 4.84B | 2.4x | no |
| prompt | decision_best | pythia-6.9b | 3.43B | 0.617 | 6.51B | 1.9x | no |
| prompt | decision_best | pythia-12b | 8.75B | 0.621 | 10.81B | 1.2x | no |
| prompt_k5 | finetune | pythia-70m | 45M | 0.635 | >11.85B | >265.2x | no |
| prompt_k5 | finetune | pythia-160m | 124M | 0.617 | >11.85B | >95.8x | no |
| prompt_k5 | finetune | pythia-410m | 354M | 0.643 | >11.85B | >33.5x | no |
| prompt_k5 | finetune | pythia-1b | 909M | 0.623 | >11.85B | >13.0x | no |
| prompt_k5 | finetune | pythia-1.4b | 1.31B | 0.634 | >11.85B | >9.0x | no |
| prompt_k5 | probe_best | pythia-70m | 38M | 0.603 | >11.85B | >308.8x | no |
| prompt_k5 | probe_best | pythia-160m | 60M | 0.625 | >11.85B | >197.8x | no |
| prompt_k5 | probe_best | pythia-410m | 127M | 0.632 | >11.85B | >93.2x | no |
| prompt_k5 | probe_best | pythia-1b | 506M | 0.625 | >11.85B | >23.4x | no |
| prompt_k5 | probe_best | pythia-1.4b | 1.31B | 0.613 | >11.85B | >9.0x | no |
| prompt_k5 | probe_best | pythia-2.8b | 2.02B | 0.608 | >11.85B | >5.9x | no |
| prompt_k5 | probe_best | pythia-6.9b | 3.43B | 0.617 | >11.85B | >3.5x | no |
| prompt_k5 | probe_best | pythia-12b | 8.75B | 0.621 | >11.85B | >1.4x | no |
| prompt_k5 | probe_full | pythia-70m | 45M | 0.625 | >11.85B | >265.2x | no |
| prompt_k5 | probe_full | pythia-160m | 124M | 0.615 | >11.85B | >95.8x | no |
| prompt_k5 | probe_full | pythia-410m | 354M | 0.635 | >11.85B | >33.5x | no |
| prompt_k5 | probe_full | pythia-1b | 909M | 0.619 | >11.85B | >13.0x | no |
| prompt_k5 | probe_full | pythia-1.4b | 1.31B | 0.613 | >11.85B | >9.0x | no |
| prompt_k5 | probe_full | pythia-2.8b | 2.65B | 0.610 | >11.85B | >4.5x | no |
| prompt_k5 | probe_full | pythia-6.9b | 6.65B | 0.621 | >11.85B | >1.8x | no |
| prompt_k5 | probe_full | pythia-12b | 11.59B | 0.630 | >11.85B | >1.0x | no |
| prompt_k5 | decision_best | pythia-70m | 45M | 0.635 | >11.85B | >265.2x | no |
| prompt_k5 | decision_best | pythia-160m | 60M | 0.625 | >11.85B | >197.8x | no |
| prompt_k5 | decision_best | pythia-410m | 127M | 0.632 | >11.85B | >93.2x | no |
| prompt_k5 | decision_best | pythia-1b | 909M | 0.623 | >11.85B | >13.0x | no |
| prompt_k5 | decision_best | pythia-1.4b | 1.31B | 0.613 | >11.85B | >9.0x | no |
| prompt_k5 | decision_best | pythia-2.8b | 2.02B | 0.608 | >11.85B | >5.9x | no |
| prompt_k5 | decision_best | pythia-6.9b | 3.43B | 0.617 | >11.85B | >3.5x | no |
| prompt_k5 | decision_best | pythia-12b | 8.75B | 0.621 | >11.85B | >1.4x | no |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 0.00 | [-2.85, 8.42] | -9.75 | yes (read as a bound) | 5.87 (extrapolation) |
| infer | 4.90 | [-4.94, 5.09] | 0.00 | yes (read as a bound) | 4.93 (extrapolation) |
| adapt | -4.89 | [-4.90, 10.00] | -9.75 | yes (read as a bound) | 5.87 (extrapolation) |
| prefix | 0.01 | [-4.98, 5.01] | -0.00 | yes (read as a bound) | 5.04 (extrapolation) |
| total_k5 | -1.10 | [-1.09, 9.00] | -9.68 | yes (read as a bound) | 5.87 (extrapolation) |
| prefix_k5 | -1.09 | [-1.09, 4.05] | 0.06 | no | 5.04 (extrapolation) |
| total_best | 0.15 | [-4.93, 4.94] | -0.04 | yes (read as a bound) | 4.92 (extrapolation) |
| total_best_k5 | -0.96 | [-1.11, 4.04] | 0.02 | no | 4.91 (extrapolation) |
| head (by subtraction) | 0.00 | | | |
