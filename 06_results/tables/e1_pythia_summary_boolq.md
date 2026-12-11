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
| probe_full | pythia-70m | probe_full | 45M | 0.617 | 0.629 |
| probe_full | pythia-160m | probe_full | 124M | 0.619 | 0.633 |
| probe_full | pythia-410m | probe_full | 354M | 0.639 | 0.622 |
| probe_full | pythia-1b | probe_full | 909M | 0.651 | 0.632 |
| probe_full | pythia-1.4b | probe_full | 1.31B | 0.662 | 0.669 |
| probe_full | pythia-2.8b | probe_full | 2.65B | 0.688 | 0.686 |
| probe_full | pythia-6.9b | probe_full | 6.65B | 0.678 | 0.661 |
| probe_full | pythia-12b | probe_full | 11.59B | 0.722 | 0.698 |
| probe_best | pythia-70m | probe_L3 | 35M | 0.634 | 0.643 |
| probe_best | pythia-160m | probe_L6 | 81M | 0.647 | 0.649 |
| probe_best | pythia-410m | probe_L6 | 127M | 0.649 | 0.654 |
| probe_best | pythia-1b | probe_L4 | 304M | 0.640 | 0.663 |
| probe_best | pythia-1.4b | probe_L12 | 707M | 0.714 | 0.692 |
| probe_best | pythia-2.8b | probe_L16 | 1.39B | 0.717 | 0.698 |
| probe_best | pythia-6.9b | probe_L16 | 3.43B | 0.707 | 0.726 |
| probe_best | pythia-12b | probe_L18 | 5.92B | 0.752 | 0.743 |
| finetune | pythia-70m | finetune | 45M | 0.643 | 0.643 |
| finetune | pythia-160m | finetune | 124M | 0.676 | 0.684 |
| finetune | pythia-410m | finetune | 354M | 0.754 | 0.731 |
| finetune | pythia-1b | finetune | 909M | 0.727 | 0.722 |
| finetune | pythia-1.4b | finetune | 1.31B | 0.781 | 0.777 |
| decision_best | pythia-70m | finetune | 45M | 0.643 | 0.643 |
| decision_best | pythia-160m | finetune | 124M | 0.676 | 0.684 |
| decision_best | pythia-410m | finetune | 354M | 0.754 | 0.731 |
| decision_best | pythia-1b | finetune | 909M | 0.727 | 0.722 |
| decision_best | pythia-1.4b | finetune | 1.31B | 0.781 | 0.777 |
| decision_best | pythia-2.8b | probe_L16 | 1.39B | 0.717 | 0.698 |
| decision_best | pythia-6.9b | probe_L16 | 3.43B | 0.707 | 0.726 |
| decision_best | pythia-12b | probe_L18 | 5.92B | 0.752 | 0.743 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 45M | 0.643 | >11.85B | >265.2x | no |
| prompt | finetune | pythia-160m | 124M | 0.676 | >11.85B | >95.8x | yes |
| prompt | finetune | pythia-410m | 354M | 0.754 | >11.85B | >33.5x | yes |
| prompt | finetune | pythia-1b | 909M | 0.727 | >11.85B | >13.0x | yes |
| prompt | finetune | pythia-1.4b | 1.31B | 0.781 | >11.85B | >9.0x | yes |
| prompt | probe_best | pythia-70m | 35M | 0.634 | 9.78B | 277.8x | no |
| prompt | probe_best | pythia-160m | 81M | 0.647 | >11.85B | >146.0x | no |
| prompt | probe_best | pythia-410m | 127M | 0.649 | >11.85B | >93.2x | no |
| prompt | probe_best | pythia-1b | 304M | 0.640 | 11.53B | 37.9x | no |
| prompt | probe_best | pythia-1.4b | 707M | 0.714 | >11.85B | >16.7x | yes |
| prompt | probe_best | pythia-2.8b | 1.39B | 0.717 | >11.85B | >8.5x | yes |
| prompt | probe_best | pythia-6.9b | 3.43B | 0.707 | >11.85B | >3.5x | yes |
| prompt | probe_best | pythia-12b | 5.92B | 0.752 | >11.85B | >2.0x | yes |
| prompt | probe_full | pythia-70m | 45M | 0.617 | 920M | 20.6x | no |
| prompt | probe_full | pythia-160m | 124M | 0.619 | 1.01B | 8.2x | no |
| prompt | probe_full | pythia-410m | 354M | 0.639 | 11.06B | 31.3x | no |
| prompt | probe_full | pythia-1b | 909M | 0.651 | >11.85B | >13.0x | no |
| prompt | probe_full | pythia-1.4b | 1.31B | 0.662 | >11.85B | >9.0x | no |
| prompt | probe_full | pythia-2.8b | 2.65B | 0.688 | >11.85B | >4.5x | yes |
| prompt | probe_full | pythia-6.9b | 6.65B | 0.678 | >11.85B | >1.8x | yes |
| prompt | probe_full | pythia-12b | 11.59B | 0.722 | >11.85B | >1.0x | yes |
| prompt | decision_best | pythia-70m | 45M | 0.643 | >11.85B | >265.2x | no |
| prompt | decision_best | pythia-160m | 124M | 0.676 | >11.85B | >95.8x | yes |
| prompt | decision_best | pythia-410m | 354M | 0.754 | >11.85B | >33.5x | yes |
| prompt | decision_best | pythia-1b | 909M | 0.727 | >11.85B | >13.0x | yes |
| prompt | decision_best | pythia-1.4b | 1.31B | 0.781 | >11.85B | >9.0x | yes |
| prompt | decision_best | pythia-2.8b | 1.39B | 0.717 | >11.85B | >8.5x | yes |
| prompt | decision_best | pythia-6.9b | 3.43B | 0.707 | >11.85B | >3.5x | yes |
| prompt | decision_best | pythia-12b | 5.92B | 0.752 | >11.85B | >2.0x | yes |
| prompt_k5 | finetune | pythia-70m | 45M | 0.643 | 8.87B | 198.6x | no |
| prompt_k5 | finetune | pythia-160m | 124M | 0.676 | >11.85B | >95.8x | no |
| prompt_k5 | finetune | pythia-410m | 354M | 0.754 | >11.85B | >33.5x | yes |
| prompt_k5 | finetune | pythia-1b | 909M | 0.727 | >11.85B | >13.0x | yes |
| prompt_k5 | finetune | pythia-1.4b | 1.31B | 0.781 | >11.85B | >9.0x | yes |
| prompt_k5 | probe_best | pythia-70m | 35M | 0.634 | 7.77B | 220.6x | no |
| prompt_k5 | probe_best | pythia-160m | 81M | 0.647 | 9.45B | 116.4x | no |
| prompt_k5 | probe_best | pythia-410m | 127M | 0.649 | 9.82B | 77.3x | no |
| prompt_k5 | probe_best | pythia-1b | 304M | 0.640 | 8.53B | 28.0x | no |
| prompt_k5 | probe_best | pythia-1.4b | 707M | 0.714 | >11.85B | >16.7x | yes |
| prompt_k5 | probe_best | pythia-2.8b | 1.39B | 0.717 | >11.85B | >8.5x | yes |
| prompt_k5 | probe_best | pythia-6.9b | 3.43B | 0.707 | >11.85B | >3.5x | yes |
| prompt_k5 | probe_best | pythia-12b | 5.92B | 0.752 | >11.85B | >2.0x | yes |
| prompt_k5 | probe_full | pythia-70m | 45M | 0.617 | 5.21B | 116.7x | no |
| prompt_k5 | probe_full | pythia-160m | 124M | 0.619 | 5.58B | 45.1x | no |
| prompt_k5 | probe_full | pythia-410m | 354M | 0.639 | 8.34B | 23.6x | no |
| prompt_k5 | probe_full | pythia-1b | 909M | 0.651 | 10.05B | 11.1x | yes |
| prompt_k5 | probe_full | pythia-1.4b | 1.31B | 0.662 | >11.85B | >9.0x | no |
| prompt_k5 | probe_full | pythia-2.8b | 2.65B | 0.688 | >11.85B | >4.5x | no |
| prompt_k5 | probe_full | pythia-6.9b | 6.65B | 0.678 | >11.85B | >1.8x | no |
| prompt_k5 | probe_full | pythia-12b | 11.59B | 0.722 | >11.85B | >1.0x | yes |
| prompt_k5 | decision_best | pythia-70m | 45M | 0.643 | 8.87B | 198.6x | no |
| prompt_k5 | decision_best | pythia-160m | 124M | 0.676 | >11.85B | >95.8x | no |
| prompt_k5 | decision_best | pythia-410m | 354M | 0.754 | >11.85B | >33.5x | yes |
| prompt_k5 | decision_best | pythia-1b | 909M | 0.727 | >11.85B | >13.0x | yes |
| prompt_k5 | decision_best | pythia-1.4b | 1.31B | 0.781 | >11.85B | >9.0x | yes |
| prompt_k5 | decision_best | pythia-2.8b | 1.39B | 0.717 | >11.85B | >8.5x | yes |
| prompt_k5 | decision_best | pythia-6.9b | 3.43B | 0.707 | >11.85B | >3.5x | yes |
| prompt_k5 | decision_best | pythia-12b | 5.92B | 0.752 | >11.85B | >2.0x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 1.16 | [1.04, 3.07] | -0.68 | yes (read as a bound) | 0.13 |
| infer | -0.42 | [-0.60, 1.49] | -0.71 | yes (read as a bound) | 0.55 (extrapolation) |
| adapt | 1.57 | [1.36, 1.84] | 0.02 | no | 0.55 (extrapolation) |
| prefix | 0.20 | [0.07, 2.02] | -0.85 | yes (read as a bound) | 0.23 |
| total_k5 | 1.20 | [1.01, 1.39] | -0.64 | no | 0.17 |
| prefix_k5 | 0.24 | [0.00, 0.46] | -0.81 | no | 0.23 |
| total_best | 0.25 | [-0.04, 2.17] | -1.65 | yes (read as a bound) | 0.18 |
| total_best_k5 | 0.29 | [-0.12, 0.62] | -1.61 | no | 0.18 |
| head (by subtraction) | 0.01 | | | |

## Jev's effective size (Jev's accuracy 0.912; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| probe_full | >11.59B |
| probe_best | >5.92B |
| finetune | >1.31B |
| decision_best | >5.92B |
