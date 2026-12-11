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
| probe_full | pythia-70m | probe_full | 45M | 0.725 | 0.739 |
| probe_full | pythia-160m | probe_full | 124M | 0.717 | 0.712 |
| probe_full | pythia-410m | probe_full | 354M | 0.770 | 0.765 |
| probe_full | pythia-1b | probe_full | 909M | 0.780 | 0.778 |
| probe_full | pythia-1.4b | probe_full | 1.31B | 0.778 | 0.775 |
| probe_full | pythia-2.8b | probe_full | 2.65B | 0.777 | 0.739 |
| probe_full | pythia-6.9b | probe_full | 6.65B | 0.772 | 0.771 |
| probe_full | pythia-12b | probe_full | 11.59B | 0.782 | 0.765 |
| probe_best | pythia-70m | probe_L2 | 32M | 0.718 | 0.758 |
| probe_best | pythia-160m | probe_L3 | 60M | 0.712 | 0.729 |
| probe_best | pythia-410m | probe_L18 | 278M | 0.775 | 0.810 |
| probe_best | pythia-1.4b | probe_L12 | 707M | 0.775 | 0.801 |
| probe_best | pythia-1b | probe_L12 | 707M | 0.750 | 0.784 |
| probe_best | pythia-2.8b | probe_L8 | 758M | 0.763 | 0.804 |
| probe_best | pythia-12b | probe_L9 | 3.09B | 0.795 | 0.791 |
| probe_best | pythia-6.9b | probe_L24 | 5.04B | 0.788 | 0.788 |
| finetune | pythia-70m | finetune | 45M | 0.727 | 0.778 |
| finetune | pythia-160m | finetune | 124M | 0.762 | 0.745 |
| finetune | pythia-410m | finetune | 354M | 0.745 | 0.761 |
| finetune | pythia-1b | finetune | 909M | 0.788 | 0.794 |
| finetune | pythia-1.4b | finetune | 1.31B | 0.780 | 0.775 |
| decision_best | pythia-70m | finetune | 45M | 0.727 | 0.778 |
| decision_best | pythia-160m | finetune | 124M | 0.762 | 0.745 |
| decision_best | pythia-410m | probe_L18 | 278M | 0.775 | 0.810 |
| decision_best | pythia-1.4b | probe_L12 | 707M | 0.775 | 0.801 |
| decision_best | pythia-2.8b | probe_L8 | 758M | 0.763 | 0.804 |
| decision_best | pythia-1b | finetune | 909M | 0.788 | 0.794 |
| decision_best | pythia-12b | probe_L9 | 3.09B | 0.795 | 0.791 |
| decision_best | pythia-6.9b | probe_L24 | 5.04B | 0.788 | 0.788 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 45M | 0.727 | >11.85B | >265.2x | yes |
| prompt | finetune | pythia-160m | 124M | 0.762 | >11.85B | >95.8x | yes |
| prompt | finetune | pythia-410m | 354M | 0.745 | >11.85B | >33.5x | yes |
| prompt | finetune | pythia-1b | 909M | 0.788 | >11.85B | >13.0x | yes |
| prompt | finetune | pythia-1.4b | 1.31B | 0.780 | >11.85B | >9.0x | yes |
| prompt | probe_best | pythia-70m | 32M | 0.718 | >11.85B | >369.5x | yes |
| prompt | probe_best | pythia-160m | 60M | 0.712 | >11.85B | >197.8x | yes |
| prompt | probe_best | pythia-410m | 278M | 0.775 | >11.85B | >42.6x | yes |
| prompt | probe_best | pythia-1.4b | 707M | 0.775 | >11.85B | >16.7x | yes |
| prompt | probe_best | pythia-1b | 707M | 0.750 | >11.85B | >16.7x | yes |
| prompt | probe_best | pythia-2.8b | 758M | 0.763 | >11.85B | >15.6x | yes |
| prompt | probe_best | pythia-12b | 3.09B | 0.795 | >11.85B | >3.8x | yes |
| prompt | probe_best | pythia-6.9b | 5.04B | 0.788 | >11.85B | >2.4x | yes |
| prompt | probe_full | pythia-70m | 45M | 0.725 | >11.85B | >265.2x | yes |
| prompt | probe_full | pythia-160m | 124M | 0.717 | >11.85B | >95.8x | yes |
| prompt | probe_full | pythia-410m | 354M | 0.770 | >11.85B | >33.5x | yes |
| prompt | probe_full | pythia-1b | 909M | 0.780 | >11.85B | >13.0x | yes |
| prompt | probe_full | pythia-1.4b | 1.31B | 0.778 | >11.85B | >9.0x | yes |
| prompt | probe_full | pythia-2.8b | 2.65B | 0.777 | >11.85B | >4.5x | yes |
| prompt | probe_full | pythia-6.9b | 6.65B | 0.772 | >11.85B | >1.8x | yes |
| prompt | probe_full | pythia-12b | 11.59B | 0.782 | >11.85B | >1.0x | yes |
| prompt | decision_best | pythia-70m | 45M | 0.727 | >11.85B | >265.2x | yes |
| prompt | decision_best | pythia-160m | 124M | 0.762 | >11.85B | >95.8x | yes |
| prompt | decision_best | pythia-410m | 278M | 0.775 | >11.85B | >42.6x | yes |
| prompt | decision_best | pythia-1.4b | 707M | 0.775 | >11.85B | >16.7x | yes |
| prompt | decision_best | pythia-2.8b | 758M | 0.763 | >11.85B | >15.6x | yes |
| prompt | decision_best | pythia-1b | 909M | 0.788 | >11.85B | >13.0x | yes |
| prompt | decision_best | pythia-12b | 3.09B | 0.795 | >11.85B | >3.8x | yes |
| prompt | decision_best | pythia-6.9b | 5.04B | 0.788 | >11.85B | >2.4x | yes |
| prompt_k5 | finetune | pythia-70m | 45M | 0.727 | >11.85B | >265.2x | yes |
| prompt_k5 | finetune | pythia-160m | 124M | 0.762 | >11.85B | >95.8x | yes |
| prompt_k5 | finetune | pythia-410m | 354M | 0.745 | >11.85B | >33.5x | yes |
| prompt_k5 | finetune | pythia-1b | 909M | 0.788 | >11.85B | >13.0x | yes |
| prompt_k5 | finetune | pythia-1.4b | 1.31B | 0.780 | >11.85B | >9.0x | yes |
| prompt_k5 | probe_best | pythia-70m | 32M | 0.718 | >11.85B | >369.5x | yes |
| prompt_k5 | probe_best | pythia-160m | 60M | 0.712 | >11.85B | >197.8x | yes |
| prompt_k5 | probe_best | pythia-410m | 278M | 0.775 | >11.85B | >42.6x | yes |
| prompt_k5 | probe_best | pythia-1.4b | 707M | 0.775 | >11.85B | >16.7x | yes |
| prompt_k5 | probe_best | pythia-1b | 707M | 0.750 | >11.85B | >16.7x | yes |
| prompt_k5 | probe_best | pythia-2.8b | 758M | 0.763 | >11.85B | >15.6x | yes |
| prompt_k5 | probe_best | pythia-12b | 3.09B | 0.795 | >11.85B | >3.8x | yes |
| prompt_k5 | probe_best | pythia-6.9b | 5.04B | 0.788 | >11.85B | >2.4x | yes |
| prompt_k5 | probe_full | pythia-70m | 45M | 0.725 | >11.85B | >265.2x | yes |
| prompt_k5 | probe_full | pythia-160m | 124M | 0.717 | >11.85B | >95.8x | yes |
| prompt_k5 | probe_full | pythia-410m | 354M | 0.770 | >11.85B | >33.5x | yes |
| prompt_k5 | probe_full | pythia-1b | 909M | 0.780 | >11.85B | >13.0x | yes |
| prompt_k5 | probe_full | pythia-1.4b | 1.31B | 0.778 | >11.85B | >9.0x | yes |
| prompt_k5 | probe_full | pythia-2.8b | 2.65B | 0.777 | >11.85B | >4.5x | yes |
| prompt_k5 | probe_full | pythia-6.9b | 6.65B | 0.772 | >11.85B | >1.8x | yes |
| prompt_k5 | probe_full | pythia-12b | 11.59B | 0.782 | >11.85B | >1.0x | yes |
| prompt_k5 | decision_best | pythia-70m | 45M | 0.727 | >11.85B | >265.2x | yes |
| prompt_k5 | decision_best | pythia-160m | 124M | 0.762 | >11.85B | >95.8x | yes |
| prompt_k5 | decision_best | pythia-410m | 278M | 0.775 | >11.85B | >42.6x | yes |
| prompt_k5 | decision_best | pythia-1.4b | 707M | 0.775 | >11.85B | >16.7x | yes |
| prompt_k5 | decision_best | pythia-2.8b | 758M | 0.763 | >11.85B | >15.6x | yes |
| prompt_k5 | decision_best | pythia-1b | 909M | 0.788 | >11.85B | >13.0x | yes |
| prompt_k5 | decision_best | pythia-12b | 3.09B | 0.795 | >11.85B | >3.8x | yes |
| prompt_k5 | decision_best | pythia-6.9b | 5.04B | 0.788 | >11.85B | >2.4x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 6.97 | [6.35, 8.29] | -1.34 | no | 4.58 (extrapolation) |
| infer | 6.84 | [6.07, 7.92] | -1.80 | no | 4.59 (extrapolation) |
| adapt | 0.13 | [-0.76, 1.42] | 0.45 | no | 0.00 |
| prefix | 6.72 | [6.16, 7.36] | -1.27 | no | 4.58 (extrapolation) |
| total_k5 | 7.12 | [6.64, 8.30] | -1.35 | no | 4.74 (extrapolation) |
| prefix_k5 | 6.87 | [6.34, 7.41] | -1.28 | no | 4.74 (extrapolation) |
| total_best | 7.20 | [6.55, 8.37] | -1.56 | no | 4.58 (extrapolation) |
| total_best_k5 | 7.36 | [6.84, 8.58] | -1.57 | no | 4.74 (extrapolation) |
| head (by subtraction) | 0.00 | | | |

## Jev's effective size (Jev's accuracy 0.775; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| probe_full | 718M |
| probe_best | 1.25B |
| finetune | 687M |
| decision_best | 790M |
