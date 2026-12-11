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
| probe_full | pythia-70m | probe_full | 45M | 0.798 | 0.774 |
| probe_full | pythia-160m | probe_full | 124M | 0.819 | 0.817 |
| probe_full | pythia-410m | probe_full | 354M | 0.896 | 0.897 |
| probe_full | pythia-1b | probe_full | 909M | 0.907 | 0.922 |
| probe_full | pythia-1.4b | probe_full | 1.31B | 0.915 | 0.929 |
| probe_full | pythia-2.8b | probe_full | 2.65B | 0.932 | 0.936 |
| probe_full | pythia-6.9b | probe_full | 6.65B | 0.927 | 0.945 |
| probe_full | pythia-12b | probe_full | 11.59B | 0.949 | 0.957 |
| probe_best | pythia-70m | probe_L2 | 32M | 0.789 | 0.801 |
| probe_best | pythia-160m | probe_L9 | 102M | 0.850 | 0.845 |
| probe_best | pythia-410m | probe_L18 | 278M | 0.911 | 0.910 |
| probe_best | pythia-1.4b | probe_L12 | 707M | 0.925 | 0.935 |
| probe_best | pythia-1b | probe_L12 | 707M | 0.915 | 0.922 |
| probe_best | pythia-2.8b | probe_L16 | 1.39B | 0.932 | 0.948 |
| probe_best | pythia-6.9b | probe_L24 | 5.04B | 0.932 | 0.945 |
| probe_best | pythia-12b | probe_L27 | 8.75B | 0.950 | 0.960 |
| finetune | pythia-70m | finetune | 45M | 0.844 | 0.854 |
| finetune | pythia-160m | finetune | 124M | 0.904 | 0.907 |
| finetune | pythia-410m | finetune | 354M | 0.927 | 0.936 |
| finetune | pythia-1b | finetune | 909M | 0.939 | 0.946 |
| finetune | pythia-1.4b | finetune | 1.31B | 0.939 | 0.950 |
| decision_best | pythia-70m | finetune | 45M | 0.844 | 0.854 |
| decision_best | pythia-160m | finetune | 124M | 0.904 | 0.907 |
| decision_best | pythia-410m | finetune | 354M | 0.927 | 0.936 |
| decision_best | pythia-1b | finetune | 909M | 0.939 | 0.946 |
| decision_best | pythia-1.4b | finetune | 1.31B | 0.939 | 0.950 |
| decision_best | pythia-2.8b | probe_L16 | 1.39B | 0.932 | 0.948 |
| decision_best | pythia-6.9b | probe_L24 | 5.04B | 0.932 | 0.945 |
| decision_best | pythia-12b | probe_L27 | 8.75B | 0.950 | 0.960 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 45M | 0.844 | 3.08B | 69.0x | yes |
| prompt | finetune | pythia-160m | 124M | 0.904 | 6.04B | 48.8x | yes |
| prompt | finetune | pythia-410m | 354M | 0.927 | >11.85B | >33.5x | no |
| prompt | finetune | pythia-1b | 909M | 0.939 | >11.85B | >13.0x | no |
| prompt | finetune | pythia-1.4b | 1.31B | 0.939 | >11.85B | >9.0x | no |
| prompt | probe_best | pythia-70m | 32M | 0.789 | 2.04B | 63.8x | yes |
| prompt | probe_best | pythia-160m | 102M | 0.850 | 3.29B | 32.1x | yes |
| prompt | probe_best | pythia-410m | 278M | 0.911 | 6.53B | 23.5x | yes |
| prompt | probe_best | pythia-1.4b | 707M | 0.925 | >11.85B | >16.7x | no |
| prompt | probe_best | pythia-1b | 707M | 0.915 | 6.78B | 9.6x | yes |
| prompt | probe_best | pythia-2.8b | 1.39B | 0.932 | >11.85B | >8.5x | no |
| prompt | probe_best | pythia-6.9b | 5.04B | 0.932 | >11.85B | >2.4x | no |
| prompt | probe_best | pythia-12b | 8.75B | 0.950 | >11.85B | >1.4x | yes |
| prompt | probe_full | pythia-70m | 45M | 0.798 | 2.17B | 48.7x | yes |
| prompt | probe_full | pythia-160m | 124M | 0.819 | 2.50B | 20.2x | yes |
| prompt | probe_full | pythia-410m | 354M | 0.896 | 5.53B | 15.6x | yes |
| prompt | probe_full | pythia-1b | 909M | 0.907 | 6.24B | 6.9x | yes |
| prompt | probe_full | pythia-1.4b | 1.31B | 0.915 | 6.82B | 5.2x | yes |
| prompt | probe_full | pythia-2.8b | 2.65B | 0.932 | >11.85B | >4.5x | no |
| prompt | probe_full | pythia-6.9b | 6.65B | 0.927 | >11.85B | >1.8x | no |
| prompt | probe_full | pythia-12b | 11.59B | 0.949 | >11.85B | >1.0x | yes |
| prompt | decision_best | pythia-70m | 45M | 0.844 | 3.08B | 69.0x | yes |
| prompt | decision_best | pythia-160m | 124M | 0.904 | 6.04B | 48.8x | yes |
| prompt | decision_best | pythia-410m | 354M | 0.927 | >11.85B | >33.5x | no |
| prompt | decision_best | pythia-1b | 909M | 0.939 | >11.85B | >13.0x | no |
| prompt | decision_best | pythia-1.4b | 1.31B | 0.939 | >11.85B | >9.0x | no |
| prompt | decision_best | pythia-2.8b | 1.39B | 0.932 | >11.85B | >8.5x | no |
| prompt | decision_best | pythia-6.9b | 5.04B | 0.932 | >11.85B | >2.4x | no |
| prompt | decision_best | pythia-12b | 8.75B | 0.950 | >11.85B | >1.4x | yes |
| prompt_k5 | finetune | pythia-70m | 45M | 0.844 | 2.71B | 60.6x | yes |
| prompt_k5 | finetune | pythia-160m | 124M | 0.904 | 10.18B | 82.3x | yes |
| prompt_k5 | finetune | pythia-410m | 354M | 0.927 | >11.85B | >33.5x | no |
| prompt_k5 | finetune | pythia-1b | 909M | 0.939 | >11.85B | >13.0x | no |
| prompt_k5 | finetune | pythia-1.4b | 1.31B | 0.939 | >11.85B | >9.0x | no |
| prompt_k5 | probe_best | pythia-70m | 32M | 0.789 | 2.19B | 68.4x | yes |
| prompt_k5 | probe_best | pythia-160m | 102M | 0.850 | 2.77B | 27.1x | yes |
| prompt_k5 | probe_best | pythia-410m | 278M | 0.911 | 10.71B | 38.5x | yes |
| prompt_k5 | probe_best | pythia-1.4b | 707M | 0.925 | 11.80B | 16.7x | yes |
| prompt_k5 | probe_best | pythia-1b | 707M | 0.915 | 10.98B | 15.5x | yes |
| prompt_k5 | probe_best | pythia-2.8b | 1.39B | 0.932 | >11.85B | >8.5x | no |
| prompt_k5 | probe_best | pythia-6.9b | 5.04B | 0.932 | >11.85B | >2.4x | no |
| prompt_k5 | probe_best | pythia-12b | 8.75B | 0.950 | >11.85B | >1.4x | yes |
| prompt_k5 | probe_full | pythia-70m | 45M | 0.798 | 2.27B | 50.9x | yes |
| prompt_k5 | probe_full | pythia-160m | 124M | 0.819 | 2.46B | 19.9x | yes |
| prompt_k5 | probe_full | pythia-410m | 354M | 0.896 | 9.61B | 27.2x | yes |
| prompt_k5 | probe_full | pythia-1b | 909M | 0.907 | 10.40B | 11.4x | yes |
| prompt_k5 | probe_full | pythia-1.4b | 1.31B | 0.915 | 11.02B | 8.4x | yes |
| prompt_k5 | probe_full | pythia-2.8b | 2.65B | 0.932 | >11.85B | >4.5x | no |
| prompt_k5 | probe_full | pythia-6.9b | 6.65B | 0.927 | >11.85B | >1.8x | no |
| prompt_k5 | probe_full | pythia-12b | 11.59B | 0.949 | >11.85B | >1.0x | yes |
| prompt_k5 | decision_best | pythia-70m | 45M | 0.844 | 2.71B | 60.6x | yes |
| prompt_k5 | decision_best | pythia-160m | 124M | 0.904 | 10.18B | 82.3x | yes |
| prompt_k5 | decision_best | pythia-410m | 354M | 0.927 | >11.85B | >33.5x | no |
| prompt_k5 | decision_best | pythia-1b | 909M | 0.939 | >11.85B | >13.0x | no |
| prompt_k5 | decision_best | pythia-1.4b | 1.31B | 0.939 | >11.85B | >9.0x | no |
| prompt_k5 | decision_best | pythia-2.8b | 1.39B | 0.932 | >11.85B | >8.5x | no |
| prompt_k5 | decision_best | pythia-6.9b | 5.04B | 0.932 | >11.85B | >2.4x | no |
| prompt_k5 | decision_best | pythia-12b | 8.75B | 0.950 | >11.85B | >1.4x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 2.13 | [1.93, 2.34] | -0.23 | no | 0.85 (extrapolation) |
| infer | 1.66 | [1.53, 1.82] | -0.36 | no | 0.44 |
| adapt | 0.41 | [0.24, 0.58] | 0.16 | no | 0.85 (extrapolation) |
| prefix | 1.86 | [1.71, 2.01] | -0.29 | no | 0.43 |
| total_k5 | 2.52 | [2.32, 2.73] | -0.51 | no | 0.85 (extrapolation) |
| prefix_k5 | 2.24 | [2.09, 2.40] | -0.57 | no | 0.43 |
| total_best | 2.56 | [2.24, 2.88] | -0.51 | no | 1.28 (extrapolation) |
| total_best_k5 | 2.95 | [2.61, 3.27] | -0.79 | no | 1.28 (extrapolation) |
| head (by subtraction) | 0.06 | | | |

## Jev's effective size (Jev's accuracy 0.965; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| probe_full | >11.59B |
| probe_best | >8.75B |
| finetune | >1.31B |
| decision_best | >8.75B |
