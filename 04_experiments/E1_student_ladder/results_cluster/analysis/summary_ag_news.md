# E1 ag_news: general vs decision models

Test items: 2000. Floor 0.258 (most frequent label); ceiling 0.932.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | pythia-70m | prompt | 70M | 0.459 |  |
| prompt | pythia-160m | prompt | 162M | 0.309 |  |
| prompt | pythia-410m | prompt | 405M | 0.376 |  |
| prompt | pythia-1b | prompt | 1.01B | 0.409 |  |
| prompt | pythia-1.4b | prompt | 1.41B | 0.520 |  |
| prompt | pythia-2.8b | prompt | 2.78B | 0.321 |  |
| prompt | pythia-6.9b | prompt | 6.86B | 0.422 |  |
| prompt | pythia-12b | prompt | 11.85B | 0.475 |  |
| prompt_k5 | pythia-70m | prompt_k5 | 70M | 0.305 |  |
| prompt_k5 | pythia-160m | prompt_k5 | 162M | 0.241 |  |
| prompt_k5 | pythia-410m | prompt_k5 | 405M | 0.440 |  |
| prompt_k5 | pythia-1b | prompt_k5 | 1.01B | 0.546 |  |
| prompt_k5 | pythia-1.4b | prompt_k5 | 1.41B | 0.610 |  |
| prompt_k5 | pythia-2.8b | prompt_k5 | 2.78B | 0.611 |  |
| prompt_k5 | pythia-6.9b | prompt_k5 | 6.86B | 0.465 |  |
| prompt_k5 | pythia-12b | prompt_k5 | 11.85B | 0.435 |  |
| probe_full | pythia-70m | probe_full | 45M | 0.867 | 0.864 |
| probe_full | pythia-160m | probe_full | 124M | 0.864 | 0.872 |
| probe_full | pythia-410m | probe_full | 354M | 0.895 | 0.905 |
| probe_full | pythia-1b | probe_full | 909M | 0.899 | 0.903 |
| probe_full | pythia-1.4b | probe_full | 1.31B | 0.904 | 0.910 |
| probe_full | pythia-2.8b | probe_full | 2.65B | 0.897 | 0.916 |
| probe_full | pythia-6.9b | probe_full | 6.65B | 0.905 | 0.911 |
| probe_full | pythia-12b | probe_full | 11.59B | 0.913 | 0.913 |
| probe_best | pythia-70m | probe_L6 | 45M | 0.867 | 0.864 |
| probe_best | pythia-160m | probe_L9 | 102M | 0.869 | 0.880 |
| probe_best | pythia-410m | probe_L24 | 354M | 0.895 | 0.905 |
| probe_best | pythia-1b | probe_L16 | 909M | 0.899 | 0.903 |
| probe_best | pythia-1.4b | probe_L24 | 1.31B | 0.904 | 0.910 |
| probe_best | pythia-2.8b | probe_L32 | 2.65B | 0.897 | 0.916 |
| probe_best | pythia-6.9b | probe_L16 | 3.43B | 0.891 | 0.915 |
| probe_best | pythia-12b | probe_L27 | 8.75B | 0.919 | 0.916 |
| finetune | pythia-70m | finetune | 45M | 0.902 | 0.901 |
| finetune | pythia-160m | finetune | 124M | 0.917 | 0.928 |
| finetune | pythia-410m | finetune | 354M | 0.927 | 0.922 |
| finetune | pythia-1b | finetune | 909M | 0.924 | 0.930 |
| finetune | pythia-1.4b | finetune | 1.31B | 0.925 | 0.924 |
| decision_best | pythia-70m | finetune | 45M | 0.902 | 0.901 |
| decision_best | pythia-160m | finetune | 124M | 0.917 | 0.928 |
| decision_best | pythia-410m | finetune | 354M | 0.927 | 0.922 |
| decision_best | pythia-1b | finetune | 909M | 0.924 | 0.930 |
| decision_best | pythia-1.4b | finetune | 1.31B | 0.925 | 0.924 |
| decision_best | pythia-2.8b | probe_L32 | 2.65B | 0.897 | 0.916 |
| decision_best | pythia-6.9b | probe_L16 | 3.43B | 0.891 | 0.915 |
| decision_best | pythia-12b | probe_L27 | 8.75B | 0.919 | 0.916 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 45M | 0.902 | >11.85B | >265.2x | yes |
| prompt | finetune | pythia-160m | 124M | 0.917 | >11.85B | >95.8x | yes |
| prompt | finetune | pythia-410m | 354M | 0.927 | >11.85B | >33.5x | yes |
| prompt | finetune | pythia-1b | 909M | 0.924 | >11.85B | >13.0x | yes |
| prompt | finetune | pythia-1.4b | 1.31B | 0.925 | >11.85B | >9.0x | yes |
| prompt | probe_best | pythia-70m | 45M | 0.867 | >11.85B | >265.2x | yes |
| prompt | probe_best | pythia-160m | 102M | 0.869 | >11.85B | >115.7x | yes |
| prompt | probe_best | pythia-410m | 354M | 0.895 | >11.85B | >33.5x | yes |
| prompt | probe_best | pythia-1b | 909M | 0.899 | >11.85B | >13.0x | yes |
| prompt | probe_best | pythia-1.4b | 1.31B | 0.904 | >11.85B | >9.0x | yes |
| prompt | probe_best | pythia-2.8b | 2.65B | 0.897 | >11.85B | >4.5x | yes |
| prompt | probe_best | pythia-6.9b | 3.43B | 0.891 | >11.85B | >3.5x | yes |
| prompt | probe_best | pythia-12b | 8.75B | 0.919 | >11.85B | >1.4x | yes |
| prompt | probe_full | pythia-70m | 45M | 0.867 | >11.85B | >265.2x | yes |
| prompt | probe_full | pythia-160m | 124M | 0.864 | >11.85B | >95.8x | yes |
| prompt | probe_full | pythia-410m | 354M | 0.895 | >11.85B | >33.5x | yes |
| prompt | probe_full | pythia-1b | 909M | 0.899 | >11.85B | >13.0x | yes |
| prompt | probe_full | pythia-1.4b | 1.31B | 0.904 | >11.85B | >9.0x | yes |
| prompt | probe_full | pythia-2.8b | 2.65B | 0.897 | >11.85B | >4.5x | yes |
| prompt | probe_full | pythia-6.9b | 6.65B | 0.905 | >11.85B | >1.8x | yes |
| prompt | probe_full | pythia-12b | 11.59B | 0.913 | >11.85B | >1.0x | yes |
| prompt | decision_best | pythia-70m | 45M | 0.902 | >11.85B | >265.2x | yes |
| prompt | decision_best | pythia-160m | 124M | 0.917 | >11.85B | >95.8x | yes |
| prompt | decision_best | pythia-410m | 354M | 0.927 | >11.85B | >33.5x | yes |
| prompt | decision_best | pythia-1b | 909M | 0.924 | >11.85B | >13.0x | yes |
| prompt | decision_best | pythia-1.4b | 1.31B | 0.925 | >11.85B | >9.0x | yes |
| prompt | decision_best | pythia-2.8b | 2.65B | 0.897 | >11.85B | >4.5x | yes |
| prompt | decision_best | pythia-6.9b | 3.43B | 0.891 | >11.85B | >3.5x | yes |
| prompt | decision_best | pythia-12b | 8.75B | 0.919 | >11.85B | >1.4x | yes |
| prompt_k5 | finetune | pythia-70m | 45M | 0.902 | >11.85B | >265.2x | yes |
| prompt_k5 | finetune | pythia-160m | 124M | 0.917 | >11.85B | >95.8x | yes |
| prompt_k5 | finetune | pythia-410m | 354M | 0.927 | >11.85B | >33.5x | yes |
| prompt_k5 | finetune | pythia-1b | 909M | 0.924 | >11.85B | >13.0x | yes |
| prompt_k5 | finetune | pythia-1.4b | 1.31B | 0.925 | >11.85B | >9.0x | yes |
| prompt_k5 | probe_best | pythia-70m | 45M | 0.867 | >11.85B | >265.2x | yes |
| prompt_k5 | probe_best | pythia-160m | 102M | 0.869 | >11.85B | >115.7x | yes |
| prompt_k5 | probe_best | pythia-410m | 354M | 0.895 | >11.85B | >33.5x | yes |
| prompt_k5 | probe_best | pythia-1b | 909M | 0.899 | >11.85B | >13.0x | yes |
| prompt_k5 | probe_best | pythia-1.4b | 1.31B | 0.904 | >11.85B | >9.0x | yes |
| prompt_k5 | probe_best | pythia-2.8b | 2.65B | 0.897 | >11.85B | >4.5x | yes |
| prompt_k5 | probe_best | pythia-6.9b | 3.43B | 0.891 | >11.85B | >3.5x | yes |
| prompt_k5 | probe_best | pythia-12b | 8.75B | 0.919 | >11.85B | >1.4x | yes |
| prompt_k5 | probe_full | pythia-70m | 45M | 0.867 | >11.85B | >265.2x | yes |
| prompt_k5 | probe_full | pythia-160m | 124M | 0.864 | >11.85B | >95.8x | yes |
| prompt_k5 | probe_full | pythia-410m | 354M | 0.895 | >11.85B | >33.5x | yes |
| prompt_k5 | probe_full | pythia-1b | 909M | 0.899 | >11.85B | >13.0x | yes |
| prompt_k5 | probe_full | pythia-1.4b | 1.31B | 0.904 | >11.85B | >9.0x | yes |
| prompt_k5 | probe_full | pythia-2.8b | 2.65B | 0.897 | >11.85B | >4.5x | yes |
| prompt_k5 | probe_full | pythia-6.9b | 6.65B | 0.905 | >11.85B | >1.8x | yes |
| prompt_k5 | probe_full | pythia-12b | 11.59B | 0.913 | >11.85B | >1.0x | yes |
| prompt_k5 | decision_best | pythia-70m | 45M | 0.902 | >11.85B | >265.2x | yes |
| prompt_k5 | decision_best | pythia-160m | 124M | 0.917 | >11.85B | >95.8x | yes |
| prompt_k5 | decision_best | pythia-410m | 354M | 0.927 | >11.85B | >33.5x | yes |
| prompt_k5 | decision_best | pythia-1b | 909M | 0.924 | >11.85B | >13.0x | yes |
| prompt_k5 | decision_best | pythia-1.4b | 1.31B | 0.925 | >11.85B | >9.0x | yes |
| prompt_k5 | decision_best | pythia-2.8b | 2.65B | 0.897 | >11.85B | >4.5x | yes |
| prompt_k5 | decision_best | pythia-6.9b | 3.43B | 0.891 | >11.85B | >3.5x | yes |
| prompt_k5 | decision_best | pythia-12b | 8.75B | 0.919 | >11.85B | >1.4x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 9.32 | [7.11, 10.00] | 3.80 | no | 4.65 (extrapolation) |
| infer | 10.00 | [8.78, 10.00] | 3.46 | yes (read as a bound) | 4.94 (extrapolation) |
| adapt | -0.40 | [-1.85, 0.00] | 0.61 | yes (read as a bound) | 2.65 (extrapolation) |
| prefix | 9.72 | [8.41, 10.00] | 3.20 | yes (read as a bound) | 4.65 (extrapolation) |
| total_k5 | 4.96 | [3.46, 5.52] | 0.73 | no | 2.25 (extrapolation) |
| prefix_k5 | 5.37 | [5.18, 5.57] | 0.14 | yes (read as a bound) | 2.65 (extrapolation) |
| total_best | 9.72 | [8.13, 10.00] | 3.61 | yes (read as a bound) | 4.65 (extrapolation) |
| total_best_k5 | 5.37 | [5.13, 5.57] | 0.55 | yes (read as a bound) | 2.65 (extrapolation) |
| head (by subtraction) | -0.28 | | | |

## Jev's effective size (Jev's accuracy 0.885; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| probe_full | 249M |
| probe_best | 222M |
| finetune | <45M |
| decision_best | <45M |
