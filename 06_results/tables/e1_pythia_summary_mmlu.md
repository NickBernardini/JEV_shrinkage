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
| probe_full | pythia-70m | probe_full | 45M | 0.245 | 0.289 |
| probe_full | pythia-160m | probe_full | 124M | 0.241 | 0.268 |
| probe_full | pythia-410m | probe_full | 354M | 0.247 | 0.270 |
| probe_full | pythia-1b | probe_full | 909M | 0.260 | 0.257 |
| probe_full | pythia-1.4b | probe_full | 1.31B | 0.257 | 0.277 |
| probe_full | pythia-2.8b | probe_full | 2.65B | 0.250 | 0.255 |
| probe_full | pythia-6.9b | probe_full | 6.65B | 0.282 | 0.274 |
| probe_full | pythia-12b | probe_full | 11.59B | 0.254 | 0.268 |
| probe_best | pythia-70m | probe_L6 | 45M | 0.245 | 0.289 |
| probe_best | pythia-160m | probe_L6 | 81M | 0.271 | 0.277 |
| probe_best | pythia-410m | probe_L12 | 203M | 0.270 | 0.276 |
| probe_best | pythia-1b | probe_L4 | 304M | 0.273 | 0.290 |
| probe_best | pythia-1.4b | probe_L24 | 1.31B | 0.257 | 0.277 |
| probe_best | pythia-2.8b | probe_L24 | 2.02B | 0.266 | 0.290 |
| probe_best | pythia-6.9b | probe_L32 | 6.65B | 0.282 | 0.274 |
| probe_best | pythia-12b | probe_L27 | 8.75B | 0.258 | 0.271 |
| finetune | pythia-70m | finetune | 45M | 0.245 | 0.292 |
| finetune | pythia-160m | finetune | 124M | 0.265 | 0.273 |
| finetune | pythia-410m | finetune | 354M | 0.282 | 0.301 |
| finetune | pythia-1b | finetune | 909M | 0.254 | 0.274 |
| finetune | pythia-1.4b | finetune | 1.31B | 0.270 | 0.286 |
| decision_best | pythia-70m | finetune | 45M | 0.245 | 0.292 |
| decision_best | pythia-160m | probe_L6 | 81M | 0.271 | 0.277 |
| decision_best | pythia-1b | probe_L4 | 304M | 0.273 | 0.290 |
| decision_best | pythia-410m | finetune | 354M | 0.282 | 0.301 |
| decision_best | pythia-1.4b | finetune | 1.31B | 0.270 | 0.286 |
| decision_best | pythia-2.8b | probe_L24 | 2.02B | 0.266 | 0.290 |
| decision_best | pythia-6.9b | probe_L32 | 6.65B | 0.282 | 0.274 |
| decision_best | pythia-12b | probe_L27 | 8.75B | 0.258 | 0.271 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | pythia-70m | 45M | 0.245 | 1.12B | 25.1x | no |
| prompt | finetune | pythia-160m | 124M | 0.265 | >11.85B | >95.8x | no |
| prompt | finetune | pythia-410m | 354M | 0.282 | >11.85B | >33.5x | no |
| prompt | finetune | pythia-1b | 909M | 0.254 | 1.34B | 1.5x | no |
| prompt | finetune | pythia-1.4b | 1.31B | 0.270 | >11.85B | >9.0x | no |
| prompt | probe_best | pythia-70m | 45M | 0.245 | 1.13B | 25.4x | no |
| prompt | probe_best | pythia-160m | 81M | 0.271 | >11.85B | >146.0x | no |
| prompt | probe_best | pythia-410m | 203M | 0.270 | >11.85B | >58.4x | no |
| prompt | probe_best | pythia-1b | 304M | 0.273 | >11.85B | >38.9x | no |
| prompt | probe_best | pythia-1.4b | 1.31B | 0.257 | >11.85B | >9.0x | no |
| prompt | probe_best | pythia-2.8b | 2.02B | 0.266 | >11.85B | >5.9x | no |
| prompt | probe_best | pythia-6.9b | 6.65B | 0.282 | >11.85B | >1.8x | no |
| prompt | probe_best | pythia-12b | 8.75B | 0.258 | >11.85B | >1.4x | no |
| prompt | probe_full | pythia-70m | 45M | 0.245 | 1.13B | 25.4x | no |
| prompt | probe_full | pythia-160m | 124M | 0.241 | 1.03B | 8.4x | no |
| prompt | probe_full | pythia-410m | 354M | 0.247 | 1.18B | 3.3x | no |
| prompt | probe_full | pythia-1b | 909M | 0.260 | >11.85B | >13.0x | no |
| prompt | probe_full | pythia-1.4b | 1.31B | 0.257 | >11.85B | >9.0x | no |
| prompt | probe_full | pythia-2.8b | 2.65B | 0.250 | 1.25B | 0.5x | no |
| prompt | probe_full | pythia-6.9b | 6.65B | 0.282 | >11.85B | >1.8x | no |
| prompt | probe_full | pythia-12b | 11.59B | 0.254 | 1.35B | 0.1x | no |
| prompt | decision_best | pythia-70m | 45M | 0.245 | 1.12B | 25.1x | no |
| prompt | decision_best | pythia-160m | 81M | 0.271 | >11.85B | >146.0x | no |
| prompt | decision_best | pythia-1b | 304M | 0.273 | >11.85B | >38.9x | no |
| prompt | decision_best | pythia-410m | 354M | 0.282 | >11.85B | >33.5x | no |
| prompt | decision_best | pythia-1.4b | 1.31B | 0.270 | >11.85B | >9.0x | no |
| prompt | decision_best | pythia-2.8b | 2.02B | 0.266 | >11.85B | >5.9x | no |
| prompt | decision_best | pythia-6.9b | 6.65B | 0.282 | >11.85B | >1.8x | no |
| prompt | decision_best | pythia-12b | 8.75B | 0.258 | >11.85B | >1.4x | no |
| prompt_k5 | finetune | pythia-70m | 45M | 0.245 | 208M | 4.7x | no |
| prompt_k5 | finetune | pythia-160m | 124M | 0.265 | >11.85B | >95.8x | no |
| prompt_k5 | finetune | pythia-410m | 354M | 0.282 | >11.85B | >33.5x | no |
| prompt_k5 | finetune | pythia-1b | 909M | 0.254 | 1.17B | 1.3x | no |
| prompt_k5 | finetune | pythia-1.4b | 1.31B | 0.270 | >11.85B | >9.0x | no |
| prompt_k5 | probe_best | pythia-70m | 45M | 0.245 | 226M | 5.1x | no |
| prompt_k5 | probe_best | pythia-160m | 81M | 0.271 | >11.85B | >146.0x | no |
| prompt_k5 | probe_best | pythia-410m | 203M | 0.270 | >11.85B | >58.4x | no |
| prompt_k5 | probe_best | pythia-1b | 304M | 0.273 | >11.85B | >38.9x | no |
| prompt_k5 | probe_best | pythia-1.4b | 1.31B | 0.257 | 1.31B | 1.0x | no |
| prompt_k5 | probe_best | pythia-2.8b | 2.02B | 0.266 | >11.85B | >5.9x | no |
| prompt_k5 | probe_best | pythia-6.9b | 6.65B | 0.282 | >11.85B | >1.8x | no |
| prompt_k5 | probe_best | pythia-12b | 8.75B | 0.258 | 1.33B | 0.2x | no |
| prompt_k5 | probe_full | pythia-70m | 45M | 0.245 | 226M | 5.1x | no |
| prompt_k5 | probe_full | pythia-160m | 124M | 0.241 | <70M | <0.6x | no |
| prompt_k5 | probe_full | pythia-410m | 354M | 0.247 | 316M | 0.9x | no |
| prompt_k5 | probe_full | pythia-1b | 909M | 0.260 | 1.41B | 1.6x | no |
| prompt_k5 | probe_full | pythia-1.4b | 1.31B | 0.257 | 1.31B | 1.0x | no |
| prompt_k5 | probe_full | pythia-2.8b | 2.65B | 0.250 | 1.04B | 0.4x | no |
| prompt_k5 | probe_full | pythia-6.9b | 6.65B | 0.282 | >11.85B | >1.8x | no |
| prompt_k5 | probe_full | pythia-12b | 11.59B | 0.254 | 1.19B | 0.1x | no |
| prompt_k5 | decision_best | pythia-70m | 45M | 0.245 | 208M | 4.7x | no |
| prompt_k5 | decision_best | pythia-160m | 81M | 0.271 | >11.85B | >146.0x | no |
| prompt_k5 | decision_best | pythia-1b | 304M | 0.273 | >11.85B | >38.9x | no |
| prompt_k5 | decision_best | pythia-410m | 354M | 0.282 | >11.85B | >33.5x | no |
| prompt_k5 | decision_best | pythia-1.4b | 1.31B | 0.270 | >11.85B | >9.0x | no |
| prompt_k5 | decision_best | pythia-2.8b | 2.02B | 0.266 | >11.85B | >5.9x | no |
| prompt_k5 | decision_best | pythia-6.9b | 6.65B | 0.282 | >11.85B | >1.8x | no |
| prompt_k5 | decision_best | pythia-12b | 8.75B | 0.258 | 1.33B | 0.2x | no |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | -0.40 | [-0.80, 5.65] | 0.02 | no | 5.58 (extrapolation) |
| infer | 0.05 | [-1.45, 3.43] | -0.00 | no | 4.20 (extrapolation) |
| adapt | -0.48 | [-3.14, 5.64] | 0.03 | no | 5.58 (extrapolation) |
| prefix | 0.93 | [-1.17, 3.73] | -0.41 | no | 4.22 (extrapolation) |
| total_k5 | -0.39 | [-4.49, 5.66] | 0.03 | no | 5.58 (extrapolation) |
| prefix_k5 | 0.94 | [-4.65, 3.58] | -0.41 | no | 4.24 (extrapolation) |
| total_best | -0.70 | [-2.13, 2.82] | -0.92 | yes (read as a bound) | 5.06 (extrapolation) |
| total_best_k5 | -0.69 | [-4.70, 2.76] | -0.91 | yes (read as a bound) | 5.06 (extrapolation) |
| head (by subtraction) | 0.03 | | | |

## Jev's effective size (Jev's accuracy 0.918; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >11.85B |
| prompt_k5 | >11.85B |
| probe_full | >11.59B |
| probe_best | >8.75B |
| finetune | >1.31B |
| decision_best | >8.75B |
