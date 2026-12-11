# E1 mmlu: general vs decision models

Test items: 2000. Floor 0.267 (most frequent label); ceiling 0.920.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | Qwen2.5-0.5B | prompt | 494M | 0.496 |  |
| prompt | Qwen2.5-1.5B | prompt | 1.54B | 0.611 |  |
| prompt | Qwen2.5-3B | prompt | 3.09B | 0.661 |  |
| prompt | Qwen2.5-7B | prompt | 7.62B | 0.715 |  |
| prompt | Qwen2.5-14B | prompt | 14.77B | 0.763 |  |
| prompt_k5 | Qwen2.5-0.5B | prompt_k5 | 494M | 0.494 |  |
| prompt_k5 | Qwen2.5-1.5B | prompt_k5 | 1.54B | 0.621 |  |
| prompt_k5 | Qwen2.5-3B | prompt_k5 | 3.09B | 0.651 |  |
| prompt_k5 | Qwen2.5-7B | prompt_k5 | 7.62B | 0.713 |  |
| prompt_k5 | Qwen2.5-14B | prompt_k5 | 14.77B | 0.766 |  |
| probe_full | Qwen2.5-0.5B | probe_full | 494M | 0.441 | 0.410 |
| probe_full | Qwen2.5-1.5B | probe_full | 1.54B | 0.562 | 0.538 |
| probe_full | Qwen2.5-3B | probe_full | 3.09B | 0.606 | 0.557 |
| probe_full | Qwen2.5-7B | probe_full | 7.07B | 0.655 | 0.637 |
| probe_full | Qwen2.5-14B | probe_full | 13.99B | 0.658 | 0.644 |
| probe_best | Qwen2.5-0.5B | probe_L18 | 405M | 0.472 | 0.425 |
| probe_best | Qwen2.5-1.5B | probe_L28 | 1.54B | 0.562 | 0.538 |
| probe_best | Qwen2.5-3B | probe_L36 | 3.09B | 0.606 | 0.557 |
| probe_best | Qwen2.5-7B | probe_L21 | 5.44B | 0.644 | 0.640 |
| probe_best | Qwen2.5-14B | probe_L36 | 10.69B | 0.663 | 0.663 |
| finetune | Qwen2.5-0.5B | finetune | 494M | 0.482 | 0.431 |
| finetune | Qwen2.5-1.5B | finetune | 1.54B | 0.599 | 0.591 |
| decision_best | Qwen2.5-0.5B | finetune | 494M | 0.482 | 0.431 |
| decision_best | Qwen2.5-1.5B | finetune | 1.54B | 0.599 | 0.591 |
| decision_best | Qwen2.5-3B | probe_L36 | 3.09B | 0.606 | 0.557 |
| decision_best | Qwen2.5-7B | probe_L21 | 5.44B | 0.644 | 0.640 |
| decision_best | Qwen2.5-14B | probe_L36 | 10.69B | 0.663 | 0.663 |

## Matched-accuracy shrink ratios (no curve shape assumed)

For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). '>' means the general family never got there inside its range, so R is a lower bound; '<' means it was already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 standard errors of a difference; rows marked 'no' are not results.

| general | decision | model | size | accuracy | general size needed | R | above noise? |
|---|---|---|---|---|---|---|---|
| prompt | finetune | Qwen2.5-0.5B | 494M | 0.482 | <494M | <1.0x | yes |
| prompt | finetune | Qwen2.5-1.5B | 1.54B | 0.599 | 1.37B | 0.9x | yes |
| prompt | probe_best | Qwen2.5-0.5B | 405M | 0.472 | <494M | <1.2x | yes |
| prompt | probe_best | Qwen2.5-1.5B | 1.54B | 0.562 | 953M | 0.6x | yes |
| prompt | probe_best | Qwen2.5-3B | 3.09B | 0.606 | 1.46B | 0.5x | yes |
| prompt | probe_best | Qwen2.5-7B | 5.44B | 0.644 | 2.46B | 0.5x | yes |
| prompt | probe_best | Qwen2.5-14B | 10.69B | 0.663 | 3.19B | 0.3x | yes |
| prompt | probe_full | Qwen2.5-0.5B | 494M | 0.441 | <494M | <1.0x | yes |
| prompt | probe_full | Qwen2.5-1.5B | 1.54B | 0.562 | 953M | 0.6x | yes |
| prompt | probe_full | Qwen2.5-3B | 3.09B | 0.606 | 1.46B | 0.5x | yes |
| prompt | probe_full | Qwen2.5-7B | 7.07B | 0.655 | 2.86B | 0.4x | yes |
| prompt | probe_full | Qwen2.5-14B | 13.99B | 0.658 | 2.98B | 0.2x | yes |
| prompt | decision_best | Qwen2.5-0.5B | 494M | 0.482 | <494M | <1.0x | yes |
| prompt | decision_best | Qwen2.5-1.5B | 1.54B | 0.599 | 1.37B | 0.9x | yes |
| prompt | decision_best | Qwen2.5-3B | 3.09B | 0.606 | 1.46B | 0.5x | yes |
| prompt | decision_best | Qwen2.5-7B | 5.44B | 0.644 | 2.46B | 0.5x | yes |
| prompt | decision_best | Qwen2.5-14B | 10.69B | 0.663 | 3.19B | 0.3x | yes |
| prompt_k5 | finetune | Qwen2.5-0.5B | 494M | 0.482 | <494M | <1.0x | yes |
| prompt_k5 | finetune | Qwen2.5-1.5B | 1.54B | 0.599 | 1.27B | 0.8x | yes |
| prompt_k5 | probe_best | Qwen2.5-0.5B | 405M | 0.472 | <494M | <1.2x | yes |
| prompt_k5 | probe_best | Qwen2.5-1.5B | 1.54B | 0.562 | 911M | 0.6x | yes |
| prompt_k5 | probe_best | Qwen2.5-3B | 3.09B | 0.606 | 1.34B | 0.4x | yes |
| prompt_k5 | probe_best | Qwen2.5-7B | 5.44B | 0.644 | 2.63B | 0.5x | yes |
| prompt_k5 | probe_best | Qwen2.5-14B | 10.69B | 0.663 | 3.66B | 0.3x | yes |
| prompt_k5 | probe_full | Qwen2.5-0.5B | 494M | 0.441 | <494M | <1.0x | yes |
| prompt_k5 | probe_full | Qwen2.5-1.5B | 1.54B | 0.562 | 911M | 0.6x | yes |
| prompt_k5 | probe_full | Qwen2.5-3B | 3.09B | 0.606 | 1.34B | 0.4x | yes |
| prompt_k5 | probe_full | Qwen2.5-7B | 7.07B | 0.655 | 3.27B | 0.5x | yes |
| prompt_k5 | probe_full | Qwen2.5-14B | 13.99B | 0.658 | 3.42B | 0.2x | yes |
| prompt_k5 | decision_best | Qwen2.5-0.5B | 494M | 0.482 | <494M | <1.0x | yes |
| prompt_k5 | decision_best | Qwen2.5-1.5B | 1.54B | 0.599 | 1.27B | 0.8x | yes |
| prompt_k5 | decision_best | Qwen2.5-3B | 3.09B | 0.606 | 1.34B | 0.4x | yes |
| prompt_k5 | decision_best | Qwen2.5-7B | 5.44B | 0.644 | 2.63B | 0.5x | yes |
| prompt_k5 | decision_best | Qwen2.5-14B | 10.69B | 0.663 | 3.66B | 0.3x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | -0.01 | [-0.07, 0.05] | 0.20 | no | 0.00 |
| infer | -0.37 | [-0.43, -0.32] | -0.21 | no | 0.00 |
| adapt | 0.36 | [0.29, 0.43] | 0.39 | no | 0.00 |
| prefix | -0.28 | [-0.34, -0.23] | -0.28 | no | 0.00 |
| total_k5 | -0.01 | [-0.07, 0.05] | 0.20 | no | 0.00 |
| prefix_k5 | -0.28 | [-0.34, -0.23] | -0.28 | no | 0.00 |
| total_best | -0.22 | [-0.28, -0.17] | -0.37 | no | 0.00 |
| total_best_k5 | -0.22 | [-0.28, -0.16] | -0.37 | no | 0.00 |
| head (by subtraction) | 0.00 | | | |

## Jev's effective size (Jev's accuracy 0.918; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >14.77B |
| prompt_k5 | >14.77B |
| probe_full | >13.99B |
| probe_best | >10.69B |
| finetune | >1.54B |
| decision_best | >10.69B |
