# E1 mmlu: general vs decision models

Test items: 2000. Floor 0.267 (most frequent label); ceiling 0.920.

## Every model

| family | model | which | size | test accuracy | validation accuracy |
|---|---|---|---|---|---|
| prompt | Qwen2.5-0.5B-Instruct | prompt | 494M | 0.372 |  |
| prompt | Qwen2.5-1.5B-Instruct | prompt | 1.54B | 0.564 |  |
| prompt | Qwen2.5-3B-Instruct | prompt | 3.09B | 0.616 |  |
| prompt | Qwen2.5-7B-Instruct | prompt | 7.62B | 0.679 |  |
| prompt | Qwen2.5-14B-Instruct | prompt | 14.77B | 0.714 |  |
| prompt_k5 | Qwen2.5-0.5B-Instruct | prompt_k5 | 494M | 0.464 |  |
| prompt_k5 | Qwen2.5-1.5B-Instruct | prompt_k5 | 1.54B | 0.585 |  |
| prompt_k5 | Qwen2.5-3B-Instruct | prompt_k5 | 3.09B | 0.643 |  |
| prompt_k5 | Qwen2.5-7B-Instruct | prompt_k5 | 7.62B | 0.705 |  |
| prompt_k5 | Qwen2.5-14B-Instruct | prompt_k5 | 14.77B | 0.753 |  |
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
| prompt | finetune | Qwen2.5-0.5B | 494M | 0.482 | 949M | 1.9x | yes |
| prompt | finetune | Qwen2.5-1.5B | 1.54B | 0.599 | 2.48B | 1.6x | yes |
| prompt | probe_best | Qwen2.5-0.5B | 405M | 0.472 | 894M | 2.2x | yes |
| prompt | probe_best | Qwen2.5-1.5B | 1.54B | 0.562 | 1.53B | 1.0x | yes |
| prompt | probe_best | Qwen2.5-3B | 3.09B | 0.606 | 2.70B | 0.9x | yes |
| prompt | probe_best | Qwen2.5-7B | 5.44B | 0.644 | 4.65B | 0.9x | yes |
| prompt | probe_best | Qwen2.5-14B | 10.69B | 0.663 | 6.03B | 0.6x | yes |
| prompt | probe_full | Qwen2.5-0.5B | 494M | 0.441 | 741M | 1.5x | yes |
| prompt | probe_full | Qwen2.5-1.5B | 1.54B | 0.562 | 1.53B | 1.0x | yes |
| prompt | probe_full | Qwen2.5-3B | 3.09B | 0.606 | 2.70B | 0.9x | yes |
| prompt | probe_full | Qwen2.5-7B | 7.07B | 0.655 | 5.43B | 0.8x | yes |
| prompt | probe_full | Qwen2.5-14B | 13.99B | 0.658 | 5.66B | 0.4x | yes |
| prompt | decision_best | Qwen2.5-0.5B | 494M | 0.482 | 949M | 1.9x | yes |
| prompt | decision_best | Qwen2.5-1.5B | 1.54B | 0.599 | 2.48B | 1.6x | yes |
| prompt | decision_best | Qwen2.5-3B | 3.09B | 0.606 | 2.70B | 0.9x | yes |
| prompt | decision_best | Qwen2.5-7B | 5.44B | 0.644 | 4.65B | 0.9x | yes |
| prompt | decision_best | Qwen2.5-14B | 10.69B | 0.663 | 6.03B | 0.6x | yes |
| prompt_k5 | finetune | Qwen2.5-0.5B | 494M | 0.482 | 588M | 1.2x | yes |
| prompt_k5 | finetune | Qwen2.5-1.5B | 1.54B | 0.599 | 1.82B | 1.2x | yes |
| prompt_k5 | probe_best | Qwen2.5-0.5B | 405M | 0.472 | 535M | 1.3x | yes |
| prompt_k5 | probe_best | Qwen2.5-1.5B | 1.54B | 0.562 | 1.25B | 0.8x | yes |
| prompt_k5 | probe_best | Qwen2.5-3B | 3.09B | 0.606 | 1.97B | 0.6x | yes |
| prompt_k5 | probe_best | Qwen2.5-7B | 5.44B | 0.644 | 3.13B | 0.6x | yes |
| prompt_k5 | probe_best | Qwen2.5-14B | 10.69B | 0.663 | 4.11B | 0.4x | yes |
| prompt_k5 | probe_full | Qwen2.5-0.5B | 494M | 0.441 | <494M | <1.0x | yes |
| prompt_k5 | probe_full | Qwen2.5-1.5B | 1.54B | 0.562 | 1.25B | 0.8x | yes |
| prompt_k5 | probe_full | Qwen2.5-3B | 3.09B | 0.606 | 1.97B | 0.6x | yes |
| prompt_k5 | probe_full | Qwen2.5-7B | 7.07B | 0.655 | 3.68B | 0.5x | yes |
| prompt_k5 | probe_full | Qwen2.5-14B | 13.99B | 0.658 | 3.85B | 0.3x | yes |
| prompt_k5 | decision_best | Qwen2.5-0.5B | 494M | 0.482 | 588M | 1.2x | yes |
| prompt_k5 | decision_best | Qwen2.5-1.5B | 1.54B | 0.599 | 1.82B | 1.2x | yes |
| prompt_k5 | decision_best | Qwen2.5-3B | 3.09B | 0.606 | 1.97B | 0.6x | yes |
| prompt_k5 | decision_best | Qwen2.5-7B | 5.44B | 0.644 | 3.13B | 0.6x | yes |
| prompt_k5 | decision_best | Qwen2.5-14B | 10.69B | 0.663 | 4.11B | 0.4x | yes |

## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)

Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's half-way point lies beyond the models we ran: 0 means a measurement; above 0.5 the value is an extrapolation (typically a curve that never rises) and the matched ratios above are the result to quote.

| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |
|---|---|---|---|---|---|
| total | 0.33 | [0.27, 0.39] | 0.03 | no | 0.00 |
| infer | -0.04 | [-0.10, 0.02] | -0.38 | no | 0.00 |
| adapt | 0.36 | [0.29, 0.42] | 0.39 | no | 0.00 |
| prefix | 0.06 | [0.00, 0.13] | -0.46 | no | 0.00 |
| total_k5 | 0.12 | [0.06, 0.18] | 0.13 | no | 0.00 |
| prefix_k5 | -0.15 | [-0.21, -0.09] | -0.35 | no | 0.00 |
| total_best | 0.12 | [0.05, 0.18] | -0.54 | no | 0.00 |
| total_best_k5 | -0.10 | [-0.15, -0.03] | -0.44 | no | 0.00 |
| head (by subtraction) | 0.01 | | | |

## Jev's effective size (Jev's accuracy 0.918; never its real size)

| family | size at which the family reaches Jev's accuracy |
|---|---|
| prompt | >14.77B |
| prompt_k5 | >14.77B |
| probe_full | >13.99B |
| probe_best | >10.69B |
| finetune | >1.54B |
| decision_best | >10.69B |
