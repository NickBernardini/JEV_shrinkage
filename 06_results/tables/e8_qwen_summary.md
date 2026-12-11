# E8 information, qwen

Bits per decision on E1's test items. H(Y): entropy of the answers. H_floor: cross-entropy of the training answer frequencies (what is left after ignoring the input). I = H_floor - CE: usable information, after a cross-fitted temperature; 'bias-corr.' adds a cross-fitted per-answer bias (prompted models only).

| task | H(Y) | H_floor | best prompted I raw / temp / bias-corr. | best decision I | decision share of H_floor | format bits of the largest prompted (0-shot) |
|---|---|---|---|---|---|---|
| boolq | 0.957 | 0.957 | 0.548 / 0.576 / 0.584 | 0.515 | 0.54 | 1.57 |
| boolq_closed | 0.957 | 0.957 | 0.149 / 0.191 / 0.229 | 0.174 | 0.18 | 0.62 |
| mmlu | 1.998 | 2.004 | 1.145 / 1.141 / 1.151 | 0.712 | 0.36 | 0.25 |
| typed_all | 1.418 | 1.472 | 0.250 / 0.313 / 0.324 | 0.723 | 0.49 | 0.13 |
| typed_noul | 0.873 | 0.877 | 0.096 / 0.109 / 0.120 | 0.386 | 0.44 | 0.96 |

## Information-matched shrink ratios, best decision models (conservative: smaller of 0- and 5-shot)

| task | prompted calibration | decision model (bits) -> R |
|---|---|---|
| boolq | bias_temp | Qwen2.5-0.5B (0.34) 4.84x, Qwen2.5-1.5B (0.43) 2.68x, Qwen2.5-3B (0.40) 1.41x, Qwen2.5-7B (0.50) 1.28x |
| boolq | temp | Qwen2.5-0.5B (0.34) 4.85x, Qwen2.5-1.5B (0.43) 2.7x, Qwen2.5-3B (0.40) 1.42x, Qwen2.5-14B (0.51) 0.586x |
| boolq_closed | bias_temp | Qwen2.5-7B (0.12) 0.85x |
| boolq_closed | temp | Qwen2.5-7B (0.12) 1.14x |
| mmlu | bias_temp | Qwen2.5-0.5B (0.25) 1x, Qwen2.5-1.5B (0.54) 0.584x, Qwen2.5-3B (0.59) 0.337x, Qwen2.5-7B (0.68) 0.26x, Qwen2.5-14B (0.71) 0.155x |
| mmlu | temp | Qwen2.5-0.5B (0.25) 1x, Qwen2.5-1.5B (0.54) 0.595x, Qwen2.5-3B (0.59) 0.343x, Qwen2.5-7B (0.68) 0.265x, Qwen2.5-14B (0.71) 0.162x |
| typed_all | bias_temp | Qwen2.5-0.5B (0.45) >29.9x, Qwen2.5-1.5B (0.72) >9.57x, Qwen2.5-3B (0.51) >6.17x, Qwen2.5-7B (0.62) >2.72x, Qwen2.5-14B (0.64) >1.38x |
| typed_all | temp | Qwen2.5-0.5B (0.45) >29.9x, Qwen2.5-1.5B (0.72) >9.57x, Qwen2.5-3B (0.51) >6.17x, Qwen2.5-7B (0.62) >2.72x, Qwen2.5-14B (0.64) >1.38x |
| typed_noul | bias_temp | Qwen2.5-0.5B (0.20) >29.9x, Qwen2.5-1.5B (0.39) >9.57x, Qwen2.5-3B (0.26) >6.17x, Qwen2.5-7B (0.34) >2.72x, Qwen2.5-14B (0.37) >1.06x |
| typed_noul | temp | Qwen2.5-0.5B (0.20) >29.9x, Qwen2.5-1.5B (0.39) >9.57x, Qwen2.5-3B (0.26) >6.17x, Qwen2.5-7B (0.34) >2.72x, Qwen2.5-14B (0.37) >1.06x |

## What the most informative prompted model adds to each best decision model (bits, 90% interval)

| task | decision model | prompted model | adds to decision | decision adds to prompted |
|---|---|---|---|---|
| boolq | Qwen2.5-0.5B | Qwen2.5-14B | 0.261 [0.231, 0.290] | 0.017 [0.009, 0.026] |
| boolq | Qwen2.5-1.5B | Qwen2.5-14B | 0.169 [0.143, 0.196] | 0.014 [0.006, 0.021] |
| boolq | Qwen2.5-3B | Qwen2.5-14B | 0.188 [0.163, 0.212] | 0.006 [0.001, 0.011] |
| boolq | Qwen2.5-7B | Qwen2.5-14B | 0.099 [0.081, 0.118] | 0.013 [0.004, 0.023] |
| boolq | Qwen2.5-14B | Qwen2.5-14B | 0.075 [0.059, 0.090] | 0.005 [-0.000, 0.011] |
| boolq_closed | Qwen2.5-0.5B | Qwen2.5-14B | 0.197 [0.173, 0.221] | 0.001 [-0.001, 0.003] |
| boolq_closed | Qwen2.5-1.5B | Qwen2.5-14B | 0.148 [0.126, 0.170] | 0.013 [0.005, 0.021] |
| boolq_closed | Qwen2.5-3B | Qwen2.5-14B | 0.158 [0.135, 0.180] | 0.001 [-0.002, 0.004] |
| boolq_closed | Qwen2.5-7B | Qwen2.5-14B | 0.118 [0.099, 0.138] | 0.013 [0.005, 0.021] |
| boolq_closed | Qwen2.5-14B | Qwen2.5-14B | 0.068 [0.053, 0.083] | 0.015 [0.005, 0.025] |
| mmlu | Qwen2.5-0.5B | Qwen2.5-14B | 0.890 [0.843, 0.937] | 0.000 [-0.002, 0.002] |
| mmlu | Qwen2.5-1.5B | Qwen2.5-14B | 0.599 [0.556, 0.643] | 0.004 [-0.000, 0.008] |
| mmlu | Qwen2.5-3B | Qwen2.5-14B | 0.557 [0.514, 0.600] | 0.002 [-0.001, 0.005] |
| mmlu | Qwen2.5-7B | Qwen2.5-14B | 0.423 [0.387, 0.460] | 0.010 [0.003, 0.018] |
| mmlu | Qwen2.5-14B | Qwen2.5-14B | 0.405 [0.371, 0.440] | 0.004 [0.000, 0.007] |
| typed_all | Qwen2.5-0.5B | Qwen2.5-14B | 0.059 [0.042, 0.075] | 0.224 [0.198, 0.250] |
| typed_all | Qwen2.5-1.5B | Qwen2.5-14B | 0.005 [-0.003, 0.013] | 0.418 [0.384, 0.454] |
| typed_all | Qwen2.5-3B | Qwen2.5-14B | 0.065 [0.048, 0.083] | 0.245 [0.216, 0.275] |
| typed_all | Qwen2.5-7B | Qwen2.5-14B | 0.022 [0.011, 0.032] | 0.312 [0.279, 0.344] |
| typed_all | Qwen2.5-14B | Qwen2.5-14B | 0.005 [-0.003, 0.014] | 0.320 [0.289, 0.353] |
| typed_noul | Qwen2.5-0.5B | Qwen2.5-14B | 0.074 [0.042, 0.105] | 0.154 [0.113, 0.196] |
| typed_noul | Qwen2.5-1.5B | Qwen2.5-14B | 0.019 [0.002, 0.035] | 0.285 [0.236, 0.336] |
| typed_noul | Qwen2.5-3B | Qwen2.5-14B | 0.028 [0.004, 0.049] | 0.168 [0.122, 0.214] |
| typed_noul | Qwen2.5-7B | Qwen2.5-14B | -0.004 [-0.015, 0.007] | 0.220 [0.169, 0.272] |
| typed_noul | Qwen2.5-14B | Qwen2.5-14B | -0.005 [-0.010, 0.000] | 0.248 [0.198, 0.297] |

## Bits from the BoolQ passage (CE without - CE with the passage; 90% interval)

| family | model | with passage | without | from the passage |
|---|---|---|---|---|
| decision_best | Qwen2.5-0.5B | 0.337 | 0.032 | 0.305 [0.274, 0.337] |
| decision_best | Qwen2.5-1.5B | 0.428 | 0.084 | 0.344 [0.314, 0.375] |
| decision_best | Qwen2.5-3B | 0.402 | 0.070 | 0.331 [0.304, 0.358] |
| decision_best | Qwen2.5-7B | 0.498 | 0.119 | 0.380 [0.346, 0.413] |
| decision_best | Qwen2.5-14B | 0.515 | 0.174 | 0.341 [0.309, 0.373] |
| prompt | Qwen2.5-0.5B | -0.043 | -0.044 | 0.001 [0.001, 0.001] |
| prompt | Qwen2.5-1.5B | 0.171 | 0.018 | 0.153 [0.126, 0.178] |
| prompt | Qwen2.5-3B | 0.261 | -0.043 | 0.304 [0.277, 0.331] |
| prompt | Qwen2.5-7B | 0.418 | -0.039 | 0.457 [0.428, 0.487] |
| prompt | Qwen2.5-14B | 0.472 | 0.154 | 0.317 [0.286, 0.351] |
| prompt_k5 | Qwen2.5-0.5B | 0.051 | -0.032 | 0.083 [0.068, 0.098] |
| prompt_k5 | Qwen2.5-1.5B | 0.245 | 0.014 | 0.232 [0.206, 0.257] |
| prompt_k5 | Qwen2.5-3B | 0.389 | -0.020 | 0.410 [0.380, 0.441] |
| prompt_k5 | Qwen2.5-7B | 0.507 | 0.112 | 0.395 [0.365, 0.426] |
| prompt_k5 | Qwen2.5-14B | 0.576 | 0.191 | 0.385 [0.356, 0.416] |

## Output channel (K = 2)

| model | vocabulary | bits per token | word-layer coefficients | share of the model | 2-way head coefficients |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 151936 | 17.2 | 0 | 0.0% | 1,794 |
| Qwen2.5-1.5B | 151936 | 17.2 | 0 | 0.0% | 3,074 |
| Qwen2.5-3B | 151936 | 17.2 | 0 | 0.0% | 4,098 |
| Qwen2.5-7B | 152064 | 17.2 | 544,997,376 | 7.2% | 7,170 |
| Qwen2.5-14B | 152064 | 17.2 | 778,567,680 | 5.3% | 10,242 |
