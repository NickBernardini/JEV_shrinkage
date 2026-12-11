# E8 information, qwen_instruct

Bits per decision on E1's test items. H(Y): entropy of the answers. H_floor: cross-entropy of the training answer frequencies (what is left after ignoring the input). I = H_floor - CE: usable information, after a cross-fitted temperature; 'bias-corr.' adds a cross-fitted per-answer bias (prompted models only).

| task | H(Y) | H_floor | best prompted I raw / temp / bias-corr. | best decision I | decision share of H_floor | format bits of the largest prompted (0-shot) |
|---|---|---|---|---|---|---|
| boolq | 0.957 | 0.957 | 0.114 / 0.460 / 0.549 | 0.515 | 0.54 | 0.05 |
| boolq_closed | 0.957 | 0.957 | -0.262 / 0.129 / 0.198 | 0.174 | 0.18 | 0.08 |
| mmlu | 1.998 | 2.004 | 0.063 / 1.032 / 1.038 | 0.712 | 0.36 | 7.88 |
| typed_all | 1.418 | 1.472 | -0.332 / 0.396 / 0.431 | 0.723 | 0.49 | 3.54 |
| typed_noul | 0.873 | 0.877 | -0.187 / 0.178 / 0.182 | 0.386 | 0.44 | 0.27 |

## Information-matched shrink ratios, best decision models (conservative: smaller of 0- and 5-shot)

| task | prompted calibration | decision model (bits) -> R |
|---|---|---|
| boolq | bias_temp | Qwen2.5-0.5B (0.34) 4.49x, Qwen2.5-1.5B (0.43) 2.82x, Qwen2.5-3B (0.40) 1.45x, Qwen2.5-7B (0.50) 1.48x, Qwen2.5-14B (0.51) 0.7x |
| boolq | temp | Qwen2.5-0.5B (0.34) 9.48x, Qwen2.5-1.5B (0.43) 4.38x, Qwen2.5-7B (0.50) >2.72x, Qwen2.5-14B (0.51) >1.06x |
| boolq_closed | bias_temp | Qwen2.5-7B (0.12) 0.877x |
| boolq_closed | temp | Qwen2.5-7B (0.12) 1.88x, Qwen2.5-14B (0.17) >1.06x |
| mmlu | bias_temp | Qwen2.5-0.5B (0.25) 1x, Qwen2.5-1.5B (0.54) 0.841x, Qwen2.5-3B (0.59) 0.494x, Qwen2.5-7B (0.68) 0.468x, Qwen2.5-14B (0.71) 0.294x |
| mmlu | temp | Qwen2.5-0.5B (0.25) 1x, Qwen2.5-1.5B (0.54) 0.906x, Qwen2.5-3B (0.59) 0.55x, Qwen2.5-7B (0.68) 0.521x, Qwen2.5-14B (0.71) 0.318x |
| typed_all | bias_temp | Qwen2.5-1.5B (0.72) >9.57x, Qwen2.5-3B (0.51) >6.17x, Qwen2.5-7B (0.62) >2.72x, Qwen2.5-14B (0.64) >1.38x |
| typed_all | temp | Qwen2.5-0.5B (0.45) >29.9x, Qwen2.5-1.5B (0.72) >9.57x, Qwen2.5-3B (0.51) >6.17x, Qwen2.5-7B (0.62) >2.72x, Qwen2.5-14B (0.64) >1.38x |
| typed_noul | bias_temp | Qwen2.5-1.5B (0.39) >9.57x, Qwen2.5-3B (0.26) >6.17x, Qwen2.5-7B (0.34) >2.72x, Qwen2.5-14B (0.37) >1.06x |
| typed_noul | temp | Qwen2.5-1.5B (0.39) >9.57x, Qwen2.5-3B (0.26) >6.17x, Qwen2.5-7B (0.34) >2.72x, Qwen2.5-14B (0.37) >1.06x |

## What the most informative prompted model adds to each best decision model (bits, 90% interval)

| task | decision model | prompted model | adds to decision | decision adds to prompted |
|---|---|---|---|---|
| boolq | Qwen2.5-0.5B | Qwen2.5-14B-Instruct | 0.241 [0.212, 0.270] | 0.033 [0.022, 0.044] |
| boolq | Qwen2.5-1.5B | Qwen2.5-14B-Instruct | 0.154 [0.129, 0.179] | 0.033 [0.023, 0.045] |
| boolq | Qwen2.5-3B | Qwen2.5-14B-Instruct | 0.172 [0.148, 0.196] | 0.025 [0.016, 0.035] |
| boolq | Qwen2.5-7B | Qwen2.5-14B-Instruct | 0.091 [0.073, 0.109] | 0.041 [0.028, 0.054] |
| boolq | Qwen2.5-14B | Qwen2.5-14B-Instruct | 0.063 [0.049, 0.078] | 0.029 [0.019, 0.040] |
| boolq_closed | Qwen2.5-0.5B | Qwen2.5-14B-Instruct | 0.167 [0.143, 0.189] | 0.002 [-0.001, 0.004] |
| boolq_closed | Qwen2.5-1.5B | Qwen2.5-14B-Instruct | 0.124 [0.102, 0.145] | 0.020 [0.010, 0.030] |
| boolq_closed | Qwen2.5-3B | Qwen2.5-14B-Instruct | 0.131 [0.109, 0.152] | 0.005 [-0.000, 0.010] |
| boolq_closed | Qwen2.5-7B | Qwen2.5-14B-Instruct | 0.097 [0.079, 0.116] | 0.023 [0.013, 0.033] |
| boolq_closed | Qwen2.5-14B | Qwen2.5-14B-Instruct | 0.050 [0.036, 0.063] | 0.027 [0.014, 0.040] |
| mmlu | Qwen2.5-0.5B | Qwen2.5-14B-Instruct | 0.784 [0.737, 0.830] | 0.008 [0.002, 0.014] |
| mmlu | Qwen2.5-1.5B | Qwen2.5-14B-Instruct | 0.503 [0.461, 0.547] | 0.022 [0.013, 0.031] |
| mmlu | Qwen2.5-3B | Qwen2.5-14B-Instruct | 0.459 [0.420, 0.500] | 0.017 [0.009, 0.026] |
| mmlu | Qwen2.5-7B | Qwen2.5-14B-Instruct | 0.347 [0.311, 0.382] | 0.048 [0.034, 0.062] |
| mmlu | Qwen2.5-14B | Qwen2.5-14B-Instruct | 0.333 [0.301, 0.366] | 0.045 [0.032, 0.058] |
| typed_all | Qwen2.5-0.5B | Qwen2.5-14B-Instruct | 0.101 [0.081, 0.120] | 0.158 [0.134, 0.182] |
| typed_all | Qwen2.5-1.5B | Qwen2.5-14B-Instruct | 0.013 [0.005, 0.021] | 0.318 [0.284, 0.354] |
| typed_all | Qwen2.5-3B | Qwen2.5-14B-Instruct | 0.099 [0.080, 0.119] | 0.172 [0.146, 0.197] |
| typed_all | Qwen2.5-7B | Qwen2.5-14B-Instruct | 0.046 [0.032, 0.060] | 0.229 [0.198, 0.258] |
| typed_all | Qwen2.5-14B | Qwen2.5-14B-Instruct | 0.032 [0.020, 0.043] | 0.239 [0.208, 0.268] |
| typed_noul | Qwen2.5-0.5B | Qwen2.5-14B-Instruct | 0.119 [0.081, 0.157] | 0.138 [0.099, 0.178] |
| typed_noul | Qwen2.5-1.5B | Qwen2.5-14B-Instruct | 0.028 [0.008, 0.048] | 0.233 [0.186, 0.281] |
| typed_noul | Qwen2.5-3B | Qwen2.5-14B-Instruct | 0.052 [0.024, 0.080] | 0.131 [0.091, 0.173] |
| typed_noul | Qwen2.5-7B | Qwen2.5-14B-Instruct | 0.012 [-0.002, 0.025] | 0.174 [0.128, 0.220] |
| typed_noul | Qwen2.5-14B | Qwen2.5-14B-Instruct | 0.004 [-0.004, 0.011] | 0.195 [0.150, 0.241] |

## Bits from the BoolQ passage (CE without - CE with the passage; 90% interval)

| family | model | with passage | without | from the passage |
|---|---|---|---|---|
| decision_best | Qwen2.5-0.5B | 0.337 | 0.032 | 0.305 [0.274, 0.337] |
| decision_best | Qwen2.5-1.5B | 0.428 | 0.084 | 0.344 [0.314, 0.375] |
| decision_best | Qwen2.5-3B | 0.402 | 0.070 | 0.331 [0.304, 0.358] |
| decision_best | Qwen2.5-7B | 0.498 | 0.119 | 0.380 [0.346, 0.413] |
| decision_best | Qwen2.5-14B | 0.515 | 0.174 | 0.341 [0.309, 0.373] |
| prompt | Qwen2.5-0.5B-Instruct | 0.100 | -0.043 | 0.143 [0.121, 0.164] |
| prompt | Qwen2.5-1.5B-Instruct | 0.280 | 0.029 | 0.251 [0.225, 0.277] |
| prompt | Qwen2.5-3B-Instruct | 0.122 | -0.045 | 0.167 [0.144, 0.190] |
| prompt | Qwen2.5-7B-Instruct | 0.364 | 0.014 | 0.349 [0.321, 0.378] |
| prompt | Qwen2.5-14B-Instruct | 0.380 | 0.028 | 0.352 [0.325, 0.379] |
| prompt_k5 | Qwen2.5-0.5B-Instruct | 0.065 | -0.043 | 0.107 [0.088, 0.126] |
| prompt_k5 | Qwen2.5-1.5B-Instruct | 0.271 | 0.035 | 0.236 [0.210, 0.264] |
| prompt_k5 | Qwen2.5-3B-Instruct | 0.195 | -0.044 | 0.238 [0.211, 0.265] |
| prompt_k5 | Qwen2.5-7B-Instruct | 0.460 | 0.065 | 0.395 [0.367, 0.426] |
| prompt_k5 | Qwen2.5-14B-Instruct | 0.455 | 0.129 | 0.327 [0.298, 0.355] |

## Output channel (K = 2)

| model | vocabulary | bits per token | word-layer coefficients | share of the model | 2-way head coefficients |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 151936 | 17.2 | 0 | 0.0% | 1,794 |
| Qwen2.5-1.5B-Instruct | 151936 | 17.2 | 0 | 0.0% | 3,074 |
| Qwen2.5-3B-Instruct | 151936 | 17.2 | 0 | 0.0% | 4,098 |
| Qwen2.5-7B-Instruct | 152064 | 17.2 | 544,997,376 | 7.2% | 7,170 |
| Qwen2.5-14B-Instruct | 152064 | 17.2 | 778,567,680 | 5.3% | 10,242 |
