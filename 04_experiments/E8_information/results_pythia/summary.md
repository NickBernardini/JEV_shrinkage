# E8 information, pythia

Bits per decision on E1's test items. H(Y): entropy of the answers. H_floor: cross-entropy of the training answer frequencies (what is left after ignoring the input). I = H_floor - CE: usable information, after a cross-fitted temperature; 'bias-corr.' adds a cross-fitted per-answer bias (prompted models only).

| task | H(Y) | H_floor | best prompted I raw / temp / bias-corr. | best decision I | decision share of H_floor | format bits of the largest prompted (0-shot) |
|---|---|---|---|---|---|---|
| ag_news | 1.999 | 2.000 | 0.709 / 0.710 / 1.116 | 1.685 | 0.84 | 4.12 |
| anli | 1.583 | 1.603 | -0.066 / 0.021 / 0.021 | 0.083 | 0.05 | 2.41 |
| boolq | 0.957 | 0.957 | 0.048 / 0.072 / 0.094 | 0.293 | 0.31 | 2.18 |
| boolq_closed | 0.957 | 0.957 | -0.014 / -0.001 / 0.002 | 0.025 | 0.03 | 2.13 |
| imdb | 0.999 | 1.000 | 0.641 / 0.733 / 0.753 | 0.798 | 0.80 | 4.91 |
| mmlu | 1.998 | 2.004 | 0.003 / 0.007 / 0.008 | 0.010 | 0.00 | 0.39 |
| typed_all | 1.418 | 1.472 | -0.230 / -0.226 / -0.208 | 0.435 | 0.30 | 0.52 |
| typed_noul | 0.873 | 0.877 | -0.043 / -0.047 / -0.024 | 0.192 | 0.22 | 1.06 |

## Information-matched shrink ratios, best decision models (conservative: smaller of 0- and 5-shot)

| task | prompted calibration | decision model (bits) -> R |
|---|---|---|
| ag_news | bias_temp | pythia-70m (1.59) >265x, pythia-160m (1.65) >95.8x, pythia-410m (1.68) >33.5x, pythia-1b (1.68) >13x, pythia-1.4b (1.69) >9.03x, pythia-2.8b (1.60) >4.48x, pythia-6.9b (1.56) >3.46x, pythia-12b (1.67) >1.35x |
| ag_news | temp | pythia-70m (1.59) >265x, pythia-160m (1.65) >95.8x, pythia-410m (1.68) >33.5x, pythia-1b (1.68) >13x, pythia-1.4b (1.69) >9.03x, pythia-2.8b (1.60) >4.48x, pythia-6.9b (1.56) >3.46x, pythia-12b (1.67) >1.35x |
| boolq | bias_temp | pythia-410m (0.23) >33.5x, pythia-1b (0.18) >13x, pythia-1.4b (0.29) >9.03x, pythia-2.8b (0.15) >8.54x, pythia-6.9b (0.15) >3.46x, pythia-12b (0.22) >2x |
| boolq | temp | pythia-410m (0.23) >33.5x, pythia-1b (0.18) >13x, pythia-1.4b (0.29) >9.03x, pythia-2.8b (0.15) >8.54x, pythia-6.9b (0.15) >3.46x, pythia-12b (0.22) >2x |
| imdb | bias_temp | pythia-70m (0.49) 30.9x, pythia-160m (0.66) 20.4x, pythia-410m (0.73) 13.8x, pythia-12b (0.80) >1.35x |
| imdb | temp | pythia-70m (0.49) 57.7x, pythia-160m (0.66) 48.6x, pythia-1.4b (0.76) >9.03x, pythia-6.9b (0.77) >2.35x, pythia-12b (0.80) >1.35x |
| typed_all | bias_temp | pythia-70m (0.15) >265x, pythia-160m (0.26) >95.8x, pythia-410m (0.38) >33.5x, pythia-1b (0.25) >16.7x, pythia-1.4b (0.44) >9.03x, pythia-2.8b (0.31) >8.54x, pythia-12b (0.27) >3.83x, pythia-6.9b (0.27) >3.46x |
| typed_all | temp | pythia-70m (0.15) >265x, pythia-160m (0.26) >95.8x, pythia-410m (0.38) >33.5x, pythia-1b (0.25) >16.7x, pythia-1.4b (0.44) >9.03x, pythia-2.8b (0.31) >8.54x, pythia-12b (0.27) >3.83x, pythia-6.9b (0.27) >3.46x |
| typed_noul | bias_temp | pythia-160m (0.13) >95.8x, pythia-1.4b (0.15) >16.7x, pythia-1b (0.18) >13x, pythia-12b (0.19) >3.83x, pythia-6.9b (0.18) >2.35x |
| typed_noul | temp | pythia-160m (0.13) >95.8x, pythia-1.4b (0.15) >16.7x, pythia-1b (0.18) >13x, pythia-12b (0.19) >3.83x, pythia-6.9b (0.18) >2.35x |

## What the most informative prompted model adds to each best decision model (bits, 90% interval)

| task | decision model | prompted model | adds to decision | decision adds to prompted |
|---|---|---|---|---|
| ag_news | pythia-70m | pythia-1.4b | 0.009 [0.003, 0.015] | 0.497 [0.453, 0.540] |
| ag_news | pythia-160m | pythia-1.4b | 0.002 [-0.001, 0.006] | 0.534 [0.492, 0.579] |
| ag_news | pythia-410m | pythia-1.4b | 0.001 [-0.002, 0.004] | 0.566 [0.522, 0.611] |
| ag_news | pythia-1b | pythia-1.4b | 0.002 [-0.001, 0.005] | 0.564 [0.521, 0.608] |
| ag_news | pythia-1.4b | pythia-1.4b | 0.001 [-0.002, 0.004] | 0.571 [0.527, 0.617] |
| ag_news | pythia-2.8b | pythia-1.4b | 0.010 [0.003, 0.016] | 0.490 [0.450, 0.533] |
| ag_news | pythia-6.9b | pythia-1.4b | 0.015 [0.007, 0.023] | 0.461 [0.421, 0.504] |
| ag_news | pythia-12b | pythia-1.4b | -0.002 [-0.005, 0.002] | 0.553 [0.511, 0.598] |
| anli | pythia-70m | pythia-12b | 0.003 [-0.000, 0.006] | 0.001 [-0.004, 0.007] |
| anli | pythia-160m | pythia-12b | 0.003 [-0.000, 0.006] | 0.003 [-0.001, 0.006] |
| anli | pythia-410m | pythia-12b | 0.002 [-0.001, 0.006] | 0.038 [0.026, 0.049] |
| anli | pythia-2.8b | pythia-12b | 0.002 [-0.001, 0.006] | 0.013 [0.006, 0.020] |
| anli | pythia-1b | pythia-12b | 0.002 [-0.001, 0.005] | 0.049 [0.036, 0.063] |
| anli | pythia-1.4b | pythia-12b | 0.001 [-0.001, 0.004] | 0.061 [0.047, 0.076] |
| anli | pythia-6.9b | pythia-12b | 0.003 [-0.000, 0.006] | 0.015 [0.007, 0.023] |
| anli | pythia-12b | pythia-12b | 0.002 [-0.001, 0.005] | 0.040 [0.028, 0.053] |
| boolq | pythia-70m | pythia-12b | 0.075 [0.059, 0.091] | 0.030 [0.019, 0.041] |
| boolq | pythia-160m | pythia-12b | 0.056 [0.042, 0.071] | 0.064 [0.048, 0.079] |
| boolq | pythia-410m | pythia-12b | 0.022 [0.013, 0.031] | 0.153 [0.131, 0.176] |
| boolq | pythia-1b | pythia-12b | 0.033 [0.022, 0.043] | 0.122 [0.102, 0.142] |
| boolq | pythia-1.4b | pythia-12b | 0.008 [0.003, 0.014] | 0.216 [0.190, 0.242] |
| boolq | pythia-2.8b | pythia-12b | 0.035 [0.024, 0.047] | 0.092 [0.074, 0.111] |
| boolq | pythia-6.9b | pythia-12b | 0.033 [0.022, 0.045] | 0.096 [0.078, 0.115] |
| boolq | pythia-12b | pythia-12b | 0.018 [0.010, 0.026] | 0.145 [0.122, 0.168] |
| boolq_closed | pythia-70m | pythia-70m | 0.000 [-0.001, 0.001] | 0.030 [0.019, 0.041] |
| boolq_closed | pythia-160m | pythia-70m | 0.000 [-0.001, 0.001] | 0.020 [0.011, 0.028] |
| boolq_closed | pythia-410m | pythia-70m | 0.000 [-0.001, 0.002] | 0.028 [0.018, 0.038] |
| boolq_closed | pythia-1b | pythia-70m | 0.000 [-0.001, 0.002] | 0.034 [0.023, 0.046] |
| boolq_closed | pythia-1.4b | pythia-70m | 0.000 [-0.001, 0.002] | 0.026 [0.016, 0.036] |
| boolq_closed | pythia-2.8b | pythia-70m | 0.001 [-0.001, 0.003] | 0.019 [0.011, 0.028] |
| boolq_closed | pythia-6.9b | pythia-70m | -0.000 [-0.002, 0.001] | 0.030 [0.019, 0.041] |
| boolq_closed | pythia-12b | pythia-70m | 0.000 [-0.001, 0.002] | 0.028 [0.016, 0.041] |
| imdb | pythia-70m | pythia-6.9b | 0.271 [0.243, 0.300] | 0.010 [0.003, 0.017] |
| imdb | pythia-160m | pythia-6.9b | 0.113 [0.093, 0.134] | 0.019 [0.010, 0.028] |
| imdb | pythia-410m | pythia-6.9b | 0.055 [0.039, 0.071] | 0.028 [0.017, 0.039] |
| imdb | pythia-1b | pythia-6.9b | 0.036 [0.024, 0.047] | 0.037 [0.025, 0.051] |
| imdb | pythia-1.4b | pythia-6.9b | 0.027 [0.016, 0.037] | 0.041 [0.028, 0.054] |
| imdb | pythia-2.8b | pythia-6.9b | 0.038 [0.025, 0.050] | 0.027 [0.016, 0.038] |
| imdb | pythia-6.9b | pythia-6.9b | 0.024 [0.014, 0.033] | 0.039 [0.027, 0.051] |
| imdb | pythia-12b | pythia-6.9b | 0.014 [0.006, 0.022] | 0.057 [0.041, 0.074] |
| mmlu | pythia-70m | pythia-2.8b | 0.004 [-0.000, 0.007] | -0.002 [-0.004, -0.001] |
| mmlu | pythia-160m | pythia-2.8b | 0.004 [-0.000, 0.008] | 0.002 [-0.001, 0.004] |
| mmlu | pythia-1b | pythia-2.8b | 0.004 [-0.000, 0.007] | 0.002 [-0.001, 0.005] |
| mmlu | pythia-410m | pythia-2.8b | 0.003 [-0.000, 0.007] | 0.006 [-0.000, 0.012] |
| mmlu | pythia-1.4b | pythia-2.8b | 0.003 [-0.000, 0.007] | 0.002 [-0.002, 0.005] |
| mmlu | pythia-2.8b | pythia-2.8b | 0.004 [-0.000, 0.007] | -0.000 [-0.002, 0.001] |
| mmlu | pythia-6.9b | pythia-2.8b | 0.004 [-0.000, 0.008] | -0.002 [-0.007, 0.002] |
| mmlu | pythia-12b | pythia-2.8b | 0.003 [-0.000, 0.007] | 0.002 [-0.001, 0.004] |
| typed_all | pythia-70m | pythia-1.4b | 0.000 [-0.002, 0.002] | 0.361 [0.328, 0.394] |
| typed_all | pythia-160m | pythia-1.4b | -0.000 [-0.002, 0.002] | 0.473 [0.436, 0.513] |
| typed_all | pythia-410m | pythia-1.4b | 0.001 [-0.001, 0.003] | 0.603 [0.561, 0.644] |
| typed_all | pythia-1b | pythia-1.4b | 0.001 [-0.001, 0.004] | 0.463 [0.423, 0.500] |
| typed_all | pythia-1.4b | pythia-1.4b | 0.000 [-0.002, 0.002] | 0.659 [0.619, 0.702] |
| typed_all | pythia-2.8b | pythia-1.4b | -0.000 [-0.000, 0.000] | 0.514 [0.474, 0.554] |
| typed_all | pythia-12b | pythia-1.4b | -0.000 [-0.001, 0.001] | 0.481 [0.440, 0.520] |
| typed_all | pythia-6.9b | pythia-1.4b | 0.001 [-0.001, 0.004] | 0.476 [0.438, 0.516] |
| typed_noul | pythia-70m | pythia-2.8b | -0.002 [-0.008, 0.004] | 0.115 [0.066, 0.165] |
| typed_noul | pythia-160m | pythia-2.8b | -0.000 [-0.006, 0.006] | 0.152 [0.110, 0.199] |
| typed_noul | pythia-410m | pythia-2.8b | 0.038 [0.015, 0.059] | 0.130 [0.061, 0.196] |
| typed_noul | pythia-1.4b | pythia-2.8b | 0.015 [0.001, 0.027] | 0.184 [0.136, 0.232] |
| typed_noul | pythia-2.8b | pythia-2.8b | 0.031 [0.010, 0.051] | 0.126 [0.050, 0.193] |
| typed_noul | pythia-1b | pythia-2.8b | 0.012 [-0.000, 0.024] | 0.217 [0.173, 0.264] |
| typed_noul | pythia-12b | pythia-2.8b | 0.007 [-0.003, 0.015] | 0.223 [0.170, 0.275] |
| typed_noul | pythia-6.9b | pythia-2.8b | -0.000 [-0.002, 0.002] | 0.203 [0.155, 0.253] |

## Bits from the BoolQ passage (CE without - CE with the passage; 90% interval)

| family | model | with passage | without | from the passage |
|---|---|---|---|---|
| decision_best | pythia-70m | 0.045 | 0.024 | 0.021 [0.005, 0.036] |
| decision_best | pythia-160m | 0.094 | 0.017 | 0.077 [0.058, 0.095] |
| decision_best | pythia-410m | 0.225 | 0.025 | 0.200 [0.173, 0.226] |
| decision_best | pythia-1b | 0.181 | 0.022 | 0.159 [0.137, 0.180] |
| decision_best | pythia-1.4b | 0.293 | 0.016 | 0.277 [0.248, 0.305] |
| decision_best | pythia-2.8b | 0.149 | 0.004 | 0.145 [0.123, 0.168] |
| decision_best | pythia-6.9b | 0.154 | 0.021 | 0.133 [0.110, 0.155] |
| decision_best | pythia-12b | 0.218 | 0.019 | 0.200 [0.173, 0.226] |
| prompt | pythia-70m | -0.015 | -0.001 | -0.015 [-0.021, -0.008] |
| prompt | pythia-160m | -0.012 | -0.013 | 0.001 [-0.004, 0.005] |
| prompt | pythia-410m | -0.021 | -0.033 | 0.012 [0.006, 0.018] |
| prompt | pythia-1b | -0.000 | -0.009 | 0.009 [0.005, 0.013] |
| prompt | pythia-1.4b | 0.011 | -0.002 | 0.013 [0.008, 0.018] |
| prompt | pythia-2.8b | 0.023 | -0.041 | 0.064 [0.050, 0.077] |
| prompt | pythia-6.9b | 0.015 | -0.017 | 0.031 [0.024, 0.039] |
| prompt | pythia-12b | 0.047 | -0.001 | 0.048 [0.035, 0.061] |
| prompt_k5 | pythia-70m | -0.044 | -0.007 | -0.038 [-0.049, -0.027] |
| prompt_k5 | pythia-160m | -0.018 | -0.031 | 0.013 [0.008, 0.019] |
| prompt_k5 | pythia-410m | -0.043 | -0.043 | 0.000 [0.000, 0.000] |
| prompt_k5 | pythia-1b | -0.043 | -0.043 | -0.000 [-0.000, -0.000] |
| prompt_k5 | pythia-1.4b | -0.016 | -0.022 | 0.006 [-0.002, 0.015] |
| prompt_k5 | pythia-2.8b | -0.005 | -0.014 | 0.009 [-0.005, 0.024] |
| prompt_k5 | pythia-6.9b | 0.035 | -0.043 | 0.078 [0.061, 0.094] |
| prompt_k5 | pythia-12b | 0.072 | -0.023 | 0.094 [0.077, 0.112] |

## Output channel (K = 2)

| model | vocabulary | bits per token | word-layer coefficients | share of the model | 2-way head coefficients |
|---|---|---|---|---|---|
| pythia-70m | 50304 | 15.6 | 25,755,648 | 36.6% | 1,026 |
| pythia-160m | 50304 | 15.6 | 38,633,472 | 23.8% | 1,538 |
| pythia-410m | 50304 | 15.6 | 51,511,296 | 12.7% | 2,050 |
| pythia-1b | 50304 | 15.6 | 103,022,592 | 10.2% | 4,098 |
| pythia-1.4b | 50304 | 15.6 | 103,022,592 | 7.3% | 4,098 |
| pythia-2.8b | 50304 | 15.6 | 128,778,240 | 4.6% | 5,122 |
| pythia-6.9b | 50432 | 15.6 | 206,569,472 | 3.0% | 8,194 |
| pythia-12b | 50688 | 15.6 | 259,522,560 | 2.2% | 10,242 |
