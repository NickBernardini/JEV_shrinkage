# E7 decision depth

l*: first block whose probe's VALIDATION accuracy is within 1 point of the last block's (no test-set selection). Test difference: acc(l*) - acc(last block) on the test items, 90% paired-bootstrap interval. R_depth: size of the whole model with a K-way head / size of the model cut after l*. In brackets: the stricter rules (validation then test confirmation; fixed-sequence on test), kept in depth_table.csv.

Rows marked 'at floor' have a last-layer probe within the noise of the floor (E1's rule): there l* means nothing.

| ladder | task | model | blocks | l* | l*/blocks | acc last | acc at l* | test difference [90%] | R_depth | (other rules) |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen25 | boolq | 0.5B | 24 | 13 | 0.54 | 0.669 | 0.699 | +0.029 [+0.011, +0.047] | 1.50 | (13; 13) |
| qwen25 | boolq | 1.5B | 28 | 16 | 0.57 | 0.763 | 0.755 | -0.008 [-0.023, +0.007] | 1.57 | (18; 18) |
| qwen25 | boolq | 3B | 36 | 24 | 0.67 | 0.804 | 0.805 | +0.002 [-0.013, +0.016] | 1.43 | (25; 25) |
| qwen25 | boolq | 7B | 28 | 18 | 0.64 | 0.857 | 0.845 | -0.013 [-0.026, -0.001] | 1.49 | (19; 19) |
| qwen25 | boolq | 14B | 48 | 30 | 0.62 | 0.876 | 0.879 | +0.003 [-0.008, +0.013] | 1.55 | (30; 32) |
| qwen25 | boolq_closed (at floor) | 0.5B | 24 | 0 | 0.00 | 0.617 | 0.622 | +0.004 [-0.015, +0.022] | 3.63 | (7; 24) |
| qwen25 | boolq_closed (at floor) | 1.5B | 28 | 0 | 0.00 | 0.635 | 0.622 | -0.013 [-0.035, +0.007] | 6.61 | (16; 22) |
| qwen25 | boolq_closed (at floor) | 3B | 36 | 12 | 0.33 | 0.640 | 0.617 | -0.024 [-0.044, -0.003] | 2.50 | (21; 36) |
| qwen25 | boolq_closed | 7B | 28 | 19 | 0.68 | 0.691 | 0.698 | +0.007 [-0.009, +0.024] | 1.42 | (19; 28) |
| qwen25 | boolq_closed | 14B | 48 | 29 | 0.60 | 0.732 | 0.732 | -0.001 [-0.018, +0.016] | 1.60 | (30; 47) |
| qwen25 | mmlu | 0.5B | 24 | 16 | 0.67 | 0.440 | 0.452 | +0.012 [-0.005, +0.029] | 1.32 | (16; 16) |
| qwen25 | mmlu | 1.5B | 28 | 21 | 0.75 | 0.561 | 0.551 | -0.010 [-0.026, +0.005] | 1.27 | (22; 28) |
| qwen25 | mmlu | 3B | 36 | 28 | 0.78 | 0.606 | 0.617 | +0.011 [-0.005, +0.028] | 1.25 | (28; 35) |
| qwen25 | mmlu | 7B | 28 | 21 | 0.75 | 0.655 | 0.645 | -0.010 [-0.027, +0.007] | 1.30 | (25; 28) |
| qwen25 | mmlu | 14B | 48 | 34 | 0.71 | 0.660 | 0.665 | +0.005 [-0.013, +0.024] | 1.38 | (37; 45) |
| qwen25 | typed_all | 0.5B | 24 | 15 | 0.62 | 0.644 | 0.661 | +0.017 [+0.001, +0.033] | 1.37 | (15; 24) |
| qwen25 | typed_all | 1.5B | 28 | 21 | 0.75 | 0.706 | 0.716 | +0.010 [-0.004, +0.025] | 1.27 | (21; 27) |
| qwen25 | typed_all | 3B | 36 | 24 | 0.67 | 0.716 | 0.691 | -0.025 [-0.040, -0.009] | 1.43 | (27; 33) |
| qwen25 | typed_all | 7B | 28 | 20 | 0.71 | 0.754 | 0.750 | -0.004 [-0.015, +0.009] | 1.36 | (27; 27) |
| qwen25 | typed_all | 14B | 48 | 34 | 0.71 | 0.750 | 0.757 | +0.008 [-0.004, +0.018] | 1.38 | (34; 30) |
| qwen25 | typed_noul | 0.5B | 24 | 2 | 0.08 | 0.715 | 0.723 | +0.008 [-0.022, +0.040] | 2.98 | (8; 22) |
| qwen25 | typed_noul | 1.5B | 28 | 18 | 0.64 | 0.775 | 0.767 | -0.008 [-0.042, +0.025] | 1.44 | (21; 26) |
| qwen25 | typed_noul | 3B | 36 | 27 | 0.75 | 0.807 | 0.798 | -0.008 [-0.033, +0.015] | 1.29 | (36; 36) |
| qwen25 | typed_noul | 7B | 28 | 7 | 0.25 | 0.818 | 0.760 | -0.058 [-0.090, -0.028] | 3.25 | (19; 19) |
| qwen25 | typed_noul | 14B | 48 | 33 | 0.69 | 0.830 | 0.823 | -0.007 [-0.025, +0.012] | 1.42 | (48; 48) |

Above the noise: 22 (model, task) pairs; test interval's lower end above -1 point in 8, above -2 points in 12. Median l*/blocks 0.67 (from 1B parameters up: 0.68); median R_depth 1.42.

## Labelled examples a last-layer probe needs to match the most accurate prompted model

| task | model | reference | reference acc | labels |
|---|---|---|---|---|
| boolq | 0.5B | prompt:Qwen/Qwen2.5-14B | 0.872 | >5000 |
| boolq | 0.5B | prompt_k5:Qwen/Qwen2.5-14B | 0.893 | >5000 |
| boolq | 1.5B | prompt:Qwen/Qwen2.5-14B | 0.872 | >5000 |
| boolq | 1.5B | prompt_k5:Qwen/Qwen2.5-14B | 0.893 | >5000 |
| boolq | 14B | prompt:Qwen/Qwen2.5-14B | 0.872 | 1313 |
| boolq | 14B | prompt_k5:Qwen/Qwen2.5-14B | 0.893 | >5000 |
| boolq | 3B | prompt:Qwen/Qwen2.5-14B | 0.872 | >5000 |
| boolq | 3B | prompt_k5:Qwen/Qwen2.5-14B | 0.893 | >5000 |
| boolq | 7B | prompt:Qwen/Qwen2.5-14B | 0.872 | >5000 |
| boolq | 7B | prompt_k5:Qwen/Qwen2.5-14B | 0.893 | >5000 |
| boolq_closed | 0.5B | prompt:Qwen/Qwen2.5-14B | 0.703 | >5000 |
| boolq_closed | 0.5B | prompt_k5:Qwen/Qwen2.5-14B | 0.731 | >5000 |
| boolq_closed | 1.5B | prompt:Qwen/Qwen2.5-14B | 0.703 | >5000 |
| boolq_closed | 1.5B | prompt_k5:Qwen/Qwen2.5-14B | 0.731 | >5000 |
| boolq_closed | 14B | prompt:Qwen/Qwen2.5-14B | 0.703 | 863 |
| boolq_closed | 14B | prompt_k5:Qwen/Qwen2.5-14B | 0.731 | 4640 |
| boolq_closed | 3B | prompt:Qwen/Qwen2.5-14B | 0.703 | >5000 |
| boolq_closed | 3B | prompt_k5:Qwen/Qwen2.5-14B | 0.731 | >5000 |
| boolq_closed | 7B | prompt:Qwen/Qwen2.5-14B | 0.703 | >5000 |
| boolq_closed | 7B | prompt_k5:Qwen/Qwen2.5-14B | 0.731 | >5000 |
| mmlu | 0.5B | prompt:Qwen/Qwen2.5-14B | 0.763 | >5000 |
| mmlu | 0.5B | prompt_k5:Qwen/Qwen2.5-14B | 0.766 | >5000 |
| mmlu | 1.5B | prompt:Qwen/Qwen2.5-14B | 0.763 | >5000 |
| mmlu | 1.5B | prompt_k5:Qwen/Qwen2.5-14B | 0.766 | >5000 |
| mmlu | 14B | prompt:Qwen/Qwen2.5-14B | 0.763 | >5000 |
| mmlu | 14B | prompt_k5:Qwen/Qwen2.5-14B | 0.766 | >5000 |
| mmlu | 3B | prompt:Qwen/Qwen2.5-14B | 0.763 | >5000 |
| mmlu | 3B | prompt_k5:Qwen/Qwen2.5-14B | 0.766 | >5000 |
| mmlu | 7B | prompt:Qwen/Qwen2.5-14B | 0.763 | >5000 |
| mmlu | 7B | prompt_k5:Qwen/Qwen2.5-14B | 0.766 | >5000 |
| typed_all | 0.5B | prompt:Qwen/Qwen2.5-14B | 0.576 | 1128 |
| typed_all | 0.5B | prompt_k5:Qwen/Qwen2.5-14B | 0.612 | 2198 |
| typed_all | 1.5B | prompt:Qwen/Qwen2.5-14B | 0.576 | 334 |
| typed_all | 1.5B | prompt_k5:Qwen/Qwen2.5-14B | 0.612 | 644 |
| typed_all | 14B | prompt:Qwen/Qwen2.5-14B | 0.576 | 97 |
| typed_all | 14B | prompt_k5:Qwen/Qwen2.5-14B | 0.612 | 126 |
| typed_all | 3B | prompt:Qwen/Qwen2.5-14B | 0.576 | 274 |
| typed_all | 3B | prompt_k5:Qwen/Qwen2.5-14B | 0.612 | 489 |
| typed_all | 7B | prompt:Qwen/Qwen2.5-14B | 0.576 | 110 |
| typed_all | 7B | prompt_k5:Qwen/Qwen2.5-14B | 0.612 | 165 |
| typed_noul | 0.5B | prompt:Qwen/Qwen2.5-14B | 0.617 | 62 |
| typed_noul | 0.5B | prompt_k5:Qwen/Qwen2.5-14B | 0.757 | >1494 |
| typed_noul | 1.5B | prompt:Qwen/Qwen2.5-14B | 0.617 | 43 |
| typed_noul | 1.5B | prompt_k5:Qwen/Qwen2.5-14B | 0.757 | 602 |
| typed_noul | 14B | prompt:Qwen/Qwen2.5-14B | 0.617 | 9 |
| typed_noul | 14B | prompt_k5:Qwen/Qwen2.5-14B | 0.757 | 107 |
| typed_noul | 3B | prompt:Qwen/Qwen2.5-14B | 0.617 | 35 |
| typed_noul | 3B | prompt_k5:Qwen/Qwen2.5-14B | 0.757 | 490 |
| typed_noul | 7B | prompt:Qwen/Qwen2.5-14B | 0.617 | 18 |
| typed_noul | 7B | prompt_k5:Qwen/Qwen2.5-14B | 0.757 | 249 |
