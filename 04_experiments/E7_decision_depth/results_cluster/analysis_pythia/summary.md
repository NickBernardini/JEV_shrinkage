# E7 decision depth

l*: first block whose probe's VALIDATION accuracy is within 1 point of the last block's (no test-set selection). Test difference: acc(l*) - acc(last block) on the test items, 90% paired-bootstrap interval. R_depth: size of the whole model with a K-way head / size of the model cut after l*. In brackets: the stricter rules (validation then test confirmation; fixed-sequence on test), kept in depth_table.csv.

Rows marked 'at floor' have a last-layer probe within the noise of the floor (E1's rule): there l* means nothing.

| ladder | task | model | blocks | l* | l*/blocks | acc last | acc at l* | test difference [90%] | R_depth | (other rules) |
|---|---|---|---|---|---|---|---|---|---|---|
| pythia | ag_news | 70m | 6 | 3 | 0.50 | 0.867 | 0.842 | -0.025 [-0.038, -0.011] | 1.27 | (6; 6) |
| pythia | ag_news | 160m | 12 | 4 | 0.33 | 0.864 | 0.866 | +0.003 [-0.011, +0.015] | 1.85 | (8; 8) |
| pythia | ag_news | 410m | 24 | 16 | 0.67 | 0.895 | 0.890 | -0.004 [-0.015, +0.005] | 1.40 | (22; 21) |
| pythia | ag_news | 1b | 16 | 4 | 0.25 | 0.899 | 0.883 | -0.016 [-0.028, -0.005] | 2.98 | (14; 14) |
| pythia | ag_news | 1.4b | 24 | 20 | 0.83 | 0.904 | 0.896 | -0.008 [-0.015, -0.002] | 1.18 | (22; 22) |
| pythia | ag_news | 2.8b | 32 | 18 | 0.56 | 0.897 | 0.895 | -0.002 [-0.011, +0.006] | 1.71 | (20; 24) |
| pythia | ag_news | 6.9b | 32 | 6 | 0.19 | 0.905 | 0.882 | -0.023 [-0.035, -0.012] | 4.70 | (21; 21) |
| pythia | ag_news | 12b | 36 | 12 | 0.33 | 0.913 | 0.891 | -0.022 [-0.034, -0.011] | 2.87 | (22; 21) |
| pythia | anli (at floor) | 70m | 6 | 0 | 0.00 | 0.358 | 0.341 | -0.018 [-0.038, +0.003] | 1.73 | (6; 6) |
| pythia | anli (at floor) | 160m | 12 | 0 | 0.00 | 0.331 | 0.341 | +0.011 [-0.012, +0.033] | 3.20 | (1; 1) |
| pythia | anli (at floor) | 410m | 24 | 1 | 0.04 | 0.353 | 0.366 | +0.013 [-0.011, +0.037] | 5.52 | (6; 19) |
| pythia | anli (at floor) | 1b | 16 | 3 | 0.19 | 0.372 | 0.365 | -0.007 [-0.029, +0.016] | 3.58 | (10; 16) |
| pythia | anli (at floor) | 1.4b | 24 | 2 | 0.08 | 0.376 | 0.355 | -0.021 [-0.046, +0.004] | 6.44 | (17; 23) |
| pythia | anli | 2.8b | 32 | 0 | 0.00 | 0.389 | 0.341 | -0.048 [-0.071, -0.024] | 20.55 | (14; 31) |
| pythia | anli (at floor) | 6.9b | 32 | 0 | 0.00 | 0.383 | 0.341 | -0.042 [-0.065, -0.018] | 32.19 | (10; 32) |
| pythia | anli (at floor) | 12b | 36 | 3 | 0.08 | 0.374 | 0.361 | -0.013 [-0.036, +0.010] | 9.63 | (6; 30) |
| pythia | boolq (at floor) | 70m | 6 | 1 | 0.17 | 0.616 | 0.633 | +0.018 [-0.003, +0.037] | 1.55 | (1; 6) |
| pythia | boolq (at floor) | 160m | 12 | 1 | 0.08 | 0.619 | 0.643 | +0.025 [+0.007, +0.044] | 2.71 | (1; 1) |
| pythia | boolq (at floor) | 410m | 24 | 1 | 0.04 | 0.639 | 0.638 | -0.002 [-0.022, +0.019] | 5.52 | (4; 22) |
| pythia | boolq (at floor) | 1b | 16 | 1 | 0.06 | 0.650 | 0.633 | -0.017 [-0.039, +0.004] | 5.92 | (6; 16) |
| pythia | boolq | 1.4b | 24 | 7 | 0.29 | 0.662 | 0.656 | -0.006 [-0.025, +0.013] | 2.88 | (9; 9) |
| pythia | boolq | 2.8b | 32 | 9 | 0.28 | 0.687 | 0.670 | -0.017 [-0.037, +0.002] | 3.16 | (13; 28) |
| pythia | boolq | 6.9b | 32 | 4 | 0.12 | 0.677 | 0.649 | -0.028 [-0.049, -0.009] | 6.57 | (10; 31) |
| pythia | boolq | 12b | 36 | 9 | 0.25 | 0.723 | 0.699 | -0.024 [-0.043, -0.004] | 3.75 | (14; 36) |
| pythia | boolq_closed (at floor) | 70m | 6 | 0 | 0.00 | 0.626 | 0.622 | -0.004 [-0.019, +0.010] | 1.73 | (6; 6) |
| pythia | boolq_closed (at floor) | 160m | 12 | 0 | 0.00 | 0.615 | 0.622 | +0.006 [-0.010, +0.024] | 3.20 | (1; 12) |
| pythia | boolq_closed (at floor) | 410m | 24 | 0 | 0.00 | 0.635 | 0.622 | -0.014 [-0.033, +0.005] | 6.87 | (17; 24) |
| pythia | boolq_closed (at floor) | 1b | 16 | 0 | 0.00 | 0.619 | 0.622 | +0.003 [-0.017, +0.021] | 8.82 | (9; 15) |
| pythia | boolq_closed (at floor) | 1.4b | 24 | 2 | 0.08 | 0.611 | 0.626 | +0.015 [-0.004, +0.035] | 6.44 | (2; 21) |
| pythia | boolq_closed (at floor) | 2.8b | 32 | 0 | 0.00 | 0.610 | 0.622 | +0.011 [-0.009, +0.030] | 20.55 | (0; 29) |
| pythia | boolq_closed (at floor) | 6.9b | 32 | 0 | 0.00 | 0.621 | 0.622 | +0.001 [-0.020, +0.021] | 32.19 | (29; 29) |
| pythia | boolq_closed (at floor) | 12b | 36 | 0 | 0.00 | 0.631 | 0.622 | -0.009 [-0.032, +0.011] | 44.64 | (31; 36) |
| pythia | imdb | 70m | 6 | 2 | 0.33 | 0.797 | 0.788 | -0.009 [-0.025, +0.006] | 1.39 | (4; 4) |
| pythia | imdb | 160m | 12 | 5 | 0.42 | 0.818 | 0.814 | -0.004 [-0.018, +0.011] | 1.67 | (6; 6) |
| pythia | imdb | 410m | 24 | 13 | 0.54 | 0.896 | 0.902 | +0.006 [-0.005, +0.016] | 1.64 | (13; 13) |
| pythia | imdb | 1b | 16 | 10 | 0.62 | 0.907 | 0.911 | +0.004 [-0.005, +0.013] | 1.50 | (10; 10) |
| pythia | imdb | 1.4b | 24 | 11 | 0.46 | 0.915 | 0.927 | +0.011 [+0.001, +0.022] | 2.00 | (11; 10) |
| pythia | imdb | 2.8b | 32 | 11 | 0.34 | 0.932 | 0.903 | -0.029 [-0.039, -0.018] | 2.66 | (15; 15) |
| pythia | imdb | 6.9b | 32 | 12 | 0.38 | 0.927 | 0.931 | +0.004 [-0.005, +0.013] | 2.54 | (12; 11) |
| pythia | imdb | 12b | 36 | 15 | 0.42 | 0.948 | 0.943 | -0.005 [-0.013, +0.002] | 2.33 | (17; 17) |
| pythia | mmlu (at floor) | 70m | 6 | 3 | 0.50 | 0.246 | 0.287 | +0.041 [+0.021, +0.061] | 1.27 | (3; 6) |
| pythia | mmlu (at floor) | 160m | 12 | 0 | 0.00 | 0.240 | 0.244 | +0.004 [-0.015, +0.023] | 3.20 | (1; 12) |
| pythia | mmlu (at floor) | 410m | 24 | 0 | 0.00 | 0.249 | 0.244 | -0.004 [-0.026, +0.018] | 6.87 | (3; 21) |
| pythia | mmlu (at floor) | 1b | 16 | 0 | 0.00 | 0.264 | 0.244 | -0.019 [-0.040, +0.001] | 8.82 | (5; 16) |
| pythia | mmlu (at floor) | 1.4b | 24 | 2 | 0.08 | 0.257 | 0.269 | +0.011 [-0.009, +0.033] | 6.44 | (2; 24) |
| pythia | mmlu (at floor) | 2.8b | 32 | 0 | 0.00 | 0.247 | 0.244 | -0.003 [-0.026, +0.020] | 20.55 | (4; 32) |
| pythia | mmlu (at floor) | 6.9b | 32 | 1 | 0.03 | 0.283 | 0.246 | -0.037 [-0.059, -0.015] | 16.30 | (32; 32) |
| pythia | mmlu (at floor) | 12b | 36 | 0 | 0.00 | 0.255 | 0.244 | -0.010 [-0.032, +0.011] | 44.64 | (2; 36) |
| pythia | typed_all | 70m | 6 | 4 | 0.67 | 0.597 | 0.608 | +0.011 [-0.007, +0.029] | 1.16 | (4; 4) |
| pythia | typed_all | 160m | 12 | 4 | 0.33 | 0.588 | 0.581 | -0.007 [-0.028, +0.014] | 1.85 | (8; 8) |
| pythia | typed_all | 410m | 24 | 9 | 0.38 | 0.630 | 0.620 | -0.010 [-0.029, +0.009] | 2.15 | (10; 23) |
| pythia | typed_all | 1b | 16 | 9 | 0.56 | 0.641 | 0.632 | -0.009 [-0.026, +0.009] | 1.63 | (11; 16) |
| pythia | typed_all | 1.4b | 24 | 6 | 0.25 | 0.647 | 0.624 | -0.024 [-0.041, -0.006] | 3.24 | (11; 17) |
| pythia | typed_all | 2.8b | 32 | 5 | 0.16 | 0.653 | 0.617 | -0.037 [-0.055, -0.018] | 5.07 | (14; 31) |
| pythia | typed_all | 6.9b | 32 | 5 | 0.16 | 0.655 | 0.625 | -0.030 [-0.048, -0.013] | 5.48 | (12; 17) |
| pythia | typed_all | 12b | 36 | 8 | 0.22 | 0.672 | 0.648 | -0.024 [-0.040, -0.006] | 4.17 | (14; 30) |
| pythia | typed_noul | 70m | 6 | 1 | 0.17 | 0.727 | 0.725 | -0.002 [-0.040, +0.035] | 1.55 | (3; 5) |
| pythia | typed_noul | 160m | 12 | 1 | 0.08 | 0.717 | 0.717 | +0.000 [-0.035, +0.037] | 2.71 | (6; 8) |
| pythia | typed_noul | 410m | 24 | 2 | 0.08 | 0.770 | 0.725 | -0.045 [-0.077, -0.013] | 4.61 | (24; 24) |
| pythia | typed_noul | 1b | 16 | 3 | 0.19 | 0.783 | 0.733 | -0.050 [-0.082, -0.020] | 3.58 | (16; 16) |
| pythia | typed_noul | 1.4b | 24 | 3 | 0.12 | 0.778 | 0.755 | -0.023 [-0.053, +0.007] | 5.16 | (24; 24) |
| pythia | typed_noul | 2.8b | 32 | 1 | 0.03 | 0.777 | 0.715 | -0.062 [-0.095, -0.032] | 12.76 | (14; 32) |
| pythia | typed_noul | 6.9b | 32 | 4 | 0.12 | 0.772 | 0.788 | +0.017 [-0.013, +0.045] | 6.57 | (12; 32) |
| pythia | typed_noul | 12b | 36 | 4 | 0.11 | 0.782 | 0.757 | -0.025 [-0.058, +0.007] | 7.63 | (27; 33) |

Above the noise: 37 (model, task) pairs; test interval's lower end above -1 point in 5, above -2 points in 12. Median l*/blocks 0.29 (from 1B parameters up: 0.25); median R_depth 2.71.

## Labelled examples a last-layer probe needs to match the most accurate prompted model

| task | model | reference | reference acc | labels |
|---|---|---|---|---|
| ag_news | 1.4b | prompt:EleutherAI/pythia-1.4b | 0.520 | <=8 |
| ag_news | 1.4b | prompt_k5:EleutherAI/pythia-2.8b | 0.611 | 11 |
| ag_news | 12b | prompt:EleutherAI/pythia-1.4b | 0.520 | <=8 |
| ag_news | 12b | prompt_k5:EleutherAI/pythia-2.8b | 0.611 | <=8 |
| ag_news | 160m | prompt:EleutherAI/pythia-1.4b | 0.520 | 11 |
| ag_news | 160m | prompt_k5:EleutherAI/pythia-2.8b | 0.611 | 16 |
| ag_news | 1b | prompt:EleutherAI/pythia-1.4b | 0.520 | <=8 |
| ag_news | 1b | prompt_k5:EleutherAI/pythia-2.8b | 0.611 | 9 |
| ag_news | 2.8b | prompt:EleutherAI/pythia-1.4b | 0.520 | 8 |
| ag_news | 2.8b | prompt_k5:EleutherAI/pythia-2.8b | 0.611 | 14 |
| ag_news | 410m | prompt:EleutherAI/pythia-1.4b | 0.520 | <=8 |
| ag_news | 410m | prompt_k5:EleutherAI/pythia-2.8b | 0.611 | 10 |
| ag_news | 6.9b | prompt:EleutherAI/pythia-1.4b | 0.520 | <=8 |
| ag_news | 6.9b | prompt_k5:EleutherAI/pythia-2.8b | 0.611 | 13 |
| ag_news | 70m | prompt:EleutherAI/pythia-1.4b | 0.520 | 8 |
| ag_news | 70m | prompt_k5:EleutherAI/pythia-2.8b | 0.611 | 14 |
| anli | 1.4b | prompt:EleutherAI/pythia-70m | 0.368 | 2513 |
| anli | 1.4b | prompt_k5:EleutherAI/pythia-70m | 0.345 | <=8 |
| anli | 12b | prompt:EleutherAI/pythia-70m | 0.368 | 855 |
| anli | 12b | prompt_k5:EleutherAI/pythia-70m | 0.345 | 72 |
| anli | 160m | prompt:EleutherAI/pythia-70m | 0.368 | >5000 |
| anli | 160m | prompt_k5:EleutherAI/pythia-70m | 0.345 | 23 |
| anli | 1b | prompt:EleutherAI/pythia-70m | 0.368 | 4368 |
| anli | 1b | prompt_k5:EleutherAI/pythia-70m | 0.345 | <=8 |
| anli | 2.8b | prompt:EleutherAI/pythia-70m | 0.368 | 1619 |
| anli | 2.8b | prompt_k5:EleutherAI/pythia-70m | 0.345 | 23 |
| anli | 410m | prompt:EleutherAI/pythia-70m | 0.368 | >5000 |
| anli | 410m | prompt_k5:EleutherAI/pythia-70m | 0.345 | 94 |
| anli | 6.9b | prompt:EleutherAI/pythia-70m | 0.368 | 1613 |
| anli | 6.9b | prompt_k5:EleutherAI/pythia-70m | 0.345 | <=8 |
| anli | 70m | prompt:EleutherAI/pythia-70m | 0.368 | 4757 |
| anli | 70m | prompt_k5:EleutherAI/pythia-70m | 0.345 | 12 |
| boolq | 1.4b | prompt:EleutherAI/pythia-12b | 0.641 | 2435 |
| boolq | 1.4b | prompt_k5:EleutherAI/pythia-12b | 0.661 | 4938 |
| boolq | 12b | prompt:EleutherAI/pythia-12b | 0.641 | 566 |
| boolq | 12b | prompt_k5:EleutherAI/pythia-12b | 0.661 | 1033 |
| boolq | 160m | prompt:EleutherAI/pythia-12b | 0.641 | >5000 |
| boolq | 160m | prompt_k5:EleutherAI/pythia-12b | 0.661 | >5000 |
| boolq | 1b | prompt:EleutherAI/pythia-12b | 0.641 | 4096 |
| boolq | 1b | prompt_k5:EleutherAI/pythia-12b | 0.661 | >5000 |
| boolq | 2.8b | prompt:EleutherAI/pythia-12b | 0.641 | 1550 |
| boolq | 2.8b | prompt_k5:EleutherAI/pythia-12b | 0.661 | 2600 |
| boolq | 410m | prompt:EleutherAI/pythia-12b | 0.641 | >5000 |
| boolq | 410m | prompt_k5:EleutherAI/pythia-12b | 0.661 | >5000 |
| boolq | 6.9b | prompt:EleutherAI/pythia-12b | 0.641 | 1632 |
| boolq | 6.9b | prompt_k5:EleutherAI/pythia-12b | 0.661 | 2734 |
| boolq | 70m | prompt:EleutherAI/pythia-12b | 0.641 | >5000 |
| boolq | 70m | prompt_k5:EleutherAI/pythia-12b | 0.661 | >5000 |
| boolq_closed | 1.4b | prompt:EleutherAI/pythia-1b | 0.622 | >5000 |
| boolq_closed | 1.4b | prompt_k5:EleutherAI/pythia-70m | 0.619 | >5000 |
| boolq_closed | 12b | prompt:EleutherAI/pythia-1b | 0.622 | 3187 |
| boolq_closed | 12b | prompt_k5:EleutherAI/pythia-70m | 0.619 | 2862 |
| boolq_closed | 160m | prompt:EleutherAI/pythia-1b | 0.622 | >5000 |
| boolq_closed | 160m | prompt_k5:EleutherAI/pythia-70m | 0.619 | 3978 |
| boolq_closed | 1b | prompt:EleutherAI/pythia-1b | 0.622 | >5000 |
| boolq_closed | 1b | prompt_k5:EleutherAI/pythia-70m | 0.619 | 4910 |
| boolq_closed | 2.8b | prompt:EleutherAI/pythia-1b | 0.622 | >5000 |
| boolq_closed | 2.8b | prompt_k5:EleutherAI/pythia-70m | 0.619 | >5000 |
| boolq_closed | 410m | prompt:EleutherAI/pythia-1b | 0.622 | 2875 |
| boolq_closed | 410m | prompt_k5:EleutherAI/pythia-70m | 0.619 | 2518 |
| boolq_closed | 6.9b | prompt:EleutherAI/pythia-1b | 0.622 | >5000 |
| boolq_closed | 6.9b | prompt_k5:EleutherAI/pythia-70m | 0.619 | 4735 |
| boolq_closed | 70m | prompt:EleutherAI/pythia-1b | 0.622 | 4024 |
| boolq_closed | 70m | prompt_k5:EleutherAI/pythia-70m | 0.619 | 2922 |
| imdb | 1.4b | prompt:EleutherAI/pythia-12b | 0.924 | >5000 |
| imdb | 1.4b | prompt_k5:EleutherAI/pythia-12b | 0.925 | >5000 |
| imdb | 12b | prompt:EleutherAI/pythia-12b | 0.924 | 13 |
| imdb | 12b | prompt_k5:EleutherAI/pythia-12b | 0.925 | 14 |
| imdb | 160m | prompt:EleutherAI/pythia-12b | 0.924 | >5000 |
| imdb | 160m | prompt_k5:EleutherAI/pythia-12b | 0.925 | >5000 |
| imdb | 1b | prompt:EleutherAI/pythia-12b | 0.924 | >5000 |
| imdb | 1b | prompt_k5:EleutherAI/pythia-12b | 0.925 | >5000 |
| imdb | 2.8b | prompt:EleutherAI/pythia-12b | 0.924 | 595 |
| imdb | 2.8b | prompt_k5:EleutherAI/pythia-12b | 0.925 | 682 |
| imdb | 410m | prompt:EleutherAI/pythia-12b | 0.924 | >5000 |
| imdb | 410m | prompt_k5:EleutherAI/pythia-12b | 0.925 | >5000 |
| imdb | 6.9b | prompt:EleutherAI/pythia-12b | 0.924 | 244 |
| imdb | 6.9b | prompt_k5:EleutherAI/pythia-12b | 0.925 | 323 |
| imdb | 70m | prompt:EleutherAI/pythia-12b | 0.924 | >5000 |
| imdb | 70m | prompt_k5:EleutherAI/pythia-12b | 0.925 | >5000 |
| mmlu | 1.4b | prompt:EleutherAI/pythia-2.8b | 0.267 | >5000 |
| mmlu | 1.4b | prompt_k5:EleutherAI/pythia-2.8b | 0.274 | >5000 |
| mmlu | 12b | prompt:EleutherAI/pythia-2.8b | 0.267 | >5000 |
| mmlu | 12b | prompt_k5:EleutherAI/pythia-2.8b | 0.274 | >5000 |
| mmlu | 160m | prompt:EleutherAI/pythia-2.8b | 0.267 | >5000 |
| mmlu | 160m | prompt_k5:EleutherAI/pythia-2.8b | 0.274 | >5000 |
| mmlu | 1b | prompt:EleutherAI/pythia-2.8b | 0.267 | >5000 |
| mmlu | 1b | prompt_k5:EleutherAI/pythia-2.8b | 0.274 | >5000 |
| mmlu | 2.8b | prompt:EleutherAI/pythia-2.8b | 0.267 | >5000 |
| mmlu | 2.8b | prompt_k5:EleutherAI/pythia-2.8b | 0.274 | >5000 |
| mmlu | 410m | prompt:EleutherAI/pythia-2.8b | 0.267 | >5000 |
| mmlu | 410m | prompt_k5:EleutherAI/pythia-2.8b | 0.274 | >5000 |
| mmlu | 6.9b | prompt:EleutherAI/pythia-2.8b | 0.267 | 3052 |
| mmlu | 6.9b | prompt_k5:EleutherAI/pythia-2.8b | 0.274 | 4096 |
| mmlu | 70m | prompt:EleutherAI/pythia-2.8b | 0.267 | >5000 |
| mmlu | 70m | prompt_k5:EleutherAI/pythia-2.8b | 0.274 | >5000 |
| typed_all | 1.4b | prompt:EleutherAI/pythia-1.4b | 0.388 | 17 |
| typed_all | 1.4b | prompt_k5:EleutherAI/pythia-1b | 0.386 | 17 |
| typed_all | 12b | prompt:EleutherAI/pythia-1.4b | 0.388 | 17 |
| typed_all | 12b | prompt_k5:EleutherAI/pythia-1b | 0.386 | 17 |
| typed_all | 160m | prompt:EleutherAI/pythia-1.4b | 0.388 | 13 |
| typed_all | 160m | prompt_k5:EleutherAI/pythia-1b | 0.386 | 9 |
| typed_all | 1b | prompt:EleutherAI/pythia-1.4b | 0.388 | 17 |
| typed_all | 1b | prompt_k5:EleutherAI/pythia-1b | 0.386 | 16 |
| typed_all | 2.8b | prompt:EleutherAI/pythia-1.4b | 0.388 | 14 |
| typed_all | 2.8b | prompt_k5:EleutherAI/pythia-1b | 0.386 | 14 |
| typed_all | 410m | prompt:EleutherAI/pythia-1.4b | 0.388 | 15 |
| typed_all | 410m | prompt_k5:EleutherAI/pythia-1b | 0.386 | 15 |
| typed_all | 6.9b | prompt:EleutherAI/pythia-1.4b | 0.388 | 16 |
| typed_all | 6.9b | prompt_k5:EleutherAI/pythia-1b | 0.386 | 15 |
| typed_all | 70m | prompt:EleutherAI/pythia-1.4b | 0.388 | 12 |
| typed_all | 70m | prompt_k5:EleutherAI/pythia-1b | 0.386 | 11 |
| typed_noul | 1.4b | prompt:EleutherAI/pythia-70m | 0.645 | 94 |
| typed_noul | 1.4b | prompt_k5:EleutherAI/pythia-70m | 0.598 | 42 |
| typed_noul | 12b | prompt:EleutherAI/pythia-70m | 0.645 | 56 |
| typed_noul | 12b | prompt_k5:EleutherAI/pythia-70m | 0.598 | 36 |
| typed_noul | 160m | prompt:EleutherAI/pythia-70m | 0.645 | 220 |
| typed_noul | 160m | prompt_k5:EleutherAI/pythia-70m | 0.598 | 51 |
| typed_noul | 1b | prompt:EleutherAI/pythia-70m | 0.645 | 119 |
| typed_noul | 1b | prompt_k5:EleutherAI/pythia-70m | 0.598 | 41 |
| typed_noul | 2.8b | prompt:EleutherAI/pythia-70m | 0.645 | 60 |
| typed_noul | 2.8b | prompt_k5:EleutherAI/pythia-70m | 0.598 | 22 |
| typed_noul | 410m | prompt:EleutherAI/pythia-70m | 0.645 | 63 |
| typed_noul | 410m | prompt_k5:EleutherAI/pythia-70m | 0.598 | 15 |
| typed_noul | 6.9b | prompt:EleutherAI/pythia-70m | 0.645 | 54 |
| typed_noul | 6.9b | prompt_k5:EleutherAI/pythia-70m | 0.598 | 34 |
| typed_noul | 70m | prompt:EleutherAI/pythia-70m | 0.645 | 173 |
| typed_noul | 70m | prompt_k5:EleutherAI/pythia-70m | 0.598 | 58 |
