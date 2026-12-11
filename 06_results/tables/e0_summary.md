# E0 results: shrink ratios from published GPT-3 (prompted) vs T5 (fine-tuned) tables

R = (GPT-3 size reaching the T5 accuracy) / (T5 size). log10 R = 2 means 100x smaller. '>' = GPT-3 never reached it (lower bound); '<' = GPT-3's smallest model already beat it (upper bound).
General curve = best prompting setting per size (conservative). Sizes: T5 60M, 220M, 770M, 3B, 11B.

| Task | Answer in input? | log10 R at T5 60M | 220M | 770M | 3B | 11B | median | Delta [90% CI] | delta [90% CI] |
|---|---|---|---|---|---|---|---|---|---|
| BoolQ | yes | 3.29 | >2.90 | >2.36 | >1.77 | >1.20 | 2.36 | 3.13 [2.98, 3.28] | 0.20 [0.10, 0.29] |
| CB | yes | 3.43 | >2.90 | >2.36 | >1.77 | >1.20 | 2.36 | 3.61 [2.65, 4.84] | 0.51 [-0.19, 1.90] |
| MultiRC | yes | 2.16 | >2.90 | >2.36 | >1.77 | >1.20 | 2.16 | 2.91 [2.64, 3.22] | 0.56 [0.38, 0.80] |
| RTE | yes | >3.46 | >2.90 | >2.36 | >1.77 | >1.20 | 2.36 | 3.43 [3.09, 3.87] | 0.18 [-0.15, 0.50] |
| ReCoRD | partial | <0.32 | -0.05 | 0.46 | >1.77 | >1.20 | 0.46 | -0.51 [-0.58, -0.44] | 0.52 [0.47, 0.57] |
| WiC | partial | >3.46 | >2.90 | >2.36 | >1.77 | >1.20 | 2.36 | not estimable: one curve never rises inside the size range | —  |
| COPA | no | <0.32 | 0.42 | 0.98 | 1.77 | >1.20 | 0.98 | 0.31 [-0.12, 0.58] | 0.77 [0.41, 1.22] |
| WSC | no | 2.17 | >2.90 | >2.36 | >1.77 | >1.20 | 2.17 | 3.19 [2.49, 5.09] | 0.00 [-0.60, 0.91] |

H1 check (exact permutation over all 70 splits of the 8 tasks into 4 + 4): mean median log10 R, answer-in-input tasks minus the others = 0.82 decades; one-sided p = 0.129.
Bounds are used at their bound values, which shrinks the gap between groups (conservative).
POST HOC (grouping chosen after seeing the data, so this is a hypothesis for E1, not a test): label-word tasks minus LM-native tasks (ReCoRD, COPA) = 1.58 decades; exact permutation p = 0.036 over 28 splits.
