# E0b results: shrinkage on typed-decisions from published leaderboard numbers

Frontier = best accuracy of any listed model at or below a size. Sizes as stated by the sources (unchecked). log10 R in decades, with ratio and 90% bootstrap interval. Prior (ignores input) = 0.470; teacher self-agreement (ceiling) = 0.735; Jev 1.13.0 = 0.727.

| target accuracy | prompted size | general-decision size | specialist size | R_total | R_format | R_task |
|---|---|---|---|---|---|---|
| 0.550 | 3.12B | 0.94B | 0.02B | 2.19 (155x) [2.12, 2.24] | 0.52 (3x) [0.42, 0.60] | 1.67 (47x) [1.59, 1.74] |
| 0.600 | 4.39B | 1.42B | 0.03B | 2.24 (173x) [2.09, 2.38] | 0.49 (3x) [0.37, 0.62] | 1.75 (56x) [1.63, 1.86] |
| 0.650 | 8.52B | 2.55B | 0.04B | 2.28 (193x) [2.12, 2.42] | 0.52 (3x) [0.42, 0.72] | 1.76 (58x) [1.56, 1.86] |
| 0.700 | 16.53B | 3.47B | 0.08B | 2.33 (215x) [2.19, 2.47] | 0.68 (5x) [0.60, 0.85] | 1.65 (45x) [1.49, 1.72] |
| 0.727 | 23.65B | 3.79B | 0.10B | 2.36 (228x) [2.20, 2.46] | 0.79 (6x) [0.63, 0.88] | 1.56 (37x) [1.43, 1.69] |
| 0.735 | 26.29B | 3.90B | 0.11B | 2.37 (232x) [2.20, 2.42] | 0.83 (7x) [0.51, 0.87] | 1.54 (34x) [1.43, 1.78] |

**Jev 1.13.0 (0.727) as an effective size** (never its real size, which is not public): prompted-general frontier 23.6B; general-decision frontier 3.8B; specialist frontier 104M.
Caveats: families mix architectures, pretraining and generations; most rows are reported by their creators; specialists above 0.735 are learning the teacher's quirks (card). Step-version ratios are in e0b_ratios.csv.
