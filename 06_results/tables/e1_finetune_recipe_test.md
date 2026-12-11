# Fine-tuning recipe diagnostic (cluster/ft_diag.sbatch)

Validation / test accuracy at each recipe's selected learning rate. Probe = best layer on validation.

| recipe | typed_noul 70m | typed_noul 160m | imdb 70m | imdb 160m | mean val | mean test |
|---|---|---|---|---|---|---|
| linear probe (reference) | 0.758 / 0.718 | 0.729 / 0.708 | 0.801 / 0.789 | 0.845 / 0.850 | | |
| A_random_3ep | 0.709 / 0.713 @ 5e-05 | 0.771 / 0.790 @ 2e-05 | 0.881 / 0.877 @ 5e-05 | 0.900 / 0.899 @ 2e-05 | 0.815 | 0.820 |
| B_lpft_1ep | 0.693 / 0.680 @ 3e-06 (init 0.735) | 0.660 / 0.620 @ 3e-06 (init 0.716) | 0.833 / 0.840 @ 1e-05 (init 0.773) | 0.905 / 0.905 @ 1e-05 (init 0.817) | 0.773 | 0.761 |
| C_lpft_frozen_norms | 0.657 / 0.622 @ 3e-05 (init 0.735) | 0.703 / 0.677 @ 3e-05 (init 0.716) | 0.852 / 0.866 @ 3e-05 (init 0.773) | 0.902 / 0.905 @ 1e-05 (init 0.817) | 0.778 | 0.767 |
| D_lpft_3ep | 0.771 / 0.743 @ 3e-06 (init 0.735) | 0.725 / 0.712 @ 1e-05 (init 0.716) | 0.863 / 0.871 @ 1e-05 (init 0.773) | 0.909 / 0.903 @ 3e-06 (init 0.817) | 0.817 | 0.807 |
| E_lpft_lora16 | 0.673 / 0.628 @ 0.0003 (init 0.735) | 0.663 / 0.663 @ 0.0001 (init 0.716) | 0.818 / 0.836 @ 0.0003 (init 0.773) | 0.874 / 0.880 @ 0.0003 (init 0.817) | 0.757 | 0.752 |

**Chosen: D_lpft_3ep** (mean validation accuracy 0.817; rule in cluster/pick_recipe.py).
Learning rates for the main runs (full fine-tuning): below_200M: 2.7e-06, 5.5e-06, 1.1e-05; below_600M: 2.1e-06, 4.1e-06, 8.2e-06; above_600M: 1e-06, 2.1e-06, 4.1e-06
Arguments: `--epochs 3 --grid 04_experiments/E1_student_ladder/results_ftdiag/recipe.json`
