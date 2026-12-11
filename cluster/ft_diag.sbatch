#!/bin/bash
#SBATCH -J ftdiag
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o /home/nickb9/orcd/pool/logs/%x-%j.out
# Which fine-tuning recipe makes a decision model at least as good as a linear probe on frozen features?
# (On the Mac, a random head learned only the per-question prior and LP-FT lost accuracy: LAB_LOG 2026-11-21.)
# Pythia-70M and 160M, typed_noul (noisy teacher labels, 1,494 train) and IMDB (clean labels, 5,000 train).
#   A random head, 3 epochs, lr {2e-5, 5e-5, 1e-4}      B LP-FT, 1 epoch, lr {3e-6, 1e-5}
#   C LP-FT + frozen layer norms, lr {1e-5, 3e-5}        D LP-FT, 3 epochs, lr {3e-6, 1e-5}
#   E LP-FT with LoRA r=16 (adapters start at zero, so training starts exactly at the probe), lr {1e-4, 3e-4}
# plus the linear probe itself (reference). Submit from ~/JEV_shrinkage:  sbatch cluster/ft_diag.sbatch
source "$HOME/JEV_shrinkage/cluster/env.sh"; offline
nvidia-smi -L
R=$E1/results_ftdiag
M="EleutherAI/pythia-70m EleutherAI/pythia-160m"
for T in typed_noul imdb; do
  python $E1/run_probe.py --task $T --models $M --results $R/probe --batch_size 32 --skip_done
  python $E1/run_finetune.py --task $T --models $M --results $R/A_random_3ep --no_lp_init --epochs 3 --lrs 2e-5 5e-5 1e-4 --skip_done
  python $E1/run_finetune.py --task $T --models $M --results $R/B_lpft_1ep --lrs 3e-6 1e-5 --skip_done
  python $E1/run_finetune.py --task $T --models $M --results $R/C_lpft_frozen_norms --freeze_norms --lrs 1e-5 3e-5 --skip_done
  python $E1/run_finetune.py --task $T --models $M --results $R/D_lpft_3ep --epochs 3 --lrs 3e-6 1e-5 --skip_done
  python $E1/run_finetune.py --task $T --models $M --results $R/E_lpft_lora16 --lora_r 16 --lrs 1e-4 3e-4 --skip_done
done
echo FTDIAG_DONE
