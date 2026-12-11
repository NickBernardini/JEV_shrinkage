#!/bin/bash
#SBATCH -J autoft
#SBATCH -p mit_preemptable
#SBATCH --requeue
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o /home/nickb9/orcd/pool/logs/%x-%j.out
# Runs by itself once ft_diag has ended, so nobody has to be logged in:
#   sbatch --dependency=afterany:<ft_diag job id> cluster/auto_ft.sbatch
# Picks the fine-tuning recipe with the fixed rule in cluster/pick_recipe.py, then queues the fine-tuning jobs
# (cluster/submit_ft.sh). A CPU-only job; it only reads two small tables and calls sbatch.
source "$HOME/JEV_shrinkage/cluster/env.sh"
python cluster/pick_recipe.py || { echo "AUTOFT_NO_RECIPE"; exit 1; }
bash cluster/submit_ft.sh "$(cat $E1/results_ftdiag/ft_args.txt)"
echo AUTOFT_DONE
