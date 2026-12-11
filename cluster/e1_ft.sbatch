#!/bin/bash
#SBATCH -J e1ft
#SBATCH -p mit_normal_gpu
#SBATCH -G h200:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/nickb9/orcd/pool/logs/%x-%j.out
# E1 decision curve: fine-tuned decision models for one task over a ladder's fine-tuning sizes (config.json
# finetune_models), in fp32, saving the selected model of each size for E3. Resumable (--skip_done).
# Writes only to results_cluster${SUFFIX}/parts/${TASK}_ft (see e1_infer.sbatch for why each job has its own folder).
#   sbatch --export=ALL,TASK=imdb,LADDER=pythia cluster/e1_ft.sbatch
# FT_ARGS carries the fine-tuning recipe chosen by cluster/ft_diag.sbatch (see 05_process/LAB_LOG.md).
source "$HOME/JEV_shrinkage/cluster/env.sh"; offline
nvidia-smi -L
R=$E1/results_cluster${SUFFIX}/parts/${TASK}_ft
echo "task $TASK ladder $LADDER results $R recipe: ${FT_ARGS}"
python $E1/run_finetune.py --task $TASK --ladder $LADDER --results $R --save_dir $CK --grad_ckpt --skip_done ${FT_ARGS} \
  || echo "STEP_FAILED finetune"
echo E1FT_DONE $TASK $LADDER
