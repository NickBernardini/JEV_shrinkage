#!/bin/bash
#SBATCH -J e3hor
#SBATCH -p mit_normal_gpu
#SBATCH -G h200:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/nickb9/orcd/pool/logs/%x-%j.out
# E3 decision horizon for one task and one reference model (04_experiments/E3_decision_horizon/README.md):
#   FAMILY=prompt   MODEL = the largest prompted Pythia clearly above chance on that task (from E1)
#   FAMILY=finetune MODEL = the saved fine-tuned decision model, e.g. $HOME/orcd/pool/ckpt/imdb/EleutherAI__pythia-1.4b
#   sbatch --export=ALL,TASK=imdb,MODEL=EleutherAI/pythia-6.9b,FAMILY=prompt cluster/e3_horizon.sbatch
# Writes only to E3_decision_horizon/results_cluster/parts/<task>_<family>; merge with scripts/merge_results.py.
source "$HOME/JEV_shrinkage/cluster/env.sh"; offline
nvidia-smi -L
R=04_experiments/E3_decision_horizon/results_cluster/parts/${TASK}_${FAMILY}
echo "task $TASK model $MODEL family $FAMILY results $R"
python 04_experiments/E3_decision_horizon/run_horizon.py --task $TASK --model "$MODEL" --family $FAMILY --results $R \
  || echo "STEP_FAILED horizon"
echo E3_DONE $TASK $FAMILY
