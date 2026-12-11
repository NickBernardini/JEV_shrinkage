#!/bin/bash
#SBATCH -J e7depth
#SBATCH -p mit_normal_gpu
#SBATCH -G h200:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/nickb9/orcd/pool/logs/%x-%j.out
# E7 decision depth for one task over a whole ladder (04_experiments/E7_decision_depth/run_layer_sweep.py): a probe
# after every block, the first sufficient layer, MDL and label-efficiency curves. fp32 model, probes on the GPU.
# Each (task, model) writes only to results_cluster/parts/<task>_<model>; resumable (--skip_done skips finished models).
#   sbatch --export=ALL,TASK=boolq,LADDER=pythia cluster/e7_depth.sbatch
source "$HOME/JEV_shrinkage/cluster/env.sh"; offline
nvidia-smi -L
R=04_experiments/E7_decision_depth/results_cluster
echo "E7 task $TASK ladder $LADDER results $R"
python 04_experiments/E7_decision_depth/run_layer_sweep.py --task $TASK --ladder $LADDER --results $R --batch_size 16 \
  --skip_done || echo "STEP_FAILED e7"
echo E7_DONE $TASK $LADDER
