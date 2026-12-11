#!/bin/bash
#SBATCH -J e10ent
#SBATCH -p mit_normal_gpu
#SBATCH -G h200:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/nickb9/orcd/pool/logs/%x-%j.out
# E10: Shannon entropy of the test inputs (code lengths) under the models MODELS (space-separated) of LADDER, all 8
# tasks, fp32 with eager attention on one GPU (04_experiments/E10_input_entropy/README.md). Each job writes only to
# results_cluster/parts/<LADDER>_<PART>; resumable (--skip_done).
#   sbatch --export=ALL,LADDER=pythia,PART=p12b,MODELS=EleutherAI/pythia-12b cluster/e10_entropy.sbatch
# START=none (with RES=results_cluster_nostart): nothing before the prompt instead of '<|endoftext|>'.
source "$HOME/JEV_shrinkage/cluster/env.sh"; offline
nvidia-smi -L
# Stop if torch cannot use the GPU (on 2026-11-29 node4301 showed an H200 but CUDA failed to initialise, and the
# job silently ran on the CPU).
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "NO_CUDA on $(hostname)"; exit 1; }
E10=04_experiments/E10_input_entropy
R=$E10/${RES:-results_cluster}/parts/${LADDER}_${PART}
echo "E10 ladder $LADDER models $MODELS start ${START:-eos} results $R"
python $E10/run_input_entropy.py --ladder $LADDER --models $MODELS --results $R --start ${START:-eos} --skip_done \
  || echo STEP_FAILED
echo E10_DONE $LADDER $PART
