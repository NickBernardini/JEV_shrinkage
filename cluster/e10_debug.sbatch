#!/bin/bash
#SBATCH -J e10dbg
#SBATCH -p mit_normal_gpu
#SBATCH -G h200:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o /home/nickb9/orcd/pool/logs/%x-%j.out
source "$HOME/JEV_shrinkage/cluster/env.sh"; offline
nvidia-smi -L
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "NO_CUDA on $(hostname)"; exit 1; }
python 04_experiments/E10_input_entropy/debug_bos.py
