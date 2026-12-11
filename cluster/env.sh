# Sourced by every MIT Engaging (ORCD) job and helper script: Python environment, caches, working directory.
# The environment is built once by cluster/setup_env.sh (Python 3.11, versions pinned to the Mac's).
module load miniforge/25.11.0-0 >/dev/null 2>&1
source activate "$HOME/orcd/pool/envs/shrink" 2>/dev/null || conda activate "$HOME/orcd/pool/envs/shrink"
export HF_HOME="$HOME/orcd/pool/hf"          # models and datasets (1 TB pool; home is only 200 GB)
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# CPU threads = the CPUs Slurm gave the job. Without this, torch and OpenBLAS size their thread pools to the whole
# node (128 CPUs on a compute node, 448 on the login node) while the job may use only 8-16, and the probe's
# logistic-regression fit ran about 100x slower than on the Mac (LAB_LOG 2026-11-21, "Fix 2: CPU threads").
NT=${SLURM_CPUS_PER_TASK:-4}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT NUMEXPR_NUM_THREADS=$NT
cd "$HOME/JEV_shrinkage" || exit 1
E1=04_experiments/E1_student_ladder
CK="$HOME/orcd/pool/ckpt"                    # fine-tuned checkpoints (for E3)
offline() { export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1; }   # compute nodes: use only the prefetched cache
