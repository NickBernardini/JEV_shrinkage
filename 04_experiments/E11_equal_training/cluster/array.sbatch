#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH --signal=B:USR1@240
#SBATCH --requeue
#SBATCH -o /home/nickb9/orcd/pool/logs/%x-%A_%a.out
#SBATCH --open-mode=append
# Overnight E11-E13 runs (2026-11-29): array task i runs line i+1 of the job list $LIST (path relative to
# ~/JEV_shrinkage). Every command is resumable: rerunning it continues where it stopped (records.jsonl, checkpoints).
# 30 min limit so that the scheduler can backfill the jobs (6 h jobs: estimated start Dec 3; 1 h: ~7:00; 30 min: ~4:20).
# 4 min before the limit the script gets USR1: python is told to stop (SIGTERM: it saves a training checkpoint at the
# next step and exits), then the task requeues itself and later resumes.
#   sbatch -p mit_preemptable,mit_normal_gpu --gres=gpu:1 --exclude=<slow or small GPUs, node4301> -J e11mvs --array=0-11 --export=ALL,LIST=<list> array.sbatch
# GPU: any of H100, H200, B200, RTX PRO 6000 (fp32 with TF32 off computes the same on all of them); the 1.5B/1.4B jobs
# H200, B200 or RTX PRO 6000 only (memory). Exclusion lists: ~/e11_exclude_hostlist.txt, ~/e11_exclude_big_hostlist.txt
source "$HOME/JEV_shrinkage/cluster/env.sh"; offline
export E11_MODELS="$HOME/orcd/pool/ckpt/e11"
python -c "import torch, sys; ok = torch.cuda.is_available(); print('cuda', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 3)" \
  || { echo "NO_GPU on $(hostname)"; exit 3; }
CMD=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
echo "$(date) $(hostname) task $SLURM_ARRAY_TASK_ID (restart ${SLURM_RESTART_COUNT:-0}): $CMD"
requeue() {
  echo "$(date) time limit near: stopping and requeueing"
  kill -TERM "$PID" 2>/dev/null
  for i in $(seq 1 200); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  exit 0
}
trap requeue USR1
( eval "exec $CMD" ) &   # exec: $! is python itself, so the TERM above reaches it
PID=$!
wait "$PID"
rc=$?
echo "$(date) EXIT $rc"
exit $rc
