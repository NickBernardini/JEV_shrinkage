#!/bin/bash
# Queue the E1 inference jobs (prompted zero- and 5-shot curves + probes) for one ladder. Run on the login node from
# ~/JEV_shrinkage once cluster/prefetch.sh has downloaded that ladder:
#   bash cluster/submit_infer.sh pythia      bash cluster/submit_infer.sh qwen25
# Two jobs per task (STAGE=base: zero-shot + probe; STAGE=k5: 5-shot), each 15-60 min on one H200.
# Every job may run in either GPU partition, whichever has a slot first: mit_preemptable (4 GPUs per user; a job can
# be stopped by the node's owners, is requeued, and resumes because every script skips models already done) or
# mit_normal_gpu (2 GPUs per user, often days of queue for H200s). 6 h is the normal partition's limit.
cd "$HOME/JEV_shrinkage" || exit 1
sub() {  # sub <task> <ladder> <stage> [suffix]
  sbatch -p mit_preemptable,mit_normal_gpu --requeue -t 06:00:00 -J "${3}_${1}_${2}" \
    --export=ALL,TASK=$1,LADDER=$2,STAGE=$3,SUFFIX=$4 cluster/e1_infer.sbatch
}
case "$1" in
  pythia)  # the controlled ladder, every task; Jev's benchmark first
    for s in base k5; do
      for t in typed_noul typed_all imdb boolq boolq_closed ag_news anli mmlu; do sub $t pythia $s; done
    done ;;
  qwen25)  # Qwen2.5 0.5B-14B: a ladder that knows facts, for the knowledge tasks (E2) and Jev's benchmark
    for s in base k5; do
      for t in typed_noul typed_all boolq_closed boolq mmlu; do sub $t qwen25 $s _qwen; done
    done ;;
  *) echo "usage: bash cluster/submit_infer.sh pythia|qwen25"; exit 1 ;;
esac
squeue -u "$USER" -o "%i %j %P %T %M %R"
