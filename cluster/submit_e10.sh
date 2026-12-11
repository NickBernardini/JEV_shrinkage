#!/bin/bash
# Queue E10 (input entropy): 13 models in 6 jobs, each running all 8 tasks. Run on the login node from
# ~/JEV_shrinkage. Either GPU partition, whichever has a slot first, as E1 (see submit_infer.sh).
#   bash cluster/submit_e10.sh          '<|endoftext|>' before each prompt -> results_cluster/
#   bash cluster/submit_e10.sh none     nothing before each prompt      -> results_cluster_nostart/
cd "$HOME/JEV_shrinkage" || exit 1
START=${1:-eos}
RES=results_cluster; [ "$START" = none ] && RES=results_cluster_nostart
sub() {  # sub <ladder> <part> <models...>
  local ladder=$1 part=$2; shift 2
  sbatch -p mit_preemptable,mit_normal_gpu --requeue -t 06:00:00 --exclude=node4301 -J "e10_${ladder}_${part}_${START}" \
    --export=ALL,LADDER=$ladder,PART=$part,START=$START,RES=$RES,MODELS="$*" cluster/e10_entropy.sbatch
}
sub pythia small EleutherAI/pythia-70m EleutherAI/pythia-160m EleutherAI/pythia-410m EleutherAI/pythia-1b EleutherAI/pythia-1.4b
sub pythia mid EleutherAI/pythia-2.8b EleutherAI/pythia-6.9b
sub pythia p12b EleutherAI/pythia-12b
sub qwen25 small Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B
sub qwen25 q7b Qwen/Qwen2.5-7B
sub qwen25 q14b Qwen/Qwen2.5-14B
squeue -u "$USER" -o "%i %j %P %T %M %R"
