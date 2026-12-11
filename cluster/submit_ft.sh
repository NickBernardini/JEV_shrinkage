#!/bin/bash
# Queue the E1 fine-tuning jobs (decision curve) with the recipe chosen from cluster/ft_diag.sbatch.
# Run on the login node from ~/JEV_shrinkage (cluster/auto_ft.sbatch does this by itself after ft_diag):
#   bash cluster/submit_ft.sh "<recipe arguments for run_finetune.py>"      e.g.  bash cluster/submit_ft.sh "--epochs 3"
# Pythia 70M-1.4B on every task; Qwen2.5 0.5B/1.5B on the knowledge tasks and Jev's benchmark (config.json
# finetune_models). One job per task and ladder, each writing only to results_cluster<suffix>/parts/<task>_ft.
# Either GPU partition, whichever has a slot first (see submit_infer.sh).
cd "$HOME/JEV_shrinkage" || exit 1
export FT_ARGS="$1"
echo "recipe: $FT_ARGS"
sub() {  # sub <task> <ladder> [suffix]
  sbatch -p mit_preemptable,mit_normal_gpu --requeue -t 06:00:00 -J "ft_${1}_${2}" \
    --export=ALL,TASK=$1,LADDER=$2,SUFFIX=$3 cluster/e1_ft.sbatch
}
for t in typed_noul typed_all imdb anli boolq boolq_closed ag_news mmlu; do sub $t pythia; done
for t in typed_noul typed_all boolq_closed boolq mmlu; do sub $t qwen25 _qwen; done
squeue -u "$USER" -o "%i %j %P %T %M %R"
