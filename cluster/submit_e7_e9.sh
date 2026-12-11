#!/bin/bash
# Queue the E7 decision-depth jobs and the E9 control jobs (run on the login node from ~/JEV_shrinkage):
#   bash cluster/submit_e7_e9.sh depth     E7: Pythia (8 tasks) and Qwen2.5 (5 tasks), one job per task and ladder
#   bash cluster/submit_e7_e9.sh gen       E9 generative fine-tuning: Pythia 70M-1.4B (8 tasks), Qwen2.5 0.5B/1.5B (5)
#   bash cluster/submit_e7_e9.sh chat      E9 instruction-tuned Qwen2.5, zero- and 5-shot (5 tasks); needs the
#                                          Instruct models in the cache (scripts/prefetch_models.py on the login node)
# Either GPU partition, whichever has a slot first, as E1 (see submit_infer.sh).
cd "$HOME/JEV_shrinkage" || exit 1
QWEN_TASKS="typed_noul typed_all boolq_closed boolq mmlu"
PYTHIA_TASKS="typed_noul typed_all imdb boolq boolq_closed ag_news anli mmlu"
sub() {  # sub <job name> <sbatch file> <exports>
  sbatch -p mit_preemptable,mit_normal_gpu --requeue -t 06:00:00 -J "$1" --export=ALL,$3 "$2"
}
case "$1" in
  depth)
    for t in $PYTHIA_TASKS; do sub "e7_${t}_pythia" cluster/e7_depth.sbatch TASK=$t,LADDER=pythia; done
    for t in $QWEN_TASKS; do sub "e7_${t}_qwen" cluster/e7_depth.sbatch TASK=$t,LADDER=qwen25; done ;;
  gen)
    for t in $PYTHIA_TASKS; do sub "gen_${t}_pythia" cluster/e9_controls.sbatch TASK=$t,LADDER=pythia,STAGE=gen; done
    for t in $QWEN_TASKS; do
      sub "gen_${t}_qwen" cluster/e9_controls.sbatch TASK=$t,LADDER=qwen25,STAGE=gen,SUFFIX=_qwen
    done ;;
  chat)
    for s in chat chat_k5; do
      for t in $QWEN_TASKS; do sub "${s}_${t}" cluster/e9_controls.sbatch TASK=$t,STAGE=$s; done
    done ;;
  *) echo "usage: bash cluster/submit_e7_e9.sh depth|gen|chat"; exit 1 ;;
esac
squeue -u "$USER" -o "%i %j %P %T %M %R"
