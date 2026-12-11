#!/bin/zsh
# After the E1 Mac pilot: E3 decision horizons and E6 calibration on its outputs, then the full analysis.
#
#   caffeinate -i zsh scripts/run_mac_post_pilot.sh >> 05_process/logs/mac_post_pilot.log 2>&1 &
#
# E3: for each task, the largest prompted model on the Mac (Pythia-1.4B, fp16, checked) and the saved fully
# fine-tuned 160M decision model; 500 test items; inputs cut to their first 0, 4, 8, ..., 256 tokens.
# E6: calibration metrics and their slopes against size, for every family of the pilot (no new model runs).
# Resumable in the sense that each step is cheap to repeat; E3 appends to its summary, so delete
# 04_experiments/E3_decision_horizon/results_mac_pilot/horizon_summary.csv before a full rerun.

cd "$(dirname "$0")/.." || exit 1
PY=~/Desktop/JEV/.venv/bin/python
E1=04_experiments/E1_student_ladder
R=$E1/results_mac_pilot
CK=$E1/checkpoints_mac_pilot
HZ=04_experiments/E3_decision_horizon/results_mac_pilot
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1
step() { echo "=== $(date '+%Y-%m-%d %H:%M:%S') $*"; }

TASKS=(${@:-typed_noul typed_all boolq ag_news imdb})
for t in $TASKS; do
  step "E3 $t: prompted Pythia-1.4B (fp16)"
  $PY 04_experiments/E3_decision_horizon/run_horizon.py --task $t --model EleutherAI/pythia-1.4b --family prompt \
      --dtype float16 --n_test 500 --results $HZ
  if [[ -d $CK/$t/EleutherAI__pythia-160m ]]; then
    step "E3 $t: fine-tuned Pythia-160M"
    $PY 04_experiments/E3_decision_horizon/run_horizon.py --task $t --model $CK/$t/EleutherAI__pythia-160m \
        --family finetune --n_test 500 --results $HZ
  fi
done
step "E6 calibration"
$PY 04_experiments/E6_calibration/run_calibration.py --e1_results $R --out 04_experiments/E6_calibration/results_mac_pilot --B 200
step "E1 analysis, all tasks (with H3 from E3)"
$PY $E1/analyze.py --results $R --B 200 --horizon $HZ/horizon_summary.csv
step "post-pilot done"
