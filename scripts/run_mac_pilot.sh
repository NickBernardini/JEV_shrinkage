#!/bin/zsh
# SUPERSEDED (2026-11-21 18:45) by scripts/run_mac_pilot_tasks.sh, which runs task by task with the fp32/fp16 settings.
# E1 Mac pilot (started 2026-11-21): the controlled ladder on Nick's Mac (Apple M3, 8 GB, MPS, bf16 inference).
# Smaller than the planned GPU run: 2,000 train / 300 val / 1,000 test items per task (typed_noul: 1,494 / 306 / 600),
# Pythia 70M-1.4B prompted and probed; fine-tuning only where it fits in memory (see FT_* below).
# Resumable: every step skips models already in the summary files, so just start it again after an interruption.
#
#   caffeinate -i zsh scripts/run_mac_pilot.sh > 05_process/logs/mac_pilot.log 2>&1 &
#
# Results: 04_experiments/E1_student_ladder/results_mac_pilot/ ; analysis: analyze.py --results <that folder>.

cd "$(dirname "$0")/.." || exit 1
PY=~/Desktop/JEV/.venv/bin/python
E1=04_experiments/E1_student_ladder
R=$E1/results_mac_pilot
CK=$E1/checkpoints_mac_pilot
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1

TASKS=(typed_noul boolq boolq_closed ag_news imdb)          # Jev's task first, then the E2 pair, then reading tasks
SMALL=(EleutherAI/pythia-70m EleutherAI/pythia-160m EleutherAI/pythia-410m)
BIG=(EleutherAI/pythia-1b EleutherAI/pythia-1.4b)
FT_FULL=(EleutherAI/pythia-70m EleutherAI/pythia-160m)       # full fine-tuning (fp32) fits up to 160M in 8 GB
FT_LORA=(EleutherAI/pythia-70m EleutherAI/pythia-160m EleutherAI/pythia-410m)  # LoRA r=32 (+ head), same tasks
DATA=(--n_train 2000 --n_val 300 --n_test 1000)

step() { echo "=== $(date '+%H:%M:%S') $*"; }

# Stage 1: general curve + probes, small models (fast)
for t in $TASKS; do
  step "prompt+probe small $t"
  $PY $E1/run_prompt.py --task $t --models $SMALL --n_test 1000 --results $R --skip_done
  $PY $E1/run_probe.py --task $t --models $SMALL $DATA --results $R --skip_done
done

# Stage 2: decision curve, fine-tuned small models
for t in $TASKS; do
  step "finetune full $t"
  $PY $E1/run_finetune.py --task $t --models $FT_FULL $DATA --batch_size 8 --lrs 5e-5 1e-4 \
      --results $R --save_dir $CK --skip_done
  step "finetune lora $t"
  $PY $E1/run_finetune.py --task $t --models $FT_LORA $DATA --batch_size 8 --lora_r 32 --dtype float32 \
      --results $R/lora --skip_done
done

# Stage 3: general curve + probes, 1B and 1.4B (slow: about 1-2 h per task for IMDB)
for t in $TASKS; do
  step "prompt+probe big $t"
  $PY $E1/run_prompt.py --task $t --models $BIG --n_test 1000 --results $R --skip_done
  $PY $E1/run_probe.py --task $t --models $BIG $DATA --results $R --skip_done
done
step "done"
