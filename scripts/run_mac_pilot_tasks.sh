#!/bin/zsh
# E1 Mac pilot, task by task. Usage (resumable: restart the same command after any interruption):
#
#   caffeinate -i zsh scripts/run_mac_pilot_tasks.sh typed_noul typed_all boolq boolq_closed ag_news imdb \
#       >> 05_process/logs/mac_pilot.log 2>&1 &
#
# Per task, in order: prompt + probe 70M-410M; full fine-tuning 70M/160M (LP-FT: head from the linear probe, then
# one epoch, batch 16, lr from config.json {1e-5, 3e-5}); prompt + probe 1B/1.4B. Then, after all tasks, 5-shot
# prompts for every task (second version of the general curve). LoRA was dropped on 2026-11-21 (too slow here).
# Items: 2,000 train / 300 val / 1,000 test (typed_all: 2,000 test = the whole benchmark test set; typed_noul has
# only 1,494 / 306 / 600). Precision: fp32, except 1B/1.4B in fp16 (fp32 does not fit in 8 GB at 1.4B; for
# Pythia-1B, fp16 vs fp32 differed by at most 0.010 in log-probability and gave 32/32 identical answers, while at
# 70M-410M fp16 is not exact, so those stay fp32). Gradient checkpointing in fine-tuning (identical gradients,
# checked; it only saves memory). Fine-tuned 70M/160M models are saved for E3.

cd "$(dirname "$0")/.." || exit 1
PY=~/Desktop/JEV/.venv/bin/python
E1=04_experiments/E1_student_ladder
R=$E1/results_mac_pilot
CK=$E1/checkpoints_mac_pilot
export TOKENIZERS_PARALLELISM=false PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1

SMALL=(EleutherAI/pythia-70m EleutherAI/pythia-160m EleutherAI/pythia-410m)
BIG=(EleutherAI/pythia-1b EleutherAI/pythia-1.4b)
FT_FULL=(EleutherAI/pythia-70m EleutherAI/pythia-160m)

step() { echo "=== $(date '+%Y-%m-%d %H:%M:%S') $*"; }
ntest() { [[ $1 == typed_all ]] && echo 2000 || echo 1000; }

for t in "$@"; do
  NT=$(ntest $t)
  DATA=(--n_train 2000 --n_val 300 --n_test $NT)
  step "$t: prompt + probe, 70M-410M (n_test $NT)"
  $PY $E1/run_prompt.py --task $t --models $SMALL --n_test $NT --results $R --skip_done
  $PY $E1/run_probe.py --task $t --models $SMALL $DATA --results $R --skip_done
  step "$t: full fine-tuning (LP-FT), 70M and 160M"
  $PY $E1/run_finetune.py --task $t --models $FT_FULL $DATA --grad_ckpt --results $R --save_dir $CK --skip_done
  step "$t: prompt + probe, 1B and 1.4B (fp16)"
  $PY $E1/run_prompt.py --task $t --models $BIG --n_test $NT --results $R --skip_done --dtype float16
  $PY $E1/run_probe.py --task $t --models $BIG $DATA --results $R --skip_done --dtype float16
done

for t in "$@"; do
  NT=$(ntest $t)
  step "$t: 5-shot prompts, 70M-1.4B"
  $PY $E1/run_prompt.py --task $t --models $SMALL --n_test $NT --shots 5 --results $R --skip_done
  $PY $E1/run_prompt.py --task $t --models $BIG --n_test $NT --shots 5 --results $R --skip_done --dtype float16
done
step "tasks done: $*"
