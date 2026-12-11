#!/bin/bash
# Overnight status at a glance (run on the login node): queue, last result line of every task, failures.
#   bash ~/JEV_shrinkage/04_experiments/E11_equal_training/cluster/status.sh
date
echo "== running"; squeue -u "$USER" -t R -o "%.18i %.10j %.10M %.12N" | tail -n +2
echo "== pending"; squeue -u "$USER" -t PD -h -o "%j %r" | sort | uniq -c
cd ~/orcd/pool/logs || exit 1
echo "== finished commands (E11_DONE / BASE_DONE / E12_DONE / E13_*_DONE)"
grep -l -E "E11_DONE|BASE_DONE|E12_DONE|E13_LAYERS_DONE|E13_RETENTION_DONE" e11*.out e12*.out e13*.out 2>/dev/null | wc -l
echo "== errors"
grep -l -E "Traceback|Error|NO_GPU|EXIT [1-9]" e11*.out e12*.out e13*.out 2>/dev/null | while read -r f; do
  echo "-- $f"; grep -E "Traceback|Error|NO_GPU|EXIT [1-9]" "$f" | grep -v "CANCELLED AT" | tail -3
done
echo "== results so far (test accuracy)"
grep -h -E "chosen learning rate|: validation accuracy .*test accuracy|\(HELD OUT\)|: test accuracy" e11*.out e12*.out 2>/dev/null \
  | sed -e 's/^\[//' | sort -u | tail -60
