#!/bin/zsh
# Waits until the E1 Mac pilot writes "tasks done:" to its log (checked every 5 minutes), then runs
# scripts/run_mac_post_pilot.sh (E3, E6, full analysis). If the pilot dies before finishing, this keeps waiting:
# restart the pilot and the watcher fires when it completes.
#   nohup zsh scripts/watch_then_post_pilot.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/.." || exit 1
LOG=05_process/logs/mac_pilot.log
start=$(( $(wc -l < $LOG) + 1 ))
echo "=== $(date '+%Y-%m-%d %H:%M:%S') watcher started (pilot log from line $start)" >> 05_process/logs/mac_post_pilot.log
while true; do
  sleep 300
  if tail -n +$start $LOG | grep -q "tasks done:"; then
    caffeinate -i zsh scripts/run_mac_post_pilot.sh >> 05_process/logs/mac_post_pilot.log 2>&1
    break
  fi
done
