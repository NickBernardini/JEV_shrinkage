#!/bin/bash
# Run on the LOGIN node (it has internet): download the models and datasets the cluster jobs use into $HF_HOME,
# so that compute jobs run offline.
#   bash cluster/prefetch.sh first > ~/orcd/pool/logs/prefetch_first.log 2>&1 &   # what ft_diag needs (minutes)
#   bash cluster/prefetch.sh rest  > ~/orcd/pool/logs/prefetch_rest.log 2>&1 &    # the other models (~100 GB)
source "$(dirname "$0")/env.sh"
if [ "$1" = "first" ]; then
  python scripts/prefetch_models.py EleutherAI/pythia-70m EleutherAI/pythia-160m
  python - <<'EOF'
# every task and split the jobs read, through the project's own loaders (so the cache holds exactly what is used)
import sys
sys.path.insert(0, ".")
from shrinklab import data
for task in ["typed_noul", "typed_all", "imdb", "ag_news", "boolq", "boolq_closed", "anli", "mmlu"]:
    for split in ["train", "val", "test"]:
        print(task, split, len(data.load_task(task, split)), flush=True)
EOF
else
  python scripts/prefetch_models.py EleutherAI/pythia-410m EleutherAI/pythia-1b EleutherAI/pythia-1.4b \
    EleutherAI/pythia-2.8b EleutherAI/pythia-6.9b EleutherAI/pythia-12b \
    Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B Qwen/Qwen2.5-7B Qwen/Qwen2.5-14B
fi
echo PREFETCH_DONE "$1"
