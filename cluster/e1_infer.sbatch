#!/bin/bash
#SBATCH -J e1inf
#SBATCH -p mit_normal_gpu
#SBATCH -G h200:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/nickb9/orcd/pool/logs/%x-%j.out
# E1 general curve and probes for one task over a whole ladder, in fp32 (Pythia-12B in fp32 = 48 GB, hence an H200).
#   STAGE=base  zero-shot prompt + linear probe        STAGE=k5  5-shot prompt
# Each (task, stage) job writes only to its own folder, results_cluster${SUFFIX}/parts/${TASK}_${STAGE}, so jobs
# running at the same time never append to the same file; scripts/merge_results.py joins the parts afterwards.
# Resumable: models already in that folder's summaries are skipped, so a requeued or resubmitted job continues.
#   sbatch --export=ALL,TASK=imdb,LADDER=pythia,STAGE=base cluster/e1_infer.sbatch
#   sbatch --export=ALL,TASK=boolq_closed,LADDER=qwen25,SUFFIX=_qwen,STAGE=k5 cluster/e1_infer.sbatch
source "$HOME/JEV_shrinkage/cluster/env.sh"; offline
nvidia-smi -L
STAGE=${STAGE:-base}
R=$E1/results_cluster${SUFFIX}/parts/${TASK}_${STAGE}
echo "task $TASK ladder $LADDER stage $STAGE results $R"
if [ "$STAGE" = base ]; then
  python $E1/run_prompt.py --task $TASK --ladder $LADDER --results $R --batch_size 16 --skip_done || echo "STEP_FAILED prompt"
  python $E1/run_probe.py --task $TASK --ladder $LADDER --results $R --batch_size 16 --skip_done || echo "STEP_FAILED probe"
else
  python $E1/run_prompt.py --task $TASK --ladder $LADDER --results $R --batch_size 8 --shots 5 --skip_done || echo "STEP_FAILED prompt_k5"
fi
echo E1INF_DONE $TASK $LADDER $STAGE
