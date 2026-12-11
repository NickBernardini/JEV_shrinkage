#!/bin/bash
#SBATCH -J e9ctl
#SBATCH -p mit_normal_gpu
#SBATCH -G h200:1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 06:00:00
#SBATCH -o /home/nickb9/orcd/pool/logs/%x-%j.out
# E9 controls for one task (04_experiments/E9_controls/README.md):
#   STAGE=gen      generative fine-tuning of the whole language model, E1's fine-tuning sizes of LADDER
#   STAGE=chat     instruction-tuned Qwen2.5 0.5B-14B prompted through the chat format, zero-shot
#   STAGE=chat_k5  the same, 5-shot
# Each job writes only to its own folder results_cluster<suffix>/parts/<task>_<stage>; resumable (--skip_done).
#   sbatch --export=ALL,TASK=imdb,LADDER=pythia,STAGE=gen cluster/e9_controls.sbatch
#   sbatch --export=ALL,TASK=boolq,STAGE=chat_k5 cluster/e9_controls.sbatch
source "$HOME/JEV_shrinkage/cluster/env.sh"; offline
nvidia-smi -L
E9=04_experiments/E9_controls
case "$STAGE" in
  gen)
    R=$E9/results_cluster_gen${SUFFIX}/parts/${TASK}_gen
    echo "E9 gen task $TASK ladder $LADDER results $R"
    python $E9/run_finetune_gen.py --task $TASK --ladder $LADDER --results $R --grad_ckpt --skip_done \
      || echo "STEP_FAILED gen" ;;
  chat)
    R=$E9/results_cluster_instruct/parts/${TASK}_chat
    python $E9/run_prompt_chat.py --task $TASK --results $R --batch_size 16 --skip_done || echo "STEP_FAILED chat" ;;
  chat_k5)
    R=$E9/results_cluster_instruct/parts/${TASK}_chat_k5
    python $E9/run_prompt_chat.py --task $TASK --results $R --batch_size 8 --shots 5 --skip_done \
      || echo "STEP_FAILED chat_k5" ;;
  *) echo "unknown STAGE $STAGE"; exit 1 ;;
esac
echo E9_DONE $TASK $STAGE
