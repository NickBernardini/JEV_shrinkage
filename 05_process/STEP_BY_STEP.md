# Step by step: from nothing to the paper's figures

Run every command from the project root (`JEV_shrinkage/`). Someone new should be able to reproduce everything from
this page alone. Times are for an A100 unless stated.

## 0. Environment

**On Nick's Mac** (no GPU needed for steps 1, 2 and 7–9): the round-1 virtual environment already has every package.
```bash
cd ~/Desktop/JEV_shrinkage
PY=~/Desktop/JEV/.venv/bin/python          # Python 3.11 with torch, transformers, datasets, scikit-learn, matplotlib
```
**Fresh machine or Colab:**
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt      # Colab: pip install -r requirements.txt
PY=python
```
On Colab, put the folder on Google Drive or clone the public repository, then `%cd` into it. Set a Hugging Face cache
on Drive (`export HF_HOME=/content/drive/MyDrive/hf`) so models download once.

## 1. Smoke test (2 minutes, laptop, offline)
```bash
$PY scripts/smoke_test.py
```
Must end with `SMOKE TEST PASSED`. It checks the maths (curve fit, head factor, metrics) and runs every script on tiny
random models with cached IMDB data.

## 2. E0: published tables (1 minute, laptop)
```bash
$PY 04_experiments/E0_published_tables/run_e0.py
```
Writes `04_experiments/E0_published_tables/results/` and copies the summary and figures to `06_results/`.
E0b, the same on the typed-decisions leaderboard (seconds):
```bash
$PY 04_experiments/E0_published_tables/run_e0b.py
```

## 2b. E1 Mac pilot (the Mac's own GPU; runs for hours, resumable)
```bash
caffeinate -i zsh scripts/run_mac_pilot_tasks.sh typed_noul typed_all boolq boolq_closed ag_news imdb \
    >> 05_process/logs/mac_pilot.log 2>&1 &
grep -E "^===|^\[" 05_process/logs/mac_pilot.log | tail      # progress
$PY 04_experiments/E1_student_ladder/analyze.py --B 200 --results 04_experiments/E1_student_ladder/results_mac_pilot
```
2,000 / 300 / 1,000 items per task; Pythia 70M–1.4B prompted and probed, full fine-tuning 70M/160M, LoRA 70M–410M
(what fits in 8 GB). Keep the Mac plugged in with the lid open. Restarting the same command resumes.
Stopped on 2026-11-21 at 20:35 (too slow on 8 GB); the cluster (2c) runs the full design instead.

## 2c. E1 on MIT Engaging (what was actually run, 2026-11-21; replaces steps 3–6)
Details, limits and why each choice: `cluster/README.md`. From the Mac, after `ssh orcd-login` (password + Duo):
```bash
rsync -az --exclude __pycache__ --exclude checkpoints_mac_pilot --exclude 01_literature/pdfs \
    ~/Desktop/JEV_shrinkage/ orcd-login:JEV_shrinkage/          # code only
ssh orcd-login                                                    # then, on the cluster:
cd ~/JEV_shrinkage
bash cluster/setup_env.sh; bash cluster/prefetch.sh first; bash cluster/prefetch.sh rest   # once
sbatch cluster/ft_diag.sbatch                                     # fine-tuning recipe test -> job id J
sbatch --dependency=afterany:J cluster/auto_ft.sbatch             # picks the recipe, queues fine-tuning (fixed rule)
bash cluster/submit_infer.sh pythia; bash cluster/submit_infer.sh qwen25   # prompt (0/5-shot) + probe jobs
squeue -u $USER; grep -l STEP_FAILED ~/orcd/pool/logs/*.out       # progress; failed steps
python scripts/merge_results.py 04_experiments/E1_student_ladder/results_cluster \
    04_experiments/E1_student_ladder/results_cluster_qwen         # after all jobs
```
Then copy back: `rsync -az orcd-login:JEV_shrinkage/04_experiments/E1_student_ladder/results_cluster* \
04_experiments/E1_student_ladder/` (and `results_ftdiag`), and analyse on the Mac (step 7 with `--results`).
5,000 / 1,000 / 2,000 items per task; Pythia 70M–12B and Qwen2.5 0.5B–14B in fp32 on H200s.
What was run on 2026-11-22 after the jobs, in order (Mac unless noted):
```bash
$PY scripts/merge_results.py 04_experiments/E1_student_ladder/results_cluster 04_experiments/E1_student_ladder/results_cluster_qwen
$PY 04_experiments/E1_student_ladder/analyze.py --results 04_experiments/E1_student_ladder/results_cluster_qwen --B 500
# cluster: E3 reference models (prompted Pythia-12B where it is above chance; fine-tuned 1.4B checkpoints)
#   sbatch -p mit_preemptable,mit_normal_gpu --requeue -t 02:00:00 --export=ALL,TASK=imdb,MODEL=EleutherAI/pythia-12b,FAMILY=prompt cluster/e3_horizon.sbatch
#   sbatch ... --export=ALL,TASK=imdb,MODEL=$HOME/orcd/pool/ckpt/imdb/EleutherAI__pythia-1.4b,FAMILY=finetune cluster/e3_horizon.sbatch
rsync -az orcd-login:JEV_shrinkage/04_experiments/E3_decision_horizon/results_cluster 04_experiments/E3_decision_horizon/
$PY scripts/merge_results.py 04_experiments/E3_decision_horizon/results_cluster
$PY 04_experiments/E1_student_ladder/analyze.py --results 04_experiments/E1_student_ladder/results_cluster --B 500 \
    --horizon 04_experiments/E3_decision_horizon/results_cluster/horizon_summary.csv
$PY 04_experiments/E6_calibration/run_calibration.py --e1_results 04_experiments/E1_student_ladder/results_cluster --out 04_experiments/E6_calibration/results_cluster
$PY 04_experiments/E6_calibration/run_calibration.py --e1_results 04_experiments/E1_student_ladder/results_cluster_qwen --out 04_experiments/E6_calibration/results_cluster_qwen
$PY scripts/collect_results.py                                    # copies the final outputs into 06_results/
```

## 3. E1 tier 1 (GPU; about 2–3 GPU-hours per task)
```bash
for T in imdb ag_news boolq boolq_closed; do
  $PY 04_experiments/E1_student_ladder/run_prompt.py   --task $T --ladder pythia
  $PY 04_experiments/E1_student_ladder/run_prompt.py   --task $T --ladder pythia --shots 5
  $PY 04_experiments/E1_student_ladder/run_probe.py    --task $T --ladder pythia
  $PY 04_experiments/E1_student_ladder/run_finetune.py --task $T --ladder pythia --save_dir /content/drive/MyDrive/ckpt
done
```
If a 12B model does not fit, run the ladder up to 6.9B with `--models` and note it in the lab log. Copy
`04_experiments/E1_student_ladder/results/` back to the Mac after each task (it is small: CSVs and npz files).

## 4. E1 tier 2 and the strong ladder for knowledge tasks (GPU)
```bash
for T in anli mmlu; do                       # Pythia: expected near chance on MMLU; that is itself a result
  $PY 04_experiments/E1_student_ladder/run_prompt.py   --task $T --ladder pythia
  $PY 04_experiments/E1_student_ladder/run_probe.py    --task $T --ladder pythia
  $PY 04_experiments/E1_student_ladder/run_finetune.py --task $T --ladder pythia
done
R=04_experiments/E1_student_ladder/results_qwen
for T in mmlu boolq_closed boolq; do
  $PY 04_experiments/E1_student_ladder/run_prompt.py   --task $T --ladder qwen25 --results $R
  $PY 04_experiments/E1_student_ladder/run_probe.py    --task $T --ladder qwen25 --results $R
  $PY 04_experiments/E1_student_ladder/run_finetune.py --task $T --ladder qwen25 --results $R
done
```

## 5. E3: decision horizon (GPU, inference; about 10 minutes per task and model)
```bash
for T in imdb ag_news boolq boolq_closed; do
  $PY 04_experiments/E3_decision_horizon/run_horizon.py --task $T --model EleutherAI/pythia-6.9b --family prompt
  $PY 04_experiments/E3_decision_horizon/run_horizon.py --task $T --model /content/drive/MyDrive/ckpt/$T/EleutherAI__pythia-1.4b --family finetune
done
```

## 6. typed-decisions (`LocalLLaMA/typed-decisions`, loaders ready)
Tasks `typed_noul` (yes/no questions only) and `typed_all` (all 2,000 test decisions, options A–E masked per
question). Repeat step 3 with `--task typed_noul` and `--task typed_all`.

## 7. Analysis: the law, its decomposition and the cross-task tests (laptop)
```bash
$PY 04_experiments/E1_student_ladder/analyze.py --B 500
$PY 04_experiments/E1_student_ladder/analyze.py --B 500 --results 04_experiments/E1_student_ladder/results_qwen
```
Read `results/analysis/cross_task.md` first, then `law_fits.csv`.

## 8. E6: calibration along the ladder (laptop)
```bash
$PY 04_experiments/E6_calibration/run_calibration.py
```

## 9. Paper figures and tables
Copy the final versions into `06_results/` (E0 does this itself):
`curves_<task>.png`, `law_fits.csv`, `cross_task.md`, E6 `summary.md`, E3 `horizon_summary.csv`. The paper (`07_paper/`)
cites only files in `06_results/`.

## 10. Colab notebook (course requirement)
`notebooks/colab_small_experiment.ipynb` runs E0 and a 3-size IMDB version of E1 in about 20 minutes on a free T4.
Edit its source `notebooks/colab_small_experiment.py`, then regenerate:
```bash
~/Desktop/JEV/.venv/bin/jupytext --to ipynb notebooks/colab_small_experiment.py -o notebooks/colab_small_experiment.ipynb
```
Set `REPO_URL` in the first code cell once the folder is pushed to a public repository.
