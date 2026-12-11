# Running the study on MIT Engaging (ORCD)

Set up 2026-11-21. The Mac reaches the cluster through one SSH "control channel": Nick logs in once
(`ssh orcd-login`, Kerberos password + Duo); for 8 hours afterwards other `ssh`/`rsync` commands to `orcd-login`
reuse that connection (entry in the Mac's `~/.ssh/config`; ORCD docs: accessing-orcd/control-channels).

| Where | What |
|---|---|
| `~/JEV_shrinkage` (cluster home, 200 GB quota) | the project, synced from the Mac with `rsync` (code only, no results) |
| `~/orcd/pool/envs/shrink` (1 TB pool) | Python 3.11 environment, versions pinned to the Mac's (`cluster/setup_env.sh`) |
| `~/orcd/pool/hf` | Hugging Face cache: models and datasets (`cluster/prefetch.sh`, on the login node, which has internet) |
| `~/orcd/pool/ckpt` | fine-tuned checkpoints (for E3) |
| `~/orcd/pool/logs` | job logs (`<job name>-<job id>.out`) |

**Jobs** (submit from `~/JEV_shrinkage`; every job sources `cluster/env.sh` and runs offline):
* `cluster/ft_diag.sbatch`: which fine-tuning recipe beats a linear probe (Pythia-70M/160M, typed_noul and IMDB).
* `cluster/e1_infer.sbatch` with `TASK`, `LADDER`, `STAGE` (`base` = zero-shot prompt + probe, `k5` = 5-shot prompt):
  Pythia 70M–12B or Qwen2.5 0.5B–14B, fp32 on one H200. `bash cluster/submit_infer.sh pythia|qwen25` queues them all.
* `cluster/e1_ft.sbatch` with `TASK`, `LADDER`, `FT_ARGS`: fine-tuned curve, 70M–1.4B (Qwen2.5 0.5B/1.5B).
  `cluster/auto_ft.sbatch` (submitted with `--dependency=afterany:<ft_diag job>`) picks `FT_ARGS` with the fixed rule
  in `cluster/pick_recipe.py` and runs `cluster/submit_ft.sh`, so the fine-tuning starts without anyone logged in.
* `cluster/e3_horizon.sbatch` with `TASK`, `MODEL`, `FAMILY`: decision horizon (E3), after E1 has chosen the
  reference models.

**One folder per job.** Each job writes only to `results_cluster<suffix>/parts/<task>_<stage>` (stage `base`, `k5` or
`ft`), because several nodes appending to one CSV on a network file system can lose rows. After the jobs:
`python scripts/merge_results.py 04_experiments/E1_student_ladder/results_cluster` rebuilds the summaries and the
`preds/` tree at the top of `results_cluster/`, which is what `analyze.py --results ...` reads.

**CPU threads.** `env.sh` sets `OMP_NUM_THREADS` etc. to the CPUs Slurm gave the job, and `models.fit_probe` caps the
thread pools the same way. Without this, torch and OpenBLAS sized their pools to the whole node (128 CPUs) inside
a 16-CPU allocation, and the probe's logistic regression ran about 100 times slower than on the Mac
(`scripts/bench_probe_threads.py` times it).

**Partitions.** Every job is submitted to both GPU partitions (`-p mit_preemptable,mit_normal_gpu --requeue -t 06:00:00`)
and starts in whichever has a slot first. On the evening of 2026-11-21 Slurm estimated the first start in
`mit_normal_gpu` for Monday morning (H200, B200, H100 and L40S alike: several hundred GPU jobs were waiting), while
`mit_preemptable` started our jobs within minutes, limited only by our 4-GPU cap there.

**Limits found on 2026-11-21** (`sacctmgr show qos mit_normal_gpu`, `sinfo`): partition `mit_normal_gpu`, at most
2 GPUs, 32 CPUs and 515 GB per user at a time, 6 hours per job, 64 jobs queued; GPU types L40S (44 GB), H200
(140 GB), B200, H100. `mit_preemptable`: 4 GPUs per user, 2 days, jobs can be stopped by owners (ours are submitted
with `--requeue` and resume). Driver 590.48. Download speeds from the login node: Hugging Face about 43 MB/s,
download.pytorch.org about 260 MB/s, PyPI's file server about 1.3 MB/s per connection (hence the parallel downloads
in setup_env.sh).

**Speed seen on an H200 in fp32** (zero-shot prompt, 2,000 test items): Pythia-2.8B about 1 min, Pythia-6.9B about
2 min per task; a whole ladder's base stage takes well under an hour.

**Results** are copied back to the Mac with
`rsync -az orcd-login:JEV_shrinkage/04_experiments/E1_student_ladder/results_cluster* 04_experiments/E1_student_ladder/`.
