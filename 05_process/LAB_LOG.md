# Lab log (newest first)

Write one dated entry per working session: what was run (command, machine), what changed (files, settings), what
broke and how it was fixed, and where the outputs are.

---

## 2026-11-21 (evening): folder built, E0 run, pipeline smoke-tested

**Built** `~/Desktop/JEV_shrinkage/` as a separate project folder (not inside round 1's `~/Desktop/JEV`), following
section 7 of the research brief, with one extra experiment (E0) and a shared code package (`shrinklab/`).

**Literature checked** against each paper's abstract page or the table used (PAPERS_READ.md). Corrections to the brief:
1. Cagnetta et al. 2026 predicts data-limited exponents (title: "Deriving Neural Scaling Laws from the statistics of
   natural language"); E3 uses it by analogy.
2. Bahri et al.'s superclassing result concerns the data-size exponent.
3. "Small Encoders Can Rival Large Decoders": RoBERTa and NomicBERT vs Llama3-8B and GPT-4o.
4. Densing Law: density doubles about every three months (abstract).
5. Distilling students on Jev's published responses is not allowed (licence), so it was dropped from E1.
6. Synthetic biographies (old E2) replaced by an existing-data design: BoolQ with vs without its passage. Reason: the
   instruction not to invent tests or benchmarks.

**Novelty search** (2024–2026): closest work is Michaud, Parker-Sartori & Tegmark 2025 (narrow AI, synthetic) and
Ghita, Desai & Boier 2026 (task-specific distillation on one finance task). No matched-accuracy size-ratio law across
tasks found.

**E0 run** on the Mac (`~/Desktop/JEV/.venv/bin/python 04_experiments/E0_published_tables/run_e0.py`, 1 min).
Published GPT-3 (Table H.1) vs T5 (Table 14) on 8 SuperGLUE tasks. Result: shrinkage from < 1× (ReCoRD, COPA at small
sizes) to > 2,900× (RTE, WiC; a lower bound, since 175B GPT-3 never reaches 60M T5); Δ = 2.9–3.6 decades for label-word tasks with the answer in the input; δ > 0 where
estimable. A priori "answer in input" split: 0.82 decades, p = 0.13. Post hoc "LM-native format" split: 1.58 decades,
p = 0.036 → new hypothesis H1b, to be tested in E1 via the probe (R_infer). Fix during the run: WiC's GPT-3 curve never
rises, so its fit hit the bound; such fits are now reported as "not estimable" and not drawn.

**Code** (`shrinklab/` + E1/E3/E6 scripts) written and smoke-tested offline on the Mac (`scripts/smoke_test.py`,
35 s): three tiny random GPT-NeoX models with the cached distilbert tokenizer and cached IMDB; prompt, probe,
fine-tune, analysis, calibration and horizon all ran and wrote their files. Library versions on the Mac: transformers
5.22.2, torch 2.15.0, scikit-learn 1.9.1, numpy 2.4.6, pandas 3.1.1.

**Decisions:** Pythia is the controlled ladder; Qwen2.5 base is added for knowledge tasks. Same 5,000/1,000/2,000
items (seed 0) for every model. Ceilings from verified round-1 and T5 numbers (DATA_SOURCES.md §7).

**Open:** typed-decisions Hugging Face id; GPU allocation (Colab A100 or MIT cluster); confirm the pivot at office
hours.

---

## 2026-11-21 (Sat), 17:40–18:20 — solo; downloads allowed; typed-decisions found; E0b; Mac pilot started

**Team.** Maxime Vallot dropped the class; group 13 is now Nick alone. Names removed from README, RESEARCH_QUESTION
and the notebook.

**Downloads (allowed by Nick).** Pythia 70M, 160M, 410M, 1B, 1.4B, 2.8B and Qwen2.5 0.5B, 1.5B into the Hugging Face
cache (`scripts/prefetch_models.py`); peft 0.22.0 and pypdf 7.1.1 into the venv; 27 paper PDFs into
`01_literature/pdfs/` (`scripts/fetch_pdfs.sh`).

**Mac as a compute node.** Apple M3, 8 GB, MPS. Measured matmul throughput: bf16 2.1 TFLOPS, fp32 1.0. Changes:
inference in bf16 on MPS (`models._dtype`); `--dtype` and bf16 LoRA bases (`build_decision_model`); `--skip_done` on
every E1 script (`runner.already_done`) so an interrupted run resumes. Memory decides the fine-tuning design: full
fine-tuning in fp32 fits up to 160M; LoRA (r = 32, all linear layers, + head) with an fp32 base up to 410M.
Benchmark, Pythia-70M on IMDB, 2,000 train / 300 val / 500 test, 1 epoch, batch 8: full fine-tuning lr 1e-4 → val 0.850,
test 0.860 (2.6 min); lr 3e-4 → val 0.773. Hence the pilot grid 5e-5 / 1e-4 for full fine-tuning. A LoRA step costs
0.21 s, like full fine-tuning (an earlier "stall" was only an early check).

**typed-decisions found:** `LocalLLaMA/typed-decisions` (Apache-2.0). 1,200 train / 400 test cases × 5 typed
questions (noul, choice, score; 20 question types). **Correction:** its gold is the mean of three samples from a
teacher "of roughly 4B-class capability", not the Astra + Fable average (that is TypeSafe's in-house eval). Loader
`typed_noul` (yes/no questions only; validation = 200 whole train cases): 1,494 / 306 / 600 decisions; majority 50.8%;
mean teacher self-agreement on these items 0.712. Ceiling for the analysis 0.84 (best published yes/no accuracy).

**E0b (new):** about 90 published typed-decisions scores in three families (prompted general, general decision,
specialist), sizes as stated by the sources, frontier analysis with a parametric bootstrap. At the teacher-agreement
level (0.735): prompted 26B, general decision 3.9B, specialist 0.11B, so **R_total ≈ 230× [160, 260]**,
R_format ≈ 7×, R_task ≈ 34×; R_total rises from 155× at 0.55. Jev (0.727) has effective sizes ~24B / ~3.8B / ~0.1B.
Details: `04_experiments/E0_published_tables/README.md` (E0b), FRAMEWORK §6b.
A pandas pitfall on the way: `comment="#"` also cut fields containing "#31"; ranks are now written "rank 31".

**Literature checked against the PDFs** (`scripts/check_claims.py`): Allen-Zhu & Li 1,000 exposures (pp. 3–4);
Hsieh 770M vs 540B is ANLI (p. 8), plus their 45× to over 2,000× factors (p. 7); Schick & Schütze ALBERT 223M,
32 examples (p. 8); Busbridge capacity gap (pp. 2, 5); Bahri exponents (p. 9); Ghita numbers (pp. 8, 13).
**Correction:** Morris et al.'s 3.6 bits/parameter is a lower bound on capacity (p. 5), not an upper bound.

**Mac pilot of E1 started 18:08** (`scripts/run_mac_pilot.sh`, log `05_process/logs/mac_pilot.log`, results
`04_experiments/E1_student_ladder/results_mac_pilot/`). Tasks typed_noul, boolq, boolq_closed, ag_news, imdb;
2,000 / 300 / 1,000 items; Pythia 70M–410M prompted and probed, then full fine-tuning 70M and 160M and LoRA 70M–410M,
then 1B and 1.4B prompted and probed. First numbers (typed_noul): prompted 70M / 160M / 410M = 0.500 / 0.523 / 0.507
(chance); frozen 70M + logistic probe 0.748 at layer 4 of 6 (val-selected layer 3: 0.712).

**Open:** choice and score questions of typed-decisions (variable option sets: needs a masked head); Pythia 2.8B
prompting (5.6 GB in bf16, may not fit); GPU run for 2.8B–12B.

---

## 2026-11-21 (Sat), 18:20–18:45 — precision bug found and fixed; memory; typed_all; pilot restarted

**bf16 corrupts Pythia (found while testing a padding change).** Same 16 BoolQ test prompts, Pythia-70M, option
log-probabilities compared with an fp32 CPU reference (`scripts/check_precision.py`):

| precision, device | largest log-prob difference | answers that agree |
|---|---|---|
| fp32, Mac GPU (MPS) | 0.003 | 16/16 |
| fp16, MPS | 0.60 | 9/16 |
| bf16, MPS | 6.47 | 1/16 |
| bf16, CPU | 6.14 | 1/16 |

Pythia-410M (32 items): fp16 0.077 and 31/32; bf16 0.42 and 31/32. So bf16 is badly wrong for the smallest Pythia
and still not exact at 410M, on any device: a precision problem of the model's activations, not a Mac bug.
**Consequences.** (1) Every default is now fp32 (`models._dtype`, decision models, LoRA bases); mixed-precision
autocast is off; on CUDA fp32 uses TF32 matrix multiplies. A lower precision needs `--dtype` and a passing
`check_precision.py`. (2) The first pilot results (typed_noul prompts 70M–410M, probes 70M/160M) used bf16 and are
**invalid**; moved to `results_mac_pilot_bf16_INVALID/` (with a README saying so). (3) The planned GPU run would
have used bf16 by default; fixed before any GPU time was spent. fp32 costs only about 1.5× the time of fp16 on MPS.

**Memory (8 GB Mac).** A probe process grew to 6.7 GB (GPU cache kept blocks of every batch shape) and the system
swapped 9.9 of 10 GB. Fixes: batches padded to a multiple of 64 tokens on GPUs (fewer shapes; checked: identical
answers), the MPS cache emptied every 25 batches and after each model (`models.free_memory`). fp32 Pythia-1B needs
about 6.6 GB of process memory here, so 1B is borderline and 1.4B does not fit in fp32.

**typed_all (new task).** All 2,000 test decisions of typed-decisions (600 yes/no, 600 choice, 800 score) as
options A–E with a per-question mask (`n_options`): masked softmax for prompts and fine-tuning, masked
renormalisation for probes. Tested end to end (no probability on options a question does not have). Train 5,000 /
val 1,000 / test 2,000 decisions. Note: the dataset's `label_agreement.argmax_agree` averages 0.594 on test, not the
card's 0.735 self-agreement, so it is not used as a ceiling.

**Pilot restarted in fp32** with `scripts/run_mac_pilot_tasks.sh` (task by task: typed_noul, typed_all, boolq,
boolq_closed, ag_news, imdb).

---

## 2026-11-21 (Sat), 18:45–19:15 — recipe checks before the long run; pilot restarted at 18:55

**Mac on battery** at 18:48 (charger unplugged); Nick asked to plug in and keep the lid open overnight.

**Checks made before committing hours of Mac time:**
* *Gradient checkpointing* (saves activation memory; needed for LoRA on 410M with 400-token IMDB reviews, which
  would otherwise need about 7 GB of activations): one backward pass on Pythia-70M, with and without it, full and
  LoRA: identical loss and gradients (largest difference 0.0). Now on in every fine-tuning step of the pilot.
* *Head initialisation*: zero init (start at the uniform prediction) against PyTorch's default, Pythia-70M, IMDB,
  2,000 labels, same data order: validation 0.817 vs 0.850 at lr 1e-4, 0.747 vs 0.773 at lr 3e-4. Zero init not
  adopted; the default (scale about that of Hugging Face classification heads) stays.
* *Probe bug fixed*: if a class is missing from the probe's training sample, `predict_proba` returns fewer columns;
  probabilities are now placed by `clf.classes_` into a full K-column array (matters for typed_all, 5 options).
* Smoke test extended to the typed_all path (masked options, per-question floor, per-type table, merging of
  analyses) and **passed**.

**Pilot script** `scripts/run_mac_pilot_tasks.sh` (restarted 18:55, resumable): typed_all now uses all 2,000 test
decisions (comparable with the leaderboard and with Jev's per-type numbers); 5-shot prompts for every task at the
end of the queue. First fp32 numbers (typed_noul, 600 test decisions): prompted 70M / 160M / 410M = 0.645 / 0.508 /
0.508; frozen 70M + probe 0.718–0.750 by layer (bf16 had given 0.613 at the last layer).

**Analysis upgraded** (`analyze.py`): families `prompt_k5` and `finetune_lora`; floor for typed tasks = most frequent
answer per question type learned on train; Jev's effective size on every curve (`jev_reference` in config.json:
round-1 and card numbers); `summary_<task>.md` per task; per-type accuracy for typed_all; results of tasks analysed
separately are merged. `typed_all` ceiling 0.83 (best published accuracy, a fitted specialist).

**19:00–19:10 — memory thrashing; a cheaper forward pass.** The 410M probe crawled: the Mac swapped about 2 GB per
minute (our process 4.3 GB; the Claude app about 3.7 GB, the desktop workspace VM 1.8 GB, Chrome 1.2 GB, Zoom,
Acrobat, PowerPoint). Nick was asked to quit the apps he does not need overnight. Fix on our side: prompting and
probing now ask the model for the next-token scores of the **last position only** (`logits_to_keep=1`) instead of a
batch × length × 50,304 tensor (0.4 GB per batch at 410M, and as much compute as half of Pythia-70M's forward pass).
Checked: option log-probabilities identical to the full computation (difference 0.0) and probe features identical.
Pilot restarted at 19:08 so the 410M probe uses it (completed steps are skipped). A watcher
(`scripts/watch_then_post_pilot.sh`) waits for "tasks done:" in the pilot log, then runs
`scripts/run_mac_post_pilot.sh`: E3 horizons (prompted 1.4B in fp16, fine-tuned 160M; 500 items per task), E6
calibration on all pilot predictions, and the full analysis with the H3 test.

---

## 2026-11-21 (Sat), 20:05–20:25 — Mac slept; fine-tuning recipe changed to LP-FT; pilot restarted at 20:20

**Interruption.** Nick closed the Mac for a while (it woke at 20:05, now on mains power). The pilot survived the
sleep (processes resume), but one LoRA run's clock shows 32.8 min because of it.

**Two problems in the first fine-tuning results (typed_noul):**
1. *Out of memory.* The 160M run at lr 1e-4 died with an MPS out-of-memory error: the script kept the best model so
   far in memory while training the next one. Now only one model is in memory at a time: test predictions (and the
   saved copy for E3) are made as soon as a learning rate becomes the best so far.
2. *Fine-tuning learned almost nothing.* Validation accuracy 0.597–0.683 for full fine-tuning (70M, 160M) and LoRA,
   while a linear probe on the same frozen features gets about 0.75; 0.597 is about what answering each question
   type's most frequent answer gives on this validation set, and the batch losses stayed at 0.6–1.0, around ln 2.
   With a random head, the first steps distort the pretrained features (Kumar et al. 2022, now PAPERS_READ #26).

**New recipe: LP-FT.** The head starts from a logistic regression fitted on the frozen last-token features (C chosen
on validation), so training starts at the probe's accuracy; then one epoch of full fine-tuning. A small CPU check
(70M, 400 labels) at lr 1e-4: validation 0.620 before training, 0.573 after, final batch loss 1.67, so lr 1e-4 is
too high from a good start with noisy labels. Learning rates lowered to {1e-5, 3e-5} (≤600M; {5e-6, 1.5e-5} above),
batch 16 (the original config value; gradient checkpointing makes it fit). Each learning-rate row now also records
the validation accuracy before training (`val_accuracy_before`), so the gain from adaptation can be read directly.
**LoRA dropped from the Mac pilot** (410M LoRA took 10–100 min per learning rate here; the probe family already
covers 70M–1.4B). Old results moved to `results_mac_pilot/archive_randomhead_1epoch_batch8/` with a README.

---

## 2026-11-21 (Sat), 20:33–21:20 — moved to the MIT Engaging cluster

**Why.** The Mac lagged badly (8 GB shared with Claude, its workspace VM and other apps) and would have needed
10+ hours for a cut-down design. Nick asked to run on MIT's ORCD Engaging cluster. All Mac runs stopped at 20:35
(results kept: prompts and probes 70M–410M on typed_noul, one LP-FT 70M run).

**Access.** The Mac is the bridge: an `orcd-login` entry in `~/.ssh/config` with an SSH control channel
(ControlMaster, 8 h persistence). Nick logged in once (Kerberos password + Duo push); every later `ssh`/`rsync`
reuses that connection. Details and limits: `cluster/README.md`.

**What the cluster offers** (checked with `sinfo` and `sacctmgr`): `mit_normal_gpu` with L40S (44 GB), H200
(140 GB), B200 and H100 GPUs, at most 2 GPUs per user, 6 h per job; `mit_preemptable` with 4 GPUs per user, 2 days,
jobs can be stopped and requeued. NVIDIA driver 590.48 (CUDA 13.1 series). 1 TB project pool (`~/orcd/pool`),
200 GB home. At 20:50 the GPU queue held about 1,050 waiting jobs; ours have high priority (no past use).

**Environment** (`cluster/setup_env.sh`): Python 3.11 with the Mac's versions (torch 2.15.0, CUDA 13.2 build;
transformers 5.22.2; datasets 5.2.0; peft 0.22.0; scikit-learn 1.9.1). Download speeds from the login node:
Hugging Face about 43 MB/s, download.pytorch.org about 260 MB/s, PyPI's file server about 1.3 MB/s per connection.
So pip only resolves (`--dry-run --report`), the 81 wheels (2.9 GB) are fetched with 12 parallel downloads, and pip
installs from that folder; a URL-encoded "+" in the torch file name had to be decoded. Models and datasets are
prefetched on the login node into `~/orcd/pool/hf` (`cluster/prefetch.sh`), so jobs run offline.

**Plan on the cluster** (the full E1 design instead of the Mac pilot): 5,000 / 1,000 / 2,000 items; Pythia
70M–12B prompted (zero- and 5-shot) and probed, in fp32 on H200s (TF32 off: same mantissa as fp16, which was not
exact for small Pythia); fine-tuning 70M–1.4B; Qwen2.5 0.5B–14B for the knowledge tasks and Jev's benchmark.
First job: `cluster/ft_diag.sbatch`, five fine-tuning recipes against the linear probe on typed_noul (noisy labels)
and IMDB (clean labels), to choose the recipe before the fine-tuning runs (A random head 3 epochs; B LP-FT
1 epoch with lower learning rates; C LP-FT with frozen layer norms; D LP-FT 3 epochs; E LP-FT with LoRA r=16).

## 2026-11-21 (Sat), 21:10–21:20 — E1 inference jobs queued; two fixes before they reached the probes

**Queued** (`bash cluster/submit_infer.sh pythia`, 21:14): 16 jobs, two per task: `base` (zero-shot prompt + probe)
and `k5` (5-shot prompt), Pythia 70M–12B, fp32, one H200 each. Four started on `mit_preemptable` within two
minutes; zero-shot prompting runs much faster than estimated (Pythia-6.9B: about 2 minutes for 2,000 items).

**Sanity checks on the login node first** (CPU, 8–40 items, results thrown away in `~/orcd/pool/sanity`): prompt
path for typed_all 5-shot and typed_noul zero-shot (Pythia-70M), prompt and probe paths for Qwen2.5-0.5B (never run
on the Mac). All ran and wrote their files.

**Fix 1: one results folder per job.** All jobs first wrote to the same `results_cluster/` and appended to the same
`prompt_summary.csv`; several nodes appending to one file on a network file system can lose or interleave rows.
Each job now writes only to `results_cluster<suffix>/parts/<task>_<stage>`; `scripts/merge_results.py` rebuilds the
summaries afterwards (rows that differ only in timing columns are kept once).

**Fix 2: CPU threads.** In `ft_diag` the probe's logistic regression took about 1.5 minutes per layer for Pythia-70M
on typed_noul (1,494 x 512 features); on the Mac the same fit took under a second (the `minutes` column barely moves
between layers in `results_mac_pilot/probe_summary.csv`). On the compute node the python process showed 36 threads
at 1,537% CPU inside a 16-CPU allocation on a 128-CPU node: torch and OpenBLAS had sized their thread pools to the
node. On the login node the synthetic benchmark (`scripts/bench_probe_threads.py`) takes 5.0 s with default threads
and 1.8 s with the pool capped. Now `cluster/env.sh` sets `OMP_NUM_THREADS` etc. to `SLURM_CPUS_PER_TASK`, and
`models.fit_probe` caps the pools with `threadpoolctl` (this also reaches jobs already running, because each script
starts a new python process). Effect on results: none (same solver, same answer); only speed.

**Fix 3: probe rows written per model.** `run_probe.py` appended one summary row per layer, so a job stopped in the
middle of a model left some layers recorded and `--skip_done` would then skip the model with layers missing. Rows are
now written together after the last layer.

**ft_diag, first number** (variant A, random head, 3 epochs, Pythia-70M, typed_noul): best validation accuracy 0.709
(lr 5e-5), test 0.713, against the probe's best validation 0.758 (test 0.718). The remaining variants are running.

## 2026-11-21 (Sat), 21:20–21:30 — everything queued; the fine-tuning recipe is chosen by a rule fixed in advance

**Queued:** 16 Pythia inference jobs (21:14), 10 Qwen2.5 inference jobs (21:23, after the 14B download finished),
and `autoft` (job 30021348), which waits for `ft_diag` (job 30019209) to end, then runs `cluster/pick_recipe.py` and
queues the fine-tuning jobs (`cluster/submit_ft.sh`: Pythia 70M–1.4B on all eight tasks, Qwen2.5 0.5B/1.5B on
typed_noul, typed_all, boolq_closed, boolq, mmlu). So no one needs to be logged in overnight.

**The rule, written before `ft_diag` finished** (also in `cluster/pick_recipe.py`): score of a recipe = mean
validation accuracy at its selected learning rate over the four cells (Pythia-70M/160M x typed_noul/IMDB); highest
score wins; test accuracy is reported, never used. Learning rates for the main runs: three values a factor 2 apart,
centred on the winner's Pythia-160M learning rate times 768/d_model of the size class (x1 below 200M parameters,
x0.75 for 200–600M, x0.375 above 600M). The linear probe stays a separate decision family, and `decision_best`
picks per size on validation, so the recipe choice can only add to the decision curve.

**Partial `ft_diag` numbers at 21:25** (validation / test at the selected learning rate; probe = best layer on
validation: typed_noul 70M 0.758 / 0.718, 160M 0.729 / 0.708):

| recipe | typed_noul 70M | typed_noul 160M |
|---|---|---|
| A random head, 3 epochs | 0.709 / 0.713 (lr 5e-5) | 0.771 / 0.790 (lr 2e-5) |
| B LP-FT, 1 epoch | 0.693 / 0.680 (lr 3e-6; probe start 0.735) | 0.660 / 0.620 (lr 3e-6; start 0.716) |
| C LP-FT, frozen norms | 0.657 / 0.622 (lr 3e-5) | 0.703 / 0.677 (lr 3e-5) |
| D LP-FT, 3 epochs | 0.771 / 0.743 (lr 3e-6) | running |

So far: one epoch of LP-FT ends below its own starting point (as on the Mac), but three epochs at the same learning
rate end above it (D), and a random head trained for three epochs beats the probe at 160M (A). Training length,
not the head's starting point, looks like the missing ingredient. The IMDB cells and LoRA (E) are still running.

**21:30 — Fix 4: 5-shot prompts on GPU.** The first 5-shot job (typed_all, job 30019921) stopped after 14 s: the
tokenizer refuses to pad to a multiple of 64 tokens when the truncation length (640 + 5 x 200 = 1640) is not itself
a multiple of 64. The padding to 64 only happens on GPUs, so the CPU sanity check had not seen it (and the Mac pilot
never reached its 5-shot stage). `models._encode` now pads normally whenever the truncation length is not a multiple
of 64, so truncation stays exactly where it was. Resubmitted as job 30021747; the other 5-shot jobs had not started
and pick up the fix.

**21:40 — first E1 numbers from the cluster** (`python scripts/peek_results.py`, test accuracy; probe = layer with
the best validation accuracy; not yet analysed: no floors, fits or bootstrap):

| task | zero-shot prompt, Pythia 70M → 12B | probe, 70M → largest done |
|---|---|---|
| ag_news | 0.46 0.31 0.38 0.41 0.52 0.32 0.42 0.48 | 0.87 0.87 0.90 0.90 0.90 0.90 0.89 (6.9B) |
| boolq | 0.61 0.60 0.58 0.62 0.62 0.62 0.62 0.64 | 0.63 0.65 0.65 0.64 0.71 0.72 (2.8B) |
| boolq_closed | 0.62 0.62 0.55 0.62 0.62 0.52 0.62 0.62 | 0.60 0.63 0.63 0.63 0.61 0.61 0.62 0.62 (12B) |
| typed_all | 0.27 0.27 0.31 0.27 0.39 0.30 0.35 0.36 | 0.60 0.60 0.63 0.65 (1B) |

Reading so far: prompted Pythia (not instruction-tuned) stays near the floor up to 12B on these tasks, while a
linear probe on the same frozen models is far above it, so the decision is readable inside the model long before
the model can say it (a large R_infer). Without its passage (boolq_closed), even the probe stays at the
majority-label floor (0.62) at every size: Pythia does not hold the facts, which is the knowledge floor E2 is
about. The Qwen2.5 ladder (queued) is the stronger general curve for these tasks.

## 2026-11-21 (Sat), 21:55–22:00 — ft_diag finished; the rule chose LP-FT for 3 epochs; fine-tuning queued

`ft_diag` (job 30019209) ended at about 21:56; `autoft` (job 30021348) ran `cluster/pick_recipe.py` at 21:59 and queued
13 fine-tuning jobs (8 Pythia, 5 Qwen2.5). Full table: `results_ftdiag/ft_diag_report.md` (on the cluster, copied back
with the results). Validation / test accuracy at each recipe's selected learning rate:

| recipe | typed_noul 70M | typed_noul 160M | IMDB 70M | IMDB 160M | mean val | mean test |
|---|---|---|---|---|---|---|
| linear probe (best layer) | 0.758 / 0.718 | 0.729 / 0.708 | 0.801 / 0.789 | 0.845 / 0.850 | | |
| A random head, 3 epochs | 0.709 / 0.713 | 0.771 / 0.790 | 0.881 / 0.877 | 0.900 / 0.899 | 0.815 | 0.820 |
| B LP-FT, 1 epoch | 0.693 / 0.680 | 0.660 / 0.620 | 0.833 / 0.840 | 0.905 / 0.905 | 0.773 | 0.761 |
| C LP-FT, frozen norms | 0.657 / 0.622 | 0.703 / 0.677 | 0.852 / 0.866 | 0.902 / 0.905 | 0.778 | 0.767 |
| **D LP-FT, 3 epochs** | 0.771 / 0.743 | 0.725 / 0.712 | 0.863 / 0.871 | 0.909 / 0.903 | **0.817** | 0.807 |
| E LP-FT + LoRA r=16 | 0.673 / 0.628 | 0.663 / 0.663 | 0.818 / 0.836 | 0.874 / 0.880 | 0.757 | 0.752 |

**Chosen by the rule: D** (mean validation 0.817 against 0.815 for A: a tie in practice, decided by the rule fixed in
advance; A's mean test accuracy is higher, 0.820 against 0.807, which is reported but by design not used).
Learning rates for the main runs (rule step 3, centred on D's 160M learning rates 1e-5 and 3e-6, geometric mean
5.5e-6): below 200M parameters 2.7e-6, 5.5e-6, 1.1e-5; 200–600M 2.1e-6, 4.1e-6, 8.2e-6; above 600M 1e-6, 2.1e-6,
4.1e-6; 3 epochs, LP-FT start.

What the diagnostic says about the Mac's failure: the recipe was not broken, it was too short. With clean labels
(IMDB) every recipe beats the probe on validation, by 2 to 8 points; with noisy teacher labels (typed_noul) one epoch of LP-FT ends
below its own start (0.735 → 0.693 at 70M) while three epochs end above it (0.771). Freezing the layer norms (C) or
restricting the update to LoRA (E) does not help. Because the probe stays a decision family of its own and
`decision_best` picks per size on validation, a size where fine-tuning loses to the probe simply uses the probe.

**22:05 — queue fix: every job may now run in either GPU partition.** `squeue --start` put the first start of our
12 `mit_normal_gpu` jobs (Jev's typed_noul, IMDB, ANLI, MMLU and four fine-tuning jobs) on Monday 2026-11-23,
05:30–19:30; `sbatch --test-only` gave the same for B200, H100 and L40S (several hundred GPU jobs were waiting there), while
`mit_preemptable` starts ours within minutes, limited only by our 4-GPU cap. All 31 pending jobs were switched with
`scontrol update ... Partition=mit_preemptable,mit_normal_gpu TimeLimit=06:00:00 Requeue=1`, so each starts wherever a
slot opens first; the submit scripts now do the same. Observed job lengths so far: inference 13–50 min per task and
stage (boolq_closed base 19 min, ag_news base 29 min, boolq 5-shot 25 min). Remaining work is about 45 GPU-hours,
mostly fine-tuning (3 epochs x 3 learning rates x 5 sizes), so on 4 GPUs everything should be done around Sunday
midday.

**22:20 — state when the session stopped watching.** Running: typed_all base (Pythia), typed_noul base and 5-shot
(Pythia: Jev's benchmark, started once the partition switch let it use `mit_preemptable`), typed_noul base (Qwen2.5);
29 jobs pending; no failed step apart from the 5-shot job fixed at 21:30. Done: boolq_closed, ag_news and boolq base,
boolq, boolq_closed and ag_news 5-shot (Pythia). Fine-tuning check on the login node (CPU, 16–32 items, results
thrown away in `~/orcd/pool/sanity`): Pythia-70M on typed_all with the chosen recipe ran end to end (grid file read,
three learning rates, checkpoint saved); the same check for Qwen2.5-0.5B (never fine-tuned before) had passed the
probe start and was still training after 13 minutes, because the login node gives a user only part of a core. Read
`~/orcd/pool/sanity/ft_sanity.log` before trusting the Qwen2.5 fine-tuning jobs.

**22:35 — status check.** Done: 11 of 27 inference jobs (Pythia typed_noul base and 5-shot, typed_all base, boolq,
boolq_closed and ag_news both stages; Qwen2.5 typed_noul base), no failed step. Running: Pythia anli and mmlu base.
Pending: 14 inference + 13 fine-tuning jobs, all waiting with reason "Priority": other users' jobs come first for the
free GPUs (only 2 of our 4 preemptable slots in use at the moment). `sbatch --test-only` gives about the same next
start (00:20–01:40) for H200, B200, H100, A100 and L40S, so changing GPU type would not help. About 40 GPU-hours
left, mostly fine-tuning: done Sunday afternoon if 3–4 GPUs stay busy.

Jev's benchmark, zero-shot prompt (typed_noul, 600 yes/no decisions; floor = most frequent answer per question type,
0.62; Jev 0.775): Pythia 70M→12B 0.65 0.51 0.51 0.51 0.50 0.64 0.51 0.51 (mostly one answer for every item: 0.508 is
the share of one label); 5-shot 0.60 0.51 0.51 0.49 0.51 0.50 0.51 0.57; Qwen2.5 base 0.5B→14B 0.38 0.54 0.58 0.52
0.62. So no prompted base model up to 14B beats the per-question-type prior, while a fine-tuned Pythia-160M reached
0.79 in the recipe test. Caveat for the write-up: these are base models with a plain template; the instruction-tuned
models of the E0b leaderboard do much better when prompted.

## 2026-11-22 (Sun), 04:05–04:30 — overnight runs nearly done; first analysis of five tasks

**Connection.** The SSH control channel had closed overnight (the Mac slept); Nick logged in again at 04:05.

**State at 04:06.** All 16 Pythia inference jobs done; Qwen2.5 inference 8 of 10 done (5-shot typed_noul and
boolq_closed were stopped by preemption at 02:28 and requeued; they resume at the next model). Pythia fine-tuning
done for typed_noul, typed_all, IMDB, ANLI, boolq_closed (44 min to 2 h 44 min per task); boolq, ag_news, mmlu running,
and the Qwen2.5 fine-tuning has started (typed_noul running, 4 queued). No failed step anywhere. The Qwen2.5
fine-tuning works on the GPU (typed_noul: 0.5B test 0.775 at lr 4.1e-6; 1.5B validation 0.801 at lr 1e-6), so the
slow CPU check on the login node was stopped. 76 GB of saved fine-tuned models in `~/orcd/pool/ckpt`.

**First analysis** (results copied back to the Mac, `scripts/merge_results.py`, then
`analyze.py --results results_cluster --tasks imdb typed_noul typed_all anli boolq_closed --B 500`; outputs in
`results_cluster/analysis/`):

* **IMDB, the clean case.** Prompted Pythia rises from 0.58 (70M) to 0.92 (12B); fine-tuned decision models from
  0.84 (70M) to 0.94 (1B). Matched accuracy, no curve shape assumed: fine-tuned 70M (0.844) = prompted 3.1B, 69x;
  fine-tuned 160M (0.904) = prompted 6.0B, 49x; above that the prompted curve runs out (>34x at 0.927). Fitted law at
  the halfway point: Δ_total = 2.13 decades (90% CI 1.93–2.34, about 135x), of which task inference
  Δ_infer = 1.66 (the frozen model + probe already beats prompting), adaptation Δ_adapt = 0.41, output layer
  Δ_head = 0.06 (about 1.15x). δ_total = −0.23: within this ladder the ratio shrinks slightly toward the ceiling.
* **Jev's yes/no benchmark (typed_noul).** Prompted Pythia never rises above the per-question-type floor (0.625) up
  to 12B, zero- or 5-shot; decision models reach 0.73 at 70M and Jev's 0.775 at about 0.7–0.8B (decision_best 790M,
  fine-tuned 687M; effective sizes, never Jev's real size). So R > 265x at 0.727 (lower bound: the prompted curve
  never gets there). The fitted Δ_total = 6.97 decades is an extrapolation of a flat curve and must not be quoted as
  a measurement (to do: `analyze.py` should flag fits whose midpoint lies outside the measured size range; its
  "fit at a bound?" column said "no" here).
* **typed_all** (5 options): prompted Pythia 0.27–0.39 against decision models 0.60–0.69; same picture.
* **Knowledge floor (E2).** boolq_closed: every Pythia family stays at the majority floor (0.62) at every size,
  fine-tuned included, so there is no shrinkage to measure; with the passage (boolq) the decision models reach 0.75.
  Qwen2.5, which stores more facts, does rise on closed-book BoolQ (prompt 0.38 → 0.70 at 14B, probe 0.64 → 0.73),
  and on MMLU the prompted Qwen2.5 beats the probe on its own features at every size (0.50–0.76 against 0.47–0.66):
  when the decision needs stored knowledge, a decision head does not make the model smaller.

Not yet analysed: boolq, ag_news, mmlu (Pythia fine-tuning running) and the Qwen2.5 ladder (fine-tuning running).

## 2026-11-22 (Sun), 11:48–12:10 — all E1 jobs done; full analysis; two analysis safeguards added

**Jobs.** Every job finished, none failed (checked: `STEP_FAILED`/`Traceback`/out-of-memory in all logs). Merged
tables are complete: Pythia 8 tasks x 8 models x (zero-shot, 5-shot) prompts, x 4 probe layers, fine-tuning 8 tasks x
5 sizes x 3 learning rates; Qwen2.5 5 tasks x 5 models x 2 prompt settings, x 4 probe layers, fine-tuning 5 tasks x
2 sizes x 3 learning rates. Results copied back to `04_experiments/E1_student_ladder/results_cluster{,_qwen}/`.
E3 (decision horizon) submitted at 11:55: prompted Pythia-12B on IMDB and AG News (the only tasks where prompted
Pythia is clearly above chance) and the fine-tuned 1.4B models on IMDB, AG News, BoolQ, typed_noul, typed_all, ANLI
(on boolq_closed and MMLU the 1.4B models are at the floor, so a horizon would measure noise).

**Safeguard 1: extrapolated fits are flagged.** `analyze.py` now records, for every comparison, how many decades each
curve's half-way point (and its u = 0.25 / 0.75 points) lies outside the sizes actually run (`extrap_*` columns).
Above 0.5 decades a value is an extrapolation and is left out of the cross-task tests; `cross_task.md` lists R(u)
only where both curves were measured. Reason: a flat prompted curve still gets a fitted midpoint (typed_noul with
Pythia: Δ = 6.97 decades, 4.6 decades beyond 12B), and the old "fit at a bound?" check did not catch it.

**Safeguard 2: matched ratios must clear the noise.** A decision accuracy counts only if it clears the floor by
2 binomial standard errors and 10% of the headroom, and a lower bound ('>') only if it also clears the general
family's best accuracy by 2 standard errors of a difference. Without this, a decision model 0.2 points above a flat
prompted curve "proved" R > 336x on ANLI and R > 265x on closed-book BoolQ.

**Results, Pythia ladder** (`results_cluster/analysis/cross_task.md`; R = general size / decision size at the same
test accuracy; decision = best decision model per size, chosen on validation):

| task | measured R (accuracy) | lower bound (accuracy) | note |
|---|---|---|---|
| IMDB | 69x (0.844), 49x (0.904); 5-shot 61x, 82x | | fitted at u = 0.75 (both curves measured): 75x, 90% CI 59–98x |
| AG News | | >265x (0.902) | prompted Pythia ≤ 0.52 zero-shot, ≤ 0.61 5-shot |
| BoolQ | | >96x (0.676); vs 5-shot >33x (0.754) | |
| ANLI | | >33x (0.406) | decision models barely above floor (best 0.43) |
| typed_all | | >265x (0.597) | |
| typed_noul | | >265x (0.727) | Jev 0.775 reached by decision models at 0.7–0.8B |
| boolq_closed, MMLU | none above noise | | every family at the floor: no shrinkage measurable |

**Results, Qwen2.5 ladder** (`results_cluster_qwen/analysis/cross_task.md`):

| task | measured R (accuracy) | fitted R where both curves measured |
|---|---|---|
| typed_all (Jev's benchmark) | lower bound >30x (0.688) | 88x (u = 0.25, CI 69–120x), 54x (u = 0.5, CI 45–66x), 33x (u = 0.75, CI 25–43x) |
| typed_noul | lower bound >30x (0.775) | 5-shot: about 33x at every u |
| BoolQ (with passage) | 12x, 6x, 3x, 2.5x (0.82–0.87) | 6x at u = 0.75 (CI 3–10x) |
| boolq_closed | 9x, 5x, 2x (0.66–0.69) | (fit at a bound) |
| MMLU | 0.89x, 0.47x, 0.45x, 0.30x (0.60–0.66) | u = 0.5: 1.0x (CI 0.85–1.1x); best decision model 0.6x |

Decomposition on typed_all (Qwen2.5, half-way point 0.13 decades beyond 14.8B, inside the 0.5 tolerance):
Δ_total 1.73 decades = Δ_infer 1.56 + Δ_adapt 0.15 + Δ_head 0.03. Δ_head is 0.00–0.06 decades (≤ 1.15x) on every task
and ladder. Jev's effective size on typed_all with Qwen2.5: decision_best 1.0B, fine-tuned 0.79B, probe 2.4B, prompted
> 14.8B (zero-shot 0.576, 5-shot 0.612). Fine-tuned Qwen2.5-1.5B reaches 0.783 on typed_all (Jev 0.727).

**Reading.** (1) When the decision's information is in the input, a decision model matches a prompted model tens to
hundreds of times its size (IMDB 49–82x measured; Jev's benchmark ≈ 30–90x against Qwen2.5 and > 265x against
Pythia). (2) Almost none of it is the output layer (Δ_head ≈ 0); nearly all is task inference: the frozen general
model already holds the decision, and prompting fails to read it out (Δ_infer). (3) When the decision needs stored
knowledge, the advantage vanishes or reverses: on MMLU a decision model built from Qwen2.5 needs 1.1–3.3x the
parameters of the prompted model. (4) How large R is depends on the general family as well: Qwen2.5, whose
pretraining makes it a much better prompted model, gives ratios one to two decades smaller than Pythia on the same
tasks (BoolQ: about 3–12x against > 96x), because its Δ_infer is smaller. (5) Within a ladder R tends to fall toward
the ceiling (δ < 0 where measured), the opposite of the E0 pattern; to be examined.

## 2026-11-22 (Sun), 12:00–12:15 — E3 (decision horizon) and E6 (calibration) done

**E3** (8 cluster jobs, 15 min each at most; ANLI was preempted once and requeued; merged into
`04_experiments/E3_decision_horizon/results_cluster/horizon_summary.csv`, 1,000 test items, 600 for typed_noul).
h90 = tokens of the main field after which 90% of decisions no longer change:

| task | fine-tuned Pythia-1.4B: h90 (share of median field) | prompted Pythia-12B: h90 | full-input accuracy (fine-tuned) |
|---|---|---|---|
| AG News | 17 tokens (0.33 of 51) | 45 tokens (0.87) | 0.92 |
| BoolQ | 68 (0.63 of 108) | | 0.76 |
| IMDB | 90 (0.40 of 224) | 103 (0.46) | 0.94 |
| ANLI | 77 (1.06 of 73) | | 0.42 (near the floor: weak) |
| typed_all | 201 (0.82 of 245) | | 0.70 |
| typed_noul | 291 (1.17 of 248) | | 0.78 |

H3 predicted that tasks settled early shrink most. Not supported: the typed tasks need nearly the whole case and
still give the largest bounds (> 265x against Pythia), as does AG News, which is settled after 17 tokens. The
shrink ratio follows how badly prompting reads the decision out (Δ_infer), not the horizon. No rank correlation
computed: most ratios are lower bounds.

**E6** (`run_calibration.py` on both ladders' saved predictions; `04_experiments/E6_calibration/results_cluster{,_qwen}/`).
Slopes per factor of 10 in size, paired-bootstrap 90% intervals. Prompted models: ECE falls with size (Pythia AG News
−0.097, BoolQ −0.030). Fine-tuned Pythia: ECE and temperature rise with size on ANLI (+0.197), BoolQ (+0.077),
closed-book BoolQ (+0.126): the bigger fine-tuned decision models are the more overconfident ones (3 epochs on
noisy or hard labels); flat on IMDB and AG News. AUROC rises with size in most families. After one temperature
(cross-fitted), median ECE falls from 0.08–0.15 to 0.02–0.04 in every family. H4 ("small students rank well but
become overconfident") is not supported as stated: ranking degrades too, and overconfidence does not grow as models
shrink. Qwen2.5 fine-tuning has two sizes only, so its slopes are not used.

**Docs updated.** FRAMEWORK §6c (E1/E2 results, hypothesis by hypothesis) and §9 (Jev's effective sizes on our
ladders), README status and headline, E1 README (recipe, precision, cluster run).

## 2026-11-22 (Sun), 12:55–13:15 — 7-page report (Overleaf)

`07_paper/report/`: `main.tex` (7 pages, A4, 11 pt; compiles with pdfLaTeX, checked from a clean unzip), Figure 1 in
TikZ, Figures 2–3 from `make_figures.py` on data exported by `scripts/export_report_data.py`, `README.md` saying
where every number comes from. Table 2 and Figure 3 use the conservative convention: each decision model's ratio is
taken against the better of zero-shot and 5-shot prompting and counts only if it clears the noise against both
(so, e.g., BoolQ with Pythia is reported as > 33x rather than > 96x, and IMDB as 61x and 49x rather than 69x and 49x).
Colours follow the validated palette (blue, orange, aqua, yellow; solid = decision models, dashed = prompted).


## 2026-11-24 (Tue), 15:00–15:45 — E8 (bits) run; E7 (decision depth) and E9 (controls) submitted

Requested by Nick: quantify everything in bits (Shannon information), find the first layer from which a logistic
regression decides as well as the whole model, and add whatever makes the paper's case stronger. New code (written
and tested in the cloud session while the Mac was offline, then copied here; all tests pass on the Mac and on the
cluster): `shrinklab/info.py`, `shrinklab/layers.py`, `shrinklab/gpu_probe.py` (torch logistic regression with
scikit-learn's objective; self-check matches scikit-learn's log-loss to 1e-4), `tests/`, E7, E8, E9 folders,
`07_paper/sections/new_methods.tex` (methods text, references checked online).

**E8 (offline, from E1's predictions; `04_experiments/E8_information/`, 2 min).** Bits per decision, cross-fitted
temperature; prompted models also with a per-answer bias removed (upper bound in prompting's favour).
* Usable information of the best decision model, as a share of what there is to know: AG News 0.84, IMDB 0.80,
  BoolQ 0.31 (Qwen 0.54), Jev all 0.30 (Qwen 0.49), Jev yes/no 0.22 (Qwen 0.44), ANLI 0.05, MMLU 0.00 (Qwen 0.36).
* Complementarity (pooling two models' probabilities, cross-fitted): the most informative prompted model adds about
  0 bits to the smallest decision model when the answer is in the input (AG News 0.009, Jev all 0.000, Jev yes/no
  −0.002, ANLI 0.003 with Pythia; Jev all 0.06 with Qwen), while the decision model adds 0.12–0.50 bits to it on
  AG News and Jev's tasks (about 0 on ANLI, where neither knows much). On
  stored-fact tasks it reverses: prompted Qwen2.5-14B adds 0.89 bits on MMLU and 0.20 on closed-book BoolQ to the
  0.5B decision model, which adds ~0 back. Exceptions: IMDB (prompted Pythia-6.9B adds 0.27 bits to the 70M decision
  model, 0.05 to the 410M) and open-book BoolQ.
* Passage bits (BoolQ): Pythia decision models get 0.02–0.28 bits from the passage, prompted Pythia at most 0.06
  (0-shot) / 0.09 (5-shot): prompted Pythia barely reads the passage. Prompted Qwen gets 0.15–0.46 bits from it.
* Format bits of the largest prompted Pythia (0-shot): IMDB 4.9, AG News 4.1, BoolQ 2.2, MMLU 0.4; Qwen 0.1–1.6.
* Removing a fixed answer preference helps prompting a lot only on AG News (Pythia: 0.71 → 1.12 bits, still below
  the 70M decision model's 1.59).
* Information-matched R (conservative, above the noise) agrees with the accuracy-matched ratios: Pythia IMDB 31–58x,
  AG News and Jev all > 265x (70M), BoolQ > 33x (410M); Qwen BoolQ 4.8x (0.5B), 2.7x (1.5B); Qwen MMLU 0.16–1x.

**MDL fix before submission.** A first smoke test (Pythia-70M, 300 items) gave online codes longer than the uniform
code at every layer (compression 0.4–0.7): with C = 1 the probes trained on the first few dozen items were
overconfident. Now each block's C is chosen by 2-fold cross-validation of the code length on the items already sent,
probabilities are mixed with a uniform code (weight 0.001), and blocks sent before 8 items are known use add-one
frequencies. Synthetic check: noise features 0.97–0.99x, weak signal 1.07x, strong signal 2.43x. MDL is computed at
12 blocks per model (plus l*, the best and the last), learning curves use 3-fold CV over C in (0.01, 0.1, 1).

**Smoke tests on the Mac** (all passed): E7 on Pythia-70M (BoolQ and Jev all, 300–600 items, torch probe on CPU);
E9 generative fine-tuning (Pythia-70M, 64 items); E9 chat prompting with Qwen2.5-0.5B-Instruct (BoolQ zero-shot,
Jev all 5-shot: 95% and 100% of the reply's first-token probability on the answer words).

**Cluster.** Nick logged in (Duo) at 15:30. Qwen2.5-Instruct 0.5B–14B prefetched on the login node (all shards
present; note: `du` on the pool reports a few MB per model, the files are there, check with `ls -laL`). Submitted
36 jobs, both GPU partitions, `--requeue`: E7 13 jobs (30381142–30381161: Pythia 8 tasks, Qwen 5), E9 generative
fine-tuning 13 jobs (30381162–30381174), E9 chat 10 jobs (30381226–30381244, zero- and 5-shot, 5 tasks). The first
E7 job (Jev yes/no, Pythia) was preempted at 15:42 after 2 blocks of Pythia-70M and requeued.


## 2026-11-24 (Tue), 22:50–23:15 — first E7 and E9 results

Cluster login renewed by Nick at 22:47 (the SSH master had died while the Mac slept). Status: 14 jobs finished, 6
running, 16 waiting (per-user GPU caps: 4 in mit_preemptable, 2 in mit_normal_gpu). No STEP_FAILED or traceback in
any log. The 5 waiting Pythia generative-fine-tuning jobs (≤ 1.4B, about 28 GB in fp32 with AdamW) were switched from
`h200:1` to any GPU (`scontrol update JobId=… TresPerJob=gres/gpu:1`); two started at once on L40S nodes of
mit_normal_gpu, so 6 jobs now run at a time. Results copied to the Mac; E9 folders merged.

**E7, Pythia, 6 of 8 tasks** (`results_cluster/analysis_pythia/`). First block within 1 point of the last-block probe
on validation, confirmed on test (l*), as a share of depth: IMDB 0.38–0.67 (0.38–0.47 from 1.4B up), AG News 0.61–1.0
(about 0.6 from 2.8B up), Jev all 0.38–0.69 (0.39–0.46 from 1.4B up), BoolQ 0.31–0.41 (1.4B up; smaller probes at the
floor). Cutting there shrinks the decision model a further 1.5–2.5x (IMDB, Jev all), 2.3–3.0x (BoolQ), up to 1.6x
(AG News); accuracy at l* is often above the last block's. ANLI, closed-book BoolQ and MMLU: last-block probes within
the noise of the floor, l* meaningless. The fixed-sequence rule (top down, stop at the first failure) stops near the
top on most tasks: with 2,000 test items the layer-to-layer difference has a standard error of about 0.6 points, so
the 1-point non-inferiority test passes only about half the time even between equal layers. To revisit offline from
the saved per-layer test probabilities (for example a 2-point margin, or a monotone fit of accuracy against depth).
Labels a last-block probe needs to match the most accurate prompted Pythia: AG News 8–16 (all sizes), IMDB 13 (12B),
244 (6.9B), 595 (2.8B), never below 2.8B; BoolQ 566–4,938 (1.4B up). On Jev's tasks prompted Pythia is below the floor,
so matching it is trivial (9–220 labels) and says little.

**E9 generative fine-tuning (control 1).** The whole language model, trained to write the answer word, matches the
decision model with the K-way head at every size so far: AG News 0.896–0.924 vs 0.902–0.927 (Pythia 70M–1.4B), Jev
yes/no 0.69–0.81 vs 0.73–0.79 (Pythia), 0.82–0.84 vs 0.78–0.84 (Qwen 0.5B/1.5B), MMLU 0.49 vs 0.48 (Qwen 0.5B). The
shrinkage comes from training on the task, not from removing the ability to write.

**E9 instruction-tuned prompting (control 2, zero-shot, partial).** Qwen2.5-Instruct vs base, same sizes: better at
0.5B–1.5B on BoolQ (0.68/0.78 vs 0.43/0.71) and Jev yes/no, better at 14B on Jev all (0.646 vs 0.576; 5-shot 0.694 vs
0.612), worse on MMLU at every size (0.37–0.71 vs 0.50–0.76). Matched ratios against E1's Qwen decision models still to
compute (E1 analyze.py on a merged folder) once the remaining chat jobs finish.


## 2026-11-25 (Wed), 14:50–15:20 — all E7 and E9 jobs done; analysed

All 36 jobs finished overnight (no STEP_FAILED, traceback or time-out in any log; the longest, E7 Jev-all Pythia
and generative fine-tuning Jev-all Pythia, took 4.7–5.1 h of the 6 h limit). Results copied to the Mac; E9 folders
merged. New analysis scripts: `E7_decision_depth/analyze_depth.py --ladder`, `E9_controls/analyze_controls.py`
(merged folders `results_merged_instruct`, `results_merged_gen_{pythia,qwen}` so E1's analyze.py reads the controls
with its own noise rule), `E8_information/run_information.py --out/--ladder`.

**E7 decision depth** (`results_cluster/analysis_{pythia,qwen25}/`; 89 model–task pairs, 59 above the noise).
Two definitions of the first sufficient layer l*:
* *Confirmed* (as the jobs computed it): the first block within 1 point of the last block on validation that also
  passes, on test, a one-sided non-inferiority test at a 1-point margin (5th percentile of the paired bootstrap ≥ −1
  point). Pythia (37 pairs): median depth 0.50 of the blocks (0.44 from 1B up; AG News 0.64, Jev yes/no 0.59, IMDB 0.46,
  ANLI 0.44, Jev all 0.41, BoolQ 0.38), median R_depth 1.55 (1.0–3.0). Qwen2.5 (22 pairs): median depth 0.70 (0.75
  from 1B up; BoolQ 0.66, MMLU 0.78, Jev all 0.75, Jev yes/no 0.88), median R_depth 1.35 (1.0–1.9).
* *Validation only* (first block within 1 point on validation, no test-set selection): earlier (median depth 0.29
  Pythia, 0.67 Qwen) but on test it is often worse than the last block (median −1.0 point for Pythia; the 90%
  interval clears −2 points in only 12 of 37 Pythia pairs, 12 of 22 Qwen pairs): with 1,000 validation items (306
  for Jev yes/no) the first crossing is often luck. The fixed-sequence rule (top down) stops near the top: the test
  set cannot show non-inferiority within 1 point between equal layers (s.e. of a layer difference ≈ 0.6 points).
  Reported in the paper: the confirmed l*, with this caveat and the depth profiles.
* The best block lies at a median 0.58 of the depth (Pythia) and 0.83 (Qwen), 0.7–1.0 points above the last block.
* MDL compression at the last block (median over sizes): AG News 3.9x, IMDB 3.1x, Jev all 1.27x, Jev yes/no 1.2x,
  BoolQ 1.08x, ANLI 1.03x, MMLU 0.96x (Pythia); MMLU 2.4x, BoolQ 1.7x, Jev all 1.5x (Qwen).
* Labels a last-block probe needs to match the most accurate prompted model: Pythia AG News 8–16; IMDB 13 (12B),
  244 (6.9B), 595 (2.8B); BoolQ 566–4,938 (1.4B up). Qwen: Jev yes/no 9–62 (zero-shot reference) and 107–1,494+
  (5-shot); Jev all 97–2,198; BoolQ only the 14B probe (1,313); MMLU never.

**E9 control 1, generative fine-tuning** (`E9_controls/analysis/summary.md`). Same base model, same items: the whole
language model trained to write the answer word is within 1 point of the K-way decision model in 27 of 50 pairs,
better by more than a point in 17 (MMLU Pythia 1B/1.4B +10/+9 points, Jev all Pythia 410M–1.4B +3 to +6, Jev yes/no
Qwen 0.5B +5), worse in 6 (Jev's tasks at Pythia 70M–160M −3 to −8, closed-book BoolQ 410M −3). After fine-tuning ~0 format bits (all
probability on the answer words). Matched ratios with size = the whole language model are close to the decision
models' (AG News > 168x vs > 265x at 70M; IMDB 68x vs 61x; Qwen BoolQ 5.5x vs 5.7x): the shrinkage comes from
training on the task, not from removing the word-output layer.

**E9 control 2, instruction-tuned prompting.** Ratios of E1's Qwen decision models against Qwen2.5-Instruct prompting
(conservative convention) are as large or larger than against base prompting: BoolQ 9.8x (0.5B; base 5.7x), closed
BoolQ 6.8x/3.7x/1.7x (base 5.1x/2.9x/1.3x), Jev all 28.6x measured at 0.5B (base > 29.9x bound), Jev yes/no 29x at
0.5B, MMLU 0.38–1.19x (base 0.30–1x). Instruction tuning does not close the gap. Caveat (E8 on the instruct
predictions, `E8_information/results_qwen_instruct/`): the largest instruct model puts almost all of its first-token
probability on the answer words on BoolQ (0.05 format bits) but little on MMLU (7.9 bits) and Jev all (3.5 bits),
where replies often start with other words; first-token scoring may understate instruct models there.
* Two kinds of depth profile (`fig_depth_*.pdf`; share of the depth at which the probe has 50% / 90% of the last
  block's gain over the floor, read off the test curves, median over sizes; columns d50_frac, d90_frac): input-bound
  decisions appear at once (Pythia AG News 0.04 / 0.04, IMDB 0.04 / 0.31, Jev all 0.05 / 0.29, Jev yes/no 0.04 / 0.17),
  knowledge-bound ones abruptly in the middle of the stack (Qwen BoolQ 0.50 / 0.58, closed-book BoolQ 0.56 / 0.62,
  MMLU 0.64 / 0.69). FRAMEWORK §6e–6f written; README status, 06_results (collect_results.py) updated.

## 2026-11-28 (Sat) to 2026-11-29 (Sun) — E10: Shannon information of the inputs (all strings, and strings of length t)

**Why.** Nick asked (Nov 28) for "the Shannon information of the distribution over strings of length t". E8 had
measured only the decision side: H(Y), and lower bounds on I(X;Y). Neither (a) the entropy of the input strings nor
(b) the bits a model must store to represent p(x) had been computed. (a) is measurable and was asked for ("compute it
accurately"); (b) is not measurable for a pretrained model and was not attempted.

**Measure** (`shrinklab/entropy.py`, `04_experiments/E10_input_entropy/`).
* The code length of an input under a language model q is the sum, over its tokens, of -log2 q(token | everything
  before it).
* Averaged over a task's test inputs this is q's cross-entropy on the input distribution, which is never below the
  Shannon entropy H(X) (Gibbs). Each model therefore gives an upper bound; the best model gives the tightest one.
* What is counted:
  * only the tokens of the input's fields (review, article, passage, question, options, subject, case), each
    predicted from everything before it, template included;
  * for each field, the first token after it (its terminator, so the code is decodable);
  * the fixed template, identical for every input, carries no information and is not counted.
* Strings of length t: the bits of every token of the main field are kept, which gives the code length of its first
  t characters or tokens.

**Design.**
* The same 2,000 test items per task as E1 (600 for Jev yes/no).
* The same strings for all 13 models: E1's prompts, with the long field cut to 384 Pythia tokens.
* All 8 tasks; Pythia 70M–12B and Qwen2.5 0.5B–14B.
* fp32 with TF32 off, plain ("eager") attention, on cluster GPUs (H200, H100, L40S, RTX PRO 6000).
* 12 jobs: 6 with '<|endoftext|>' before each prompt (`results_cluster/`) and 6 with nothing before it
  (`results_cluster_nostart/`).

**Checks** (`tests/test_entropy.py`; all pass on the Mac and on the cluster).
* The rendered strings equal E1's prompts character for character.
* Mean bits equal the model's own loss to 1e-4 nats.
* With eager attention, padded and unpadded bits are identical on the Mac and within 2e-4 bits on the cluster's
  CPUs. The default fused attention (sdpa) changed per-token bits by up to 0.011 when a text was padded, so E10
  uses eager attention.
* On the GPU (Qwen2.5-1.5B and 3B, 40 ANLI items), scoring one text at a time equals the batched E10 numbers to
  0.02 bits per input, and equals Hugging Face's loss.

**Problems found and fixed.**
* node4301 (H200): CUDA failed to initialise (error 919) and two jobs silently ran on the CPU.
  * Fix: cancelled and resubmitted with `--exclude=node4301`.
  * `cluster/e10_entropy.sbatch` now stops if torch cannot see a GPU.
* Qwen2.5-3B after '<|endoftext|>':
  * Symptom: ANLI cost 487 bits per input against 307 for Qwen2.5-1.5B, with up to 37 bits on ordinary word pieces
    ("heim" in "Bechtolsheim"). Neither padding nor the attention kernel was the cause: one text at a time, the
    Hugging Face loss shows the same, and the checkpoint's SHA-256 matches.
  * Cause: the start token. Without it, Qwen2.5-3B codes ANLI in 290 bits.
  * So both conventions were run for all models and tasks, and the shorter code is kept for each model and task.
    Naming the choice costs one bit per task, not per input, so the bound stays valid.
  * In the full runs the two conventions differ by at most 20 bits per input (either way) for the 12 other models;
    Qwen2.5-3B: ANLI 198, BoolQ 42, Jev's tasks 19–34 bits in favour of no start token (`e10_start_conventions.csv`).
* The "none" jobs were first estimated to start on Dec 3–4; reduced to 1 GPU and a 1 h limit (1.5 h for Pythia-12B
  and Qwen2.5-14B) with `scontrol update`, they started within minutes. All 12 jobs finished.
* Memorisation check: the share of inputs whose main field a model codes at < 0.1 bits per character
  (near-verbatim recall), reported per model and task. Jev's benchmark was published after both model families
  were trained, so it cannot have been seen.

**Results** (`analyze_entropy.py --results results_cluster results_cluster_nostart`, written to
`results_cluster/analysis/`; copied to `06_results/` by `scripts/collect_results.py`; table in FRAMEWORK §6g).
* Coding an input takes the best model (Qwen2.5-14B; Qwen2.5-7B for BoolQ without passage) 54 bits (BoolQ question
  alone) to 969 bits (IMDB review): 0.49–1.26 bits per character, the order of Shannon's (1951) estimates for
  English. The answers carry at most H(Y) ≤ 2 bits.
* Strings of length t: 1.7–2.9 bits per character over the first 8 characters, 0.5–0.9 over the first 1,024.
* The bound tightens slowly with size and is still falling at 12–14B (IMDB 1.38 → 0.96 bits per character along
  Pythia, 1.12 → 0.90 along Qwen2.5).
* The input's bits do not set R: MMLU inputs carry about as many bits as BoolQ's (272 vs 297), yet only BoolQ shows
  a saving; H(X)/H(Y) (57–969) does not order the tasks by R.
* Near-verbatim recall only on BoolQ's Wikipedia passages under Qwen2.5 (14B 5.8%, 7B 2.6%, 3B 0.45%, 1.5B 0.1%);
  zero elsewhere. BoolQ's bound may be too low.

**Write-up (2026-11-29).**
* Paper (`07_paper/final/paper.tex`, still 8 pages): abstract, contribution 3, method ("Input entropy"), new Table 4
  (characters, H(X) ≤ with 90% interval, bits per character, H(Y), I(X;Y) ≥), results paragraph "Bits in the input
  and in the answer", a limitation (BoolQ recall), Shannon (1951) cited. To stay at 8 pages several paragraphs were
  shortened (instruction tuning, generative fine-tuning, depth noise, what did not hold, conclusion), with no result
  removed.
* Guide (`explainer.tex`, still 12 pages): §7.5 now "E8 and E10", metric items (entropy of the input, code length,
  Gibbs' inequality, strings of length t), Table 4 restructured (H(X) columns; the most-informative-model column
  became a sentence), new Figure 5 (`figures/fig7_entropy.pdf`, `make_entropy_figure.py`: length-t curves and the
  scaling of the bound), result (0), big picture (4), limitation, glossary entries. To stay at 12 pages the glossary
  is now set as run-in paragraphs in two columns, and the label-efficiency figure (`fig6_labels.pdf`) was dropped
  (its numbers are in the depth table).
* `07_paper/final/`: tex, pdf, Overleaf zips (each compiles on its own), `data_e10/`, README updated.
* Docs: README status row, FRAMEWORK §6g, EXPERIMENTS.md rows E7–E10, GLOSSARY (E7, E8, E10 terms), E10 README.

---

## 2026-11-29 (Sun), 23:00 → overnight — E11–E13: LM vs DM under identical training (unattended run)

**Brief** (Nick, 22:54): same checkpoint, same transformer, IDENTICAL training on both sides; how much smaller can the
model be when the readout switches from writing the answer (LM) to deciding among listed options (DM)? Three regimes:
held out, single-task, cross-trained. Plus Shannon information (E13). Work unattended; every choice and its reason
goes here. Nothing existing is overwritten: new code and results only in `04_experiments/E11_equal_training`,
`E12_cross_training`, `E13_information` and new file names in `06_results/tables/`.

**Cluster.** Nick's login from 22:54 was still open (`ssh -O check orcd-login`: master running), so no new Duo was
needed. `caffeinate -dimsu -t 43200` keeps the Mac awake (on AC power). Limits unchanged (`sacctmgr`): 2 GPUs in
`mit_normal_gpu`, 4 in `mit_preemptable` per user, 6 h per job; 4,217 jobs pending in preemptable at 23:00. Jobs:
H200, `--exclude=node4301`, both partitions, `--requeue`, Slurm arrays (one line of a job list per task).

**Code** (tested on the Mac on 2026-11-29 23:10–23:20 with Pythia-70M, tiny subsets, every path: LR search, cuts,
pooling, trim, LM and DM, E12 runs incl. held-out workflow and soft labels, prompted references, input bits; and the
Qwen2.5-0.5B paths that differ: tied table, trim of a tied table, letters are single tokens):
* `E11_equal_training/eqlib.py`: lettered rendering, the two readouts, variants, the training loop (resumable),
  LP-FT, prediction, input bits. `run_e11.py` (single task), `run_base.py` (prompted references and the pretrained
  model's input bits), `E12_cross_training/run_e12.py`.

**Decisions fixed before any run** (the reason follows each):
1. *Format.* Every task as lettered options in the prompt, ending in "Answer:"; the answer is " A"…" E" (one token for
   both tokenizers). IMDB: "Question: What is the sentiment of the review? A. negative B. positive"; AG News: World,
   Sports, Business, Science and technology; BoolQ (with/without passage): A. no B. yes; ANLI: A. true B. neither
   C. false; typed_noul: "Is the statement true? A. no B. yes"; MMLU and typed_all keep their own lettered options.
   Same items and splits as E1 (5,000 / 1,000 / 2,000, seed 0); the long field cut to 384 tokens as E1.
2. *Truncation from the left* at 640 tokens (E1 cut from the right): a long prompt then loses its beginning, never
   its options or "Answer:". Rare (the long field is already capped), identical for both sides.
3. *Readouts.* LM: the whole language model, loss = −log P(correct letter) over the whole vocabulary on the token
   after the prompt; evaluated by ranking the allowed letters. DM: backbone without output layer + 5-slot letter head
   on the last token's final (normed) hidden state, other letters masked; head from a logistic-regression probe on
   the frozen features (C ∈ {0.01, 0.1, 1, 10} on validation accuracy, GPU probe of `shrinklab/gpu_probe.py`).
4. *Recipe, both sides:* AdamW (wd 0.01), 6% warm-up then linear decay, batch 16, clip 1.0, fp32, TF32 off, 3 epochs,
   seed 0 → the same item order on both sides.
5. **Learning-rate rule (written before running).** Grid = E1's width-scaled grid plus one value twice its largest
   (E9's LM grid, because in E9 the LM picked that top value for Pythia-410M on 3 of 8 tasks, including Jev all),
   the SAME four values for LM and DM: below 600M parameters (Qwen2.5-0.5B, Pythia-410M) 2.1e-6, 4.1e-6, 8.2e-6,
   1.64e-5; above (Qwen2.5-1.5B, Pythia-1.4B) 1.0e-6, 2.1e-6, 4.1e-6, 8.2e-6. For each (checkpoint, task) the full
   DM and the full LM are each trained at every value; the highest validation accuracy wins (ties: the smaller
   rate); that side's variants reuse it. Test is predicted once, for the chosen model only.
   Cross-training and held-out runs (E12): per (checkpoint, side), the median of the rates that side chose in its
   single-task searches on that checkpoint (lower median for an even count). Same steps for both sides everywhere.
6. *Variants.* cut after l blocks = the first l blocks + the final norm (+ the original output layer for the LM),
   retrained; l = 1/2 and E7's l* (`lstar_val`): Qwen2.5-0.5B typed_all 15, BoolQ 13, MMLU 16 (of 24); Pythia-410M
   IMDB 13, typed_all 10, BoolQ 4 (of 24); then 1/4 and 3/4. Mean pooling: masked mean of the final hidden states
   (DM). Trim: rows of the tokens in the TRAINING prompts (as tokenised for the model) + the letters and eos/pad;
   every other token → one shared unknown row (initialised as the mean of the dropped rows). Qwen2.5 is tied: its one
   table shrinks for both uses (the LM's softmax runs over kept tokens + unknown). Pythia is untied: only its input
   table shrinks.
7. *Sizes* counted on the instantiated model (tied counted once; the trimmed table counts its kept rows + the unknown
   row): LM = all parameters; DM = backbone + head (5·d + 5).
8. *Held out* = a task and its twin, because they share questions and labels: BoolQ with BoolQ-without-passage;
   Jev all (typed_all) with typed_noul (its yes/no questions on the same cases). MVS held-out tasks on Qwen2.5-0.5B:
   typed (Jev all), BoolQ, MMLU (the three single-task MVS tasks of that checkpoint, so all three regimes meet).
9. *E12 batches*: random pools of 50 batches sorted by length inside the pool, batches shuffled (same data per epoch,
   identical for both sides). Reason: compute. Mixing 25-token and 600-token prompts at random pads most batches to
   ~600 tokens (about 2× the cost). Single-task runs keep E1's plain random order.
10. *Input bits (E13 item 3)*: E10's code length of the inputs' own text (`shrinklab/entropy.py`, eager attention,
    with and without a start token), on a fixed subsample of 200 test inputs per task (rng seed 1), for every saved
    model right after training; for a DM, its backbone with the PRETRAINED final norm and output layer re-attached
    (a tied table is untied: the output keeps the pretrained table). For a tied trimmed LM a dropped token costs
    −log2 P(unknown) + log2(number of dropped tokens), a valid code. "Before" = the pretrained model whole and cut at
    the same depths (`run_base.py`).

**Budget (GPU-hours, H200, from E1/E9 timings: one 3-epoch run of Qwen2.5-0.5B ≈ 6 min BoolQ, 10 typed_all, 12
MMLU; Pythia-410M ≈ 5–7).** Per (checkpoint, task, side): 4 learning rates + cut 1/2 + cut l* + bits ≈ 0.7–1.4 h.
* MVS: references 0.5; E11 single-task 12 jobs ≈ 12; E12 on Qwen2.5-0.5B (all 8 tasks and 3 held out, 2 sides,
  ≈ 50–60 min each) ≈ 8. Total ≈ 20 GPU-h → about 4 h on our 6 GPUs if they are free.
* Then, in the brief's order: pooling + trim (+ 1/4, 3/4 cuts) for the 12 MVS jobs ≈ 7; the 1.5B/1.4B checkpoints;
  the full held-out rotation on Qwen2.5-0.5B (3 more families) ≈ 6; soft labels ≈ 2; held-out workflow ≈ 2.
* That does not all fit by 7:00. Budget cut fixed now: the 1.5B/1.4B checkpoints get the full model only (no cuts),
  with the two middle values of their grid (2.1e-6, 4.1e-6) for BOTH sides, on Qwen2.5-1.5B typed_all, BoolQ, MMLU
  and Pythia-1.4B IMDB, typed_all, BoolQ (≈ 10 GPU-h). Whatever has not started by ~5:30 is dropped and listed in
  the report. Width pruning is dropped now (no time to build and check it).

**Submitted 23:27** (arrays on both GPU partitions, H200, `--exclude=node4301`, `--requeue`; job lists and
`array.sbatch` in `E11_equal_training/cluster/`; ids also in `cluster/submitted_ids.txt` on the cluster):
* 31028781 `e11base` (2): prompted references + pretrained input bits, Qwen2.5-0.5B and Pythia-410M.
* 31028784 `e11mvs` (12): single-task MVS, Qwen2.5-0.5B {MMLU, typed_all, BoolQ} then Pythia-410M {IMDB, typed_all,
  BoolQ}, DM and LM each.
* 31028787 `e12mvs` (8): Qwen2.5-0.5B all8, ho_typed, ho_boolq, ho_mmlu × {DM, LM}; waits for the six Qwen tasks of
  31028784 (`afterany:<id>_0…_5`), whose chosen learning rates its rule needs.
* 31028788 `e11ext` (12, nice 50): pool_mean, trim, cut 1/4 and 3/4, each after its own MVS task (`aftercorr`).
* 31028811 `e11x15` (14, nice 100): Qwen2.5-1.5B {typed_all, BoolQ, MMLU} and Pythia-1.4B {IMDB, typed_all, BoolQ},
  full model only, learning rates {2.1e-6, 4.1e-6} for both sides (budget cut above); then the references of
  these two checkpoints.

**23:30 — the cluster is full; resubmitted with short slots and a smaller grid.** The 23:27 jobs (6 h limit) were
estimated to start on Dec 3 (`squeue --start`). Causes: our fair share has fallen to 0.084 after the E1–E10 runs
(`sshare`), and 238 higher-priority jobs wait in `mit_preemptable` alone (`sprio`); `mit_normal_gpu` is booked until
Dec 3 for any length. `sbatch --test-only` in `mit_preemptable`: a 30-min job ~4:18, a 45-min job ~4:40, a 1 h job
~7:00, for H200, H100, B200 and RTX PRO 6000 alike (an untyped `--gres=gpu:1` is refused on this cluster). So:
* Everything cancelled before it started (31028781–31028811, 31029120–23, 31029471–89) and resubmitted to
  `mit_preemptable` only, H200, `-t 00:30:00`, 4 CPUs, 48 GB. Every task is resumable: 4 min before the limit the
  batch script sends SIGTERM to python, which (inside a training loop) saves a checkpoint at the next step and exits;
  the task then requeues itself (`scontrol requeue`). Checkpoints also every 10 min.
* **Budget cut (same for both sides):** the single-task learning-rate grid is reduced to the two values that E1/E9
  chose most often at this size, {4.1e-6, 8.2e-6} (E1 decision models and E9 generative fine-tuning, Qwen2.5-0.5B
  and Pythia-410M: 11 of 13 and 8 of 13 choices fell on these two or next to them), for LM and DM alike; 3 epochs
  kept everywhere. The 1.5B/1.4B runs keep {2.1e-6, 4.1e-6}.
* Order (nice values): Qwen2.5-0.5B references and single-task MVS (0) → E12 MVS (10, after the Qwen single-task
  rates) → Pythia-410M references and single-task MVS (20) → pooling/trim/quarter cuts (50, each after its own MVS
  task) → 1.5B/1.4B (100). Ids: `cluster/submitted_ids.txt` (baseQ 31030419, mvsQ 31030420, e12 31030421,
  baseP 31030422, mvsP 31030423, extQ 31030425, extP 31030441, x15 31030443).
* Expected: at most 4 GPUs (our cap in `mit_preemptable`) from ~4:20, i.e. ~11 GPU-hours by 7:00, against ~14
  for the MVS with the reduced grid. The Pythia part of the MVS is the most likely to be late.

**23:38 — first jobs running.** With the 30-min slots the scheduler backfilled four tasks within ~5 min of
submission (all H200: node4601, node4603, node4802): Qwen2.5-0.5B references, and MVS MMLU DM, MMLU LM, typed_all DM.
`E13_information/analyze_e13.py` (CPU analysis: matched ratios with bootstrap, contributions of each modification,
regimes, pseudo-Jev calibration, I_V, input bits, complementarity, figures) written and run end to end on the
Pythia-70M test outputs.

**23:50 — rest of the queue submitted (lower priority, same 30-min resumable slots, H200).**
* `e12ext` 31032277 (nice 150): full held-out rotation on Qwen2.5-0.5B (IMDB, AG News, ANLI; with the MVS's typed,
  BoolQ and MMLU that covers all 6 families) and one held-out Jev workflow, DM and LM. Workflow rule: the
  alphabetically first of the four (`agent_trace_observability`; 1,270 of 5,000 typed_all training items, 254 of 1,494
  typed_noul; 500 of 2,000 typed_all test items), so the choice is not made by looking at results.
* `e12soft` 31032281 (nice 180): soft labels (teacher's averaged probabilities on Jev's two tasks), all 8 tasks, DM
  and LM.
* `e13lay` 31032282–90 (nice 200): E13 item 2, per-layer bits and MDL (E7's sweep, probes on GPU, learning curves cut
  to 64/512/all items) for the frozen base, DM full, LM full, DM l*, LM l* of each MVS (checkpoint, task); 2,000 train /
  500 val / all 2,000 test items; each waits for its two MVS tasks.
* `e13ret` 31032291–92 (nice 200): E13 item 5, cross-task retention (probes for all 8 tasks on the final hidden state
  of every trained full model and the frozen base; 2,000/500/1,000 items per task).
* `E13_information/run_e13_probes.py` tested on the Mac (Pythia-70M test models) for both commands.
* Reference: the "pseudo-Jev" comparison uses Jev's published typed-decisions numbers (72.7%, ECE 0.144) as a
  reference only; we never train on Jev's answers (the soft labels are the benchmark teacher's probabilities).

**00:04 — slots work.** The first three tasks reached the 26-min mark: each got USR1, python saved a checkpoint at
the next step ("stop signal: checkpoint at step 270, exiting") and the task requeued itself; they resume from the
checkpoint. Qwen2.5-0.5B references done (14 min): pretrained whole-model input bits 1.12 bits/char on IMDB, as E10.

**00:10 — bug found and fixed in the DM's probe initialisation (LP-FT).** Qwen2.5-0.5B typed_all DM cut after 12
blocks: training loss ~20 at the start, validation accuracy 0.543 at the end, below its own probe (0.582); even the
full DM started at loss 4.4 (averaged over the first 100 steps) although its probe reads 0.636. Cause: the probe is
fitted on per-feature standardised features (as E1) and copied into the head on raw features (weight / spread).
Qwen2.5's dimension 490 is nearly constant after the final norm (spread 0.019 for the whole model and 0.005 after 12
blocks, against a median of 1.7 and 1.2 over the 896 features; checked on 96 items), so its raw head weight became
37–295 against < 8 for every other feature. Fine-tuning moves that dimension a little, and the logits explode.
* Fix (`eqlib.lp_init`): each feature's spread is floored at the median spread before fitting the probe, so no
  near-constant feature can get a huge raw weight. Applies to every DM from now on (single-task and E12).
* The three Qwen2.5-0.5B DM tasks that had used the old initialisation (MMLU and typed_all: LR search done, cuts in
  progress; BoolQ: just started) were held, their results moved to `E11_equal_training/results_lpinit_v1/` and their
  models to `~/orcd/pool/ckpt/e11_lpinit_v1/` (kept as the record of the problem), and they restart from scratch with
  the fix. Old numbers for reference: typed_all full DM 0.707 val / 0.688 test (lr 4.1e-6; 0.706 at 8.2e-6), cut-12
  DM 0.543 val / 0.552 test; MMLU full DM 0.434 val at 4.1e-6. E1's decision models used the same initialisation;
  their full-depth results looked normal (typed_all 0.712 val), so this mainly hurts cut models.
* LM side unchanged (it starts from the pretrained output layer; no probe).

**00:41 check-in.** All six Pythia-410M single-task MVS tasks finished (12–22 min each; IMDB, typed_all, BoolQ × DM,
LM; full + cut 1/2 + cut l* + input bits). No failures (`sacct`, logs). Found two scheduling problems and one more
DM-training problem:
* *Priority inversion.* Requeued tasks lose their queue age (Slurm counts age from the last eligibility), so the
  never-started 1.5B/1.4B jobs (nice 100) had overtaken the requeued Qwen MVS tasks. Fixed with `scontrol update`:
  `e11x15` now waits for all MVS and E12-MVS tasks (`afterany`), `e12ext`/`e12soft` for E12 MVS; nice values spread
  wider than the age a job can gain overnight (~4.6 per minute): ext 1000, x15 1200, e12ext 1800, e12soft 2400,
  E13 probes 3000; MVS and E12 MVS stay at 0/10.
* *DM training exploded whenever the probe was weakly regularised.* Even with the 00:10 floor, the DM's training loss
  averaged 6–13 nats over its first 100 steps on typed_all (Pythia-410M; probe C = 1.0 chosen on validation accuracy)
  and only recovered late (val 0.635/0.641 at the two rates, no better than its probe's 0.639), while the LM fell
  smoothly from 1.2 (val 0.715). Every DM whose probe had C = 0.01 (IMDB, BoolQ, MMLU, both families) trained
  smoothly (0.40, 0.66, 0.92 at step 100). Qwen2.5's BoolQ and typed_all probes had just picked C = 10.
  **Fix (rule, before any further DM run): the LP-FT probe uses C = 0.01 always** (the strongest value of E1's grid),
  so the head starts small and calibrated. DMs that already used C = 0.01 (Pythia IMDB and BoolQ, Qwen MMLU) are
  unaffected and kept; Pythia IMDB's DM ran before the 00:10 floor, but at C = 0.01 its largest raw head weight is
  0.16, so the floor makes no material difference (noted as a small inconsistency). Rerun from scratch: Qwen2.5-0.5B
  typed_all and BoolQ DM (held, results moved to `results_lpinit_v2/`, released) and Pythia-410M typed_all DM (moved
  to `results_lpinit_v2/`, resubmitted as 31039521; its ext task now waits for it).
* Implication for E1/E9 (to check in daylight): E1's DMs used C chosen on validation accuracy and plain
  standardisation; on Jev's tasks that may have under-trained them, which would explain part of E9's finding that the
  generative LM beats the K-way DM on Jev's tasks (by 3–6 points).
* Early numbers (test accuracy, LM vs DM, same base model and recipe): Pythia-410M IMDB 0.928 vs 0.927 (cut at 12:
  0.926 vs 0.926); BoolQ 0.734 vs 0.752; Qwen2.5-0.5B MMLU 0.488 vs 0.484 (cut at 12: 0.287 vs 0.283; prompted
  0-shot 0.496); typed_all LM 0.730 (DM pending the rerun).

**01:00 — spread the queued work over GPU types.** When the Pythia tasks finished, other users' jobs took the freed
H200s; at 00:57 only one of our tasks was running. In `mit_preemptable`, 17 higher-priority jobs wait for H200s, 3 for
H100s, 2 for B200s and 4 for RTX PRO 6000s (`sprio`, `squeue`). A job can name only one GPU type (an untyped
request is refused here) and `scontrol update` cannot change it, so the pending arrays were cancelled and resubmitted
with disjoint work per type (same job lists, dependencies and nice values; fp32 with TF32 off computes the same on all
of them, and every model fits): E12 MVS tasks 4–7 (held-out BoolQ and MMLU) on H100 (31039862; tasks 0–3 stay on
H200 as 31030421); pooling/trim/quarter cuts on H100 (31039865, 31039871, 31039877 for Pythia typed_all DM after its
rerun); the 1.5B/1.4B jobs on B200 (31039878; 180 GB); held-out rotation, workflow and soft labels on RTX PRO 6000
(31039881, 31039893; 96 GB); E13 probes on H100 (31039897–31039903). MVS single-task tasks stay on H200.

**01:56 check-in 2.** 19 commands finished, no errors. The H100 resubmission paid off: 3 pooling/trim/quarter-cut
tasks running on H100s. **Mistake found:** the Qwen2.5-0.5B MMLU DM task (31030420_0) had been put on hold at 00:55
while it was running; the hold took effect when it requeued itself at its slot end, so it sat held for about an hour
and blocked E12 (which waits for all six Qwen single-task tasks). Released at 01:57.
* With the DM fixes (floor + C = 0.01) the DM's training loss at step 100 is now 0.8–1.0 (Qwen BoolQ, both rates),
  like the LM's, instead of 6–20.
* Qwen2.5-0.5B, test accuracy, DM vs LM (same base, recipe, items): typed_all **0.767 vs 0.730** (DM lr 8.2e-6;
  the old-initialisation DM had 0.688), cut at l* = 15: 0.762 vs 0.726, cut at 12: 0.652 vs 0.637; BoolQ 0.807 vs
  0.820, l* = 13: 0.798 vs 0.787, 12: 0.734 vs 0.757; MMLU (new DM) 0.462 vs 0.488.
* The DM's result moves by up to 8 points with the probe initialisation (typed_all 0.688 → 0.767), the LM's training
  needs no such care. The comparison is reported with the fixed rule; the old runs stay in `results_lpinit_v1/v2/`.

**02:00 — E12 MVS unblocked and moved to H100.** Our 4-GPU cap was full of pooling/trim tasks on H100s while the
higher-priority work waited for H200s that other users held. All six Qwen single-task learning rates are chosen
(DM: typed_all 8.2e-6, BoolQ 4.1e-6, MMLU 8.2e-6; LM: 8.2e-6, 8.2e-6, 4.1e-6), so E12's rule (median per side) is
fixed: **8.2e-6 for both DM and LM**. Hence: the remaining MMLU DM work (cut at l* + bits) resubmitted on H100
(31045402; its ext task 31045445 after it), and all 8 E12 MVS runs resubmitted on H100 with no dependency (31045409,
nice 10, ahead of the ext tasks for the next free slot). Downstream dependencies updated (`scontrol update`).
Pythia-410M typed_all DM rerun with the fixed initialisation: 0.736 test (LM 0.730).

**02:29 quick check.** E12 MVS running on 4 H100s (all8 DM/LM, held-out typed DM/LM): 36,494 mixed items (6,843
steps; 5,625 for held-out typed), lr 8.2e-6 on both sides as the rule gives, DM probe (C = 0.01) 0.628 on the mixed
validation set, step-100 loss 0.78 (DM) and 0.76 (LM); ~210 steps/min with length-bucketed batches, so ~35 min of
training per run.

**03:07 check-in 3.** 22 commands finished, no errors, no held tasks. E12: held-out typed LM done (Jev all held out
0.417 test, = the prompted base model's 0-shot 0.417; Jev yes/no held out 0.647 vs prompted 0.505; on its trained
tasks IMDB 0.935, AG News 0.917, BoolQ 0.773, MMLU 0.450). The other seven E12 MVS runs are between slots (3 running
on H100, 4 queued). The MMLU DM rest (31045402) is first in our queue but waits for an H100. 1 GPU of our 4 idle
for lack of a free H100 at the moment.

**04:16 check-in 4 — the MVS is complete.** 35 commands finished, none failed. Done: references (Qwen2.5-0.5B,
Pythia-410M), all 12 single-task MVS tasks (full + cut 1/2 + cut l*, both sides; DM reruns with the fixed
initialisation), all 12 ext tasks (mean pooling, trim, cut 1/4 and 3/4), all 8 E12 MVS runs (all8 and held-out
typed/BoolQ/MMLU, both sides), input bits for every saved model. Running now: held-out rotation (RTX PRO 6000).
* `sbatch --test-only` now estimates ~12:00 for a new 30-min job on any GPU type; the 1.5B/1.4B jobs (B200) had not
  started. With ~2.7 h left, the 1.5B/1.4B work is cut to what answers the core question best and moved to the
  RTX PRO 6000 pool, which is giving us slots: Qwen2.5-1.5B typed_all (31055288; does an LM 3× larger reach the 0.5B
  DM's 0.767?), then Qwen2.5-1.5B BoolQ and Pythia-1.4B typed_all (31055289), then the Qwen2.5-1.5B references
  (31055290). Qwen2.5-1.5B runs use gradient checkpointing on both sides (same arithmetic, less memory: 96 GB cards).
  The other x15 tasks stay queued on B200 and will run only if those free up.
* E12 MVS results (Qwen2.5-0.5B, test, DM / LM): all 8 tasks trained together: IMDB 0.929/0.932, AG News 0.922/0.922,
  BoolQ 0.784/0.780, BoolQ-closed 0.647/0.642, ANLI 0.457/0.451, MMLU 0.439/0.434, Jev all 0.778/0.771, Jev yes/no
  0.852/0.833. Held out (no example of the family): Jev all 0.322/0.417 (prompted base 0-shot 0.417), Jev yes/no
  0.507/0.647 (0.505), BoolQ 0.552/0.581 (0.636), BoolQ-closed 0.567/0.585 (0.399; few-shot 0.608), MMLU 0.326/0.359
  (0.496).

**04:30–04:55 — report drafted; queue state; a check of E1's probe initialisation.**
* `06_results/REPORT_overnight.md` now has all six sections (core answer per regime, Shannon, caveats and next
  steps, proposed paper edits, rebuild); numbers from the 04:17 analysis run, to be refreshed in the final pass.
* Queue at 04:30: 4 GPUs busy (3 held-out-rotation slots on RTX PRO 6000, 1 layer sweep on H100). The 1.5B/1.4B
  tasks on RTX PRO (nice 1100–1250) and the MMLU LM ext task (nice 1000) are ahead of the rotation (nice 1800) in
  priority (`sprio`), so they take the RTX PRO slots as the rotation's 30-min slots end. Nothing changed by hand.
* E1 check (read-only): `shrinklab/models.fit_probe` picks C in {0.01, 0.1, 1, 10} on validation accuracy and has no
  spread floor, the rule that failed tonight. E1's Qwen2.5-0.5B DM on typed_all started from a C = 1.0 probe
  (`val_accuracy_before` 0.636 = that probe's validation accuracy in `results_cluster_qwen/probe_summary.csv`) and
  scored 0.6875 on test, the same as E11's first DM with that initialisation (0.688; 0.767 after the fix). E9's
  fine-tuned LM on the same task: 0.714. Where E1's probe picked C = 0.01 (Qwen2.5-0.5B BoolQ, MMLU) E1's DMs agree with
  E11's within 2 points. C = 0.1 was picked for Qwen2.5-1.5B typed_all and Qwen2.5-0.5B typed_noul. Nothing in E1/E9
  was changed; the report proposes re-running those DMs (next step 1) and flags E9's Jev comparison as uncertain.

**05:25 check-in 5.** 36 commands finished, none failed, nothing held. New since 04:16: the MMLU LM's ext variants
(trim, cut 1/4, 3/4), and the E13 layer sweep for Pythia-410M IMDB (frozen base, DM/LM full, DM/LM cut at l*) plus
the frozen base on Jev all. All 4 GPUs now run the 1.5B/1.4B work on RTX PRO 6000s, as the priorities intend:
Qwen2.5-1.5B Jev all DM (first lr done: validation 0.739; second lr running), Pythia-1.4B Jev all DM and LM (first lr,
steps 800 and 600 of 939), Qwen2.5-1.5B references. Queued with checkpoints: Qwen2.5-1.5B Jev all LM (step 880 of 939),
Qwen2.5-1.5B BoolQ DM/LM (steps 286/372). About 17 min of training per learning rate at 1.5B/1.4B. The held-out
rotation (ANLI LM at step 5,400 of 5,907) waits behind them, then soft labels and the remaining E13 probes.
* Results rsynced to the Mac and `analyze_e13.py` run for real (no E13_OUT): tables and figures now in
  `04_experiments/E13_information/analysis/`, copied to `06_results/tables/` (`e11_*`, `e12_*`, `e13_*`) and
  `06_results/figures/` (new names only; nothing existing touched). Figure labels now use task names (Jev all,
  BoolQ w/o passage, ...) and the input-bits figure has one shared x label (they overlapped).
* With the MMLU LM's variants on its curve, Qwen2.5 MMLU's matched ratio for the full DM is 0.78 [0.75, 0.80]
  (0.75 without them).
* GPU use to 05:00 (sacct, every requeued slot): 17.4 GPU-hours (H200 5.5, H100 9.2, RTX PRO 6000 2.6).

**05:45 — E13 per-layer bits recomputed with the cross-fitted temperature (analysis only).** The first finished layer
sweep (Pythia-410M IMDB, DM full) had a block (15) at 0.005 bits between neighbours at 0.60: E7's sweep picked C = 10
there on validation accuracy (0.946) and its raw test cross-entropy was 0.99 bits. Information cannot vanish at one
block of a residual stream and come back at the next, so this is the probe, not the model. Decision: in
`analyze_e13.py` every block's bits are recomputed from the saved test probabilities (`layer_test_probs.npz`) with
`info.crossfit(..., mode="temperature")`, the same calibration as every other model in E13; raw values kept as
`info_bits_raw`. Result: smooth curves; the DM's last block gives 0.721 bits, matching the DM's own I_V (0.729).
Accuracy-based quantities (E7's l*) are unaffected. Report §3/§4 updated.

**06:36–07:05 — final pass.**
* Finished since 05:25 (test accuracy, DM / LM): Qwen2.5-1.5B Jev all 0.789 / 0.791 (lr 4.1e-6 chosen on both sides;
  validation 0.745 / 0.765), Qwen2.5-1.5B BoolQ 0.842 / 0.860 (4.1e-6 both), Pythia-1.4B Jev all 0.728 / 0.698 (4.1e-6
  both); Qwen2.5-1.5B prompted references, 0-shot / few-shot: Jev all 0.453 / 0.505, BoolQ 0.766 / 0.753, MMLU 0.611 /
  0.621, IMDB 0.932 / 0.940, AG News 0.883 / 0.843, ANLI 0.405 / 0.393, BoolQ-closed 0.581 / 0.655, Jev yes/no 0.508 /
  0.488; E12 held-out IMDB 0.851 / 0.831 (prompted base 0.901).
* **Decision (06:37): hold, not cancel.** The brief asks for training to end by about 7 am. Every remaining task was put
  on hold (`scontrol hold` on 31039878, 31039881, 31039893, 31039897, 31039898, 31039900, 31039903): the four slots then
  running finish their 30 minutes and requeue as held, every task keeps its checkpoint, and Nick can release or cancel
  them (report §6). Held: Qwen2.5-1.5B MMLU and Pythia-1.4B IMDB/BoolQ (part-trained on B200s) and Pythia-1.4B's
  references; E12 held-out AG News, ANLI and the agent_trace_observability workflow; soft labels; five E13 layer
  sweeps and both retention sets.
* **Analysis fix (06:50):** the bits version of the matched ratios bootstrapped per-item *correctness* (the `corr`
  dict) instead of per-item bits, so its intervals were the accuracy ones; `analyze_e13.py` now passes the per-item
  bits and leaves E1's accuracy noise rule out of the bits table (`above_noise` empty). The accuracy tables were
  checked unchanged.
* Final analysis (06:55): 212 finished model rows; tables and figures copied to `06_results/` (new `e11_`/`e12_`/`e13_`
  names). With the 1.5B LM on the Qwen2.5 Jev all curve, the 0.5B DM's matched ratio is 1.63 [1.24, 2.16] in accuracy
  and 1.16 [0.73, 1.35] in bits; at 1.5B the readouts tie (0.95 [0.74, 1.00]). Pythia-1.4B scored below Pythia-410M on
  both sides (both at the top of their two-value lr grid), so Pythia's "> 4.0" bound is not interpreted.
* E1/E9 at 1.5B agree with tonight's runs (E1's DM from a C = 0.1 probe: 0.784 vs 0.789; E9's LM 0.791 vs 0.791): the
  probe-initialisation problem looks confined to E1's C = 1.0 probes (Qwen2.5-0.5B on Jev all).
* GPU time: 24.0 GPU-hours to 06:40 (sacct, every requeued slot), about 25 with the last slots.
* `06_results/REPORT_overnight.md` is final.

**07:07 — closing check: connection gone.** The overnight SSH master (from Nick's 22:54 login) had exited by 07:07,
and a new login needs Kerberos + Duo, so the cluster could not be checked again. Last verified state (06:44): 18
tasks pending with `JobHeldUser`; the four running slots (31039878_9/_10/_11, 31039881_2) carried the hold
(priority 0) and were due to requeue as held by 07:05. The jobs do not depend on the connection. Instructions for
the morning are in the report §6: log in, `squeue -u nickb9`, hold anything not held, then release or cancel. Nothing
else is pending on this side; `caffeinate` (12 h, from about 22:55) can be left to expire.

**15:58 — report §2 corrected; outside comparison added (no new runs).** Rechecked the "Which modifications explain
it" table against `e11` sizes and accuracies and corrected it in `06_results/REPORT_overnight.md`: cut at 3/4 buys
1.22–1.27× (was 1.19–1.27×) at −2.3 to +3.4 points (was −0.6 to +3.4; the −2.3 is Pythia-410M Jev all); cut at l*
buys 1.32–3.5× (was 1.32–2.0×; 3.5× is Pythia BoolQ at l* = 4); the trimmed input table buys 1.06–1.15× on Pythia
(was 1.06–1.07×) with LM −5.1 to +2.4 (was −3.3 to +2.4); the follow-up sentence now says both readouts stay within
about 2 points at 3/4 (was "keep their accuracy"). Separately, the results page now compares the semi-Jev with
published scores of ChatGPT, Claude, GPT-3, Llama 2, Qwen2.5 and others on IMDB, AG News, BoolQ, ANLI and MMLU, taken
from the 16 papers, model cards and leaderboards listed on the page. Undisclosed sizes are shown as third-party guesses (MEDEC, 2024) or
as "not public"; ANLI rounds pooled 1,000/1,000/1,200 to match our test. Accuracy only; nothing was trained or
evaluated for it.
