# How much smaller can a decision model be? (JEV shrinkage study)

*MIT 9.520/6.7910, Fall 2026, project 00, group 13: Nick Bernardini (solo since 2026-11-21). Built 2026-11-21.
Separate from round 1 (`~/Desktop/JEV`), which it reads but never changes.*

**Question.** A general language model writes any text; a decision model (like TypeSafe's Jev) only picks one of a
few answers. At the same accuracy, how many times fewer parameters does the decision model need, and what sets that
number?

**Candidate law.** For every task, `log10 R(u) = Δ + δ·logit(u)` (R = general size / decision size at headroom
fraction u), with R splitting exactly into output layer × task inference × adaptation. The output layer buys at most
1.6× (Pythia); the rest is set by how much more the general model must learn than the decision needs, and capped by a
knowledge floor: facts a decision needs but its input lacks cost about 1 parameter per 2 bits and cannot be learned
from labels. Full argument: `02_framework/FRAMEWORK.md`.

## Status

| | Experiment | Status |
|---|---|---|
| E0 | Shrink ratios from published GPT-3 vs T5 tables (8 SuperGLUE tasks) | **done**: shrinkage spans < 1× to > 2,900× |
| E0b | The same on Jev's benchmark (typed-decisions leaderboard, ~90 models, three families) | **done**: ≈ 230× at the teacher-agreement level |
| E1 | Pythia / Qwen2.5 ladders used three ways: prompt, probe, fine-tune | **done** 2026-11-22 on MIT Engaging: Pythia 70M–12B on 8 tasks, Qwen2.5 0.5B–14B on 5, fp32 (`cluster/README.md`); analysed |
| E2 | BoolQ with vs without its passage, and MMLU (the knowledge floor) | **done** within E1: no shrinkage where the decision needs stored knowledge |
| E3 | Decision horizon (inputs cut to their first n tokens) | **done** 2026-11-22: H3 not supported |
| E4, E5 | Pruning bound; cost of specifying a decision | stretch, protocols only |
| E6 | Calibration along the ladder | **done** 2026-11-22: H4 not supported as stated |
| E7 | Decision depth: the first layer whose linear probe decides as well as the whole model; MDL; labels needed | **done** 2026-11-25 (FRAMEWORK §6e): about half the depth (Pythia), three quarters (Qwen2.5); a further 1.3–1.6× |
| E8 | Everything in bits: usable information, information-matched R, complementarity, passage and format bits | **done** 2026-11-24 (FRAMEWORK §6d) |
| E9 | Controls: generative fine-tuning (word-output layer kept); instruction-tuned Qwen2.5 prompted | **done** 2026-11-25 (FRAMEWORK §6f): the shrinkage comes from task training; instruction tuning does not close it |
| E10 | Shannon information of the inputs: every test input's code length under all 13 models (an upper bound on the input entropy H(X)), in total and for strings of length t | **done** 2026-11-29 (FRAMEWORK §6g): inputs carry 54–969 bits (0.5–1.3 bits per character), answers at most 2; the input's bits do not predict the shrinkage |

**Headline so far (E0).** On published numbers, prompted GPT-3 needs about 2,000× the parameters of fine-tuned T5 to
match it on BoolQ, and on RTE even 175B GPT-3 never reaches 60M T5 (over 2,900×), but no more (or even fewer) on ReCoRD and COPA, where the answer is a choice
a language model scores natively and commonsense is needed. Shrinkage grows toward the ceiling. Details:
`06_results/tables/e0_summary.md`, figures in `06_results/figures/`.

**Controlled ladders (E1/E2, 2026-11-22).** Same base models used as prompted general models and as decision models
(probe or fine-tuned), same test items. When the decision's information is in the input, a decision model matches a
prompted model tens to hundreds of times its size: IMDB 49–82× measured with Pythia (75× fitted at three quarters of
the headroom, 90% CI 59–98×); Jev's typed-decisions benchmark about 30–90× against Qwen2.5 and more than 265× against
Pythia, whose prompted accuracy never leaves the floor. Almost none of it is the output layer (Δ_head 0.00–0.06 decades,
at most 1.15×, wherever the fit is not an extrapolation);
nearly all is task inference: the frozen model already holds the decision, prompting fails to read it out. When the
decision needs stored knowledge the advantage vanishes or reverses: on MMLU a decision model from Qwen2.5 needs
1.1–3.3× the parameters of the prompted model. Details: `05_process/LAB_LOG.md` (2026-11-22) and
`04_experiments/E1_student_ladder/results_cluster{,_qwen}/analysis/cross_task.md`.

**On Jev's own benchmark (E0b).** At the teacher-agreement level of typed-decisions, the best fine-tuned specialists
need about 0.11B parameters, models trained for typed decisions in general about 3.9B, and prompted general LLMs
about 26B: about 230× in all, of which only 3–7× comes from decision training without task labels. Jev (0.727)
performs like a ~24B prompted model, a ~3.8B general decision model or a ~0.1B specialist (effective sizes only).
Details: `06_results/tables/e0b_summary.md`, `06_results/figures/e0b_typed_decisions.png`.

## Start here

| Read | What it gives you |
|---|---|
| `00_brief/RESEARCH_QUESTION.md` | the question, the law, the hypotheses, what is new, scope rules |
| `02_framework/FRAMEWORK.md` | definitions, the three-part law derived step by step, predictions, E0 evidence, how it is tested |
| `02_framework/GLOSSARY.md` | every term and symbol, with units and examples |
| `01_literature/PAPERS_READ.md` | 25 papers: question, method, finding, why it matters; corrections to the brief |
| `03_data/DATA_SOURCES.md` | datasets, splits, licences, published tables, model ladders, what is reused from round 1 |
| `04_experiments/EXPERIMENTS.md` | E0–E6 at a glance, shared rules; each `E*/README.md` has the full protocol |
| `05_process/STEP_BY_STEP.md` | every command, in order, to reproduce everything |
| `05_process/LAB_LOG.md` | dated log of what was run and decided |

## Folder map

```
00_brief/            research question, hypotheses, scope
01_literature/       PAPERS_READ.md; pdfs/ (27 PDFs, downloaded)
02_framework/        FRAMEWORK.md, GLOSSARY.md
03_data/             DATA_SOURCES.md; raw/published/ (GPT-3, T5, SuperGLUE tables as CSV); processed/
04_experiments/      E0 … E6, each with README.md, scripts, results/
05_process/          STEP_BY_STEP.md, LAB_LOG.md
06_results/          final figures and tables used in the paper
07_paper/            paper and slides plan (LaTeX goes here)
cluster/             MIT Engaging: environment, prefetch, Slurm jobs, submission scripts (README.md explains)
shrinklab/           shared code: curves (the law), params (head factor), data, models, metrics, runner
scripts/smoke_test.py   2-minute offline check of every code path
notebooks/           colab_small_experiment.ipynb (course requirement: small runnable experiment on Colab)
```

## Run

```bash
PY=~/Desktop/JEV/.venv/bin/python        # the round-1 environment has every package
$PY scripts/smoke_test.py                 # 2 min, offline
$PY 04_experiments/E0_published_tables/run_e0.py
$PY 04_experiments/E0_published_tables/run_e0b.py
```
GPU experiments (E1 and what builds on it) run on MIT's Engaging cluster; how to log in, sync, submit and collect
results: `cluster/README.md`. In short, on the cluster from `~/JEV_shrinkage`:
```bash
bash cluster/submit_infer.sh pythia; bash cluster/submit_infer.sh qwen25   # prompted + probe curves
sbatch cluster/ft_diag.sbatch                                              # choose the fine-tuning recipe
sbatch --dependency=afterany:<ft_diag job> cluster/auto_ft.sbatch          # then queue fine-tuning by a fixed rule
python scripts/merge_results.py 04_experiments/E1_student_ladder/results_cluster   # after the jobs
```
The Mac pilot (`scripts/run_mac_pilot_tasks.sh`) is kept for the record; it was too slow on 8 GB.

## Constraints to keep

* No parameter count is ever stated for Jev, GPT-6 Astra or Claude Fable 5.1; Jev appears only as an effective size.
* Jev's published answers (round 1) are for research and evaluation only: never train on them.
* Course AI policy: substantive AI help is allowed with disclosure; read the main sources yourselves, verify every
  claim and result, understand all code. Keep an AI-use statement in every deliverable.
* Deadlines: presentation Dec 1–4 (8 minutes, at most 10 content slides); paper Dec 11 (5–9 pages + appendix, public
  code repository, Colab notebook).
