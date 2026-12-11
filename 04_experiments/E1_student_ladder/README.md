# E1: student ladder, one model family used three ways

**Status (2026-11-21, evening): Mac pilot running** (`scripts/run_mac_pilot_tasks.sh`, results in
`results_mac_pilot/`; settings in the section "Mac pilot" below). The full ladder (2.8B–12B, full fine-tuning up to
1.4B, 5,000 labels) still needs a GPU.

## Goal and hypotheses
Measure the shrink ratio with everything held fixed except how the decision is produced, and split it into its
factors. Tests H0a, H0, H1b, H2/H2′ and gives the R decomposition (FRAMEWORK.md §3).

## Design
For every task and every ladder size N, three families on **the same items and the same prompt text**:

| Family | What is deployed | Script | Size recorded |
|---|---|---|---|
| prompt | the general model as released; answer = most likely verbalizer | `run_prompt.py` | all parameters |
| probe | frozen model + logistic regression on the last-token state at 1/4, 1/2, 3/4 and full depth | `run_probe.py` | embedding + kept blocks + K-way head |
| finetune | backbone without LM head + K-way linear head, trained on labels | `run_finetune.py` | backbone + head |

* **Tasks.** Tier 1 (by Nov 29): IMDB, AG News, BoolQ, BoolQ without passage (= E2), and Jev's benchmark
  typed-decisions as `typed_noul` (its 600 yes/no test decisions) and `typed_all` (all 2,000, options A–E masked per
  question). Tier 2: ANLI, MMLU.
* **Ladders.** Pythia 70M → 12B for prompt and probe; fine-tuning 70M → 1.4B (2.8B with `--lora_r 16` if time).
  Qwen2.5 0.5B → 14B for MMLU and BoolQ without passage, where Pythia stays near chance.
* **Data.** 5,000 train / 1,000 val / 2,000 test items per task, seed 0; long fields cut to 384 tokens.
* **Fine-tuning: LP-FT** (Kumar et al. 2022). The head starts from a logistic regression fitted on the frozen
  last-token features (C chosen on validation); then the whole model is trained: AdamW, 3 epochs, batch 16, linear
  warm-up (6%) then decay, gradient clipping 1.0; learning rate from three values a factor 2 apart, chosen on
  validation: {2.7e-6, 5.5e-6, 1.1e-5} below 200M parameters, {2.1e-6, 4.1e-6, 8.2e-6} for 200–600M, {1e-6, 2.1e-6,
  4.1e-6} above. Chosen on 2026-11-21 by `cluster/ft_diag.sbatch` (five recipes on Pythia-70M/160M x typed_noul/IMDB)
  and a rule fixed before it finished (`cluster/pick_recipe.py`: best mean validation accuracy; 0.817 against 0.815
  for a random head trained 3 epochs). One epoch, the Mac's recipe, ended below its own starting point on noisy
  labels (LAB_LOG 2026-11-21, 21:55).
* **Precision: fp32 by default**, with TF32 matrix multiplies off on CUDA (TF32 keeps fp16's 10-bit mantissa;
  `SHRINK_TF32=1` turns it on). bf16 badly corrupts small Pythia models:
  Pythia-70M in bf16 gave the fp32 answer on 1 of 16 BoolQ prompts, on CPU and Mac GPU alike
  (`scripts/check_precision.py`, LAB_LOG 2026-11-21). A lower precision is allowed only per model, with `--dtype`,
  after the check passes (Pythia-1B in fp16: 32/32 answers identical, largest log-probability gap 0.010).
* **Prompting.** Zero-shot primary; 5-shot as a robustness check (`--shots 5`).
* **Zero-pretraining reference.** Round 1's TF-IDF logistic regression (IMDB ≈0.4M parameters, 90.4%; AG News ≈1.8M,
  92.4%) can be drawn on the same axes as a reader with no pretraining (DATA_SOURCES.md §5).

## Steps (GPU)
```bash
for T in imdb ag_news boolq boolq_closed; do
  python 04_experiments/E1_student_ladder/run_prompt.py   --task $T --ladder pythia
  python 04_experiments/E1_student_ladder/run_probe.py    --task $T --ladder pythia
  python 04_experiments/E1_student_ladder/run_finetune.py --task $T --ladder pythia --save_dir /content/ckpt
done
python 04_experiments/E1_student_ladder/analyze.py --B 500
```
Qwen2.5 for knowledge tasks: same commands with `--ladder qwen25` and `--results 04_experiments/E1_student_ladder/results_qwen`.

## Outputs
* `results/{prompt,probe,finetune}_summary.csv`: one row per model (and layer), with parameter counts and all metrics.
* `results/preds/<family>/<task>/<model>.npz`: per-item probabilities (inputs to the bootstrap, E3 and E6).
* `results/finetune_lr_search.csv`: every learning rate tried.
* `results/analysis/law_fits.csv`: per task, floor, ceiling, Δ and δ for total / infer / adapt / prefix, Δ_head,
  log10 R at u = 0.25, 0.5, 0.75, all with 90% intervals; `matched_ratios.csv`; `cross_task.md` (H0, H1, LOTO, H3);
  `curves_<task>.png`.

## How to read the result
* Δ_total: decades of shrinkage at half-way accuracy (2 = 100×). Its interval above log10 R_head rejects H0a.
* Δ_infer large and Δ_adapt small: the small general model already holds the decision; prompting is what fails (H1b).
* δ_total > 0: shrinkage grows toward the ceiling (H2′).
* Flagged fits ("bound") mean one curve never rises inside the ladder: report the nonparametric ratio, often a bound.

## Cluster run (what actually ran: MIT Engaging, from 2026-11-21)
* The full design above: Pythia 70M–12B prompted (zero- and 5-shot) and probed on all eight tasks; fine-tuning
  70M–1.4B with the recipe above; Qwen2.5 0.5B–14B prompted and probed on typed_noul, typed_all, boolq_closed, boolq
  and mmlu, fine-tuned at 0.5B and 1.5B. fp32 on one H200 per job. How to run and collect: `cluster/README.md`.
* Results: `results_cluster/` (Pythia) and `results_cluster_qwen/` (Qwen2.5), each built from per-job folders under
  `parts/` by `scripts/merge_results.py`; `results_ftdiag/` holds the recipe test and `ft_diag_report.md`.
  Fine-tuned models are saved on the cluster in `~/orcd/pool/ckpt/<task>/<model>` for E3.

## Mac pilot (stopped 2026-11-21 at 20:35; kept for the record)
* Same code, smaller run: 2,000 train / 300 val / 1,000 test items per task (typed_noul 1,494 / 306 / 600;
  typed_all 2,000 test = the whole benchmark test set).
* Prompt and probe: Pythia 70M, 160M, 410M (fp32), 1B, 1.4B (fp16, checked as above). Zero-shot first, then 5-shot
  for every task at the end of the queue.
* Fine-tuning: full (LP-FT, but 1 epoch at {1e-5, 3e-5}: the recipe before the cluster test) for 70M and 160M only;
  full fine-tuning above 160M does not fit in 8 GB, and
  LoRA at 410M was too slow here (dropped). Gradient checkpointing (gradients identical with and without it,
  checked to 0.0).
* `analyze.py --results 04_experiments/E1_student_ladder/results_mac_pilot` also handles `finetune_lora` (if any) and
  `prompt_k5`, reads Jev's effective size off every curve (`jev_reference` in config.json) and writes a readable
  `analysis/summary_<task>.md` per task (and `bykind_typed_all.csv`: accuracy on yes/no, choice and score questions).
* Floor of the curves for typed-decisions tasks: the most frequent answer of each question type, learned on train
  (the card's "prior", which a decision model learns without reading the case).

## Compute estimate
Prompt and probe up to 12B: forward passes only, about 1 GPU-hour per task on an A100. Fine-tuning 70M–1.4B with two
learning rates: about 1–2 GPU-hours per task. Full fine-tuning of 1.4B needs about 24–30 GB (A100 40 GB); on a 16 GB T4
use `--lora_r 16` from 410M up and note it in the lab log.
