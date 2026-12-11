# E11–E13: the language readout vs the decision readout under identical training (overnight, 29–30 Nov 2026)

**Question.** Same base checkpoint, same transformer, identical training on both sides: how much smaller can the model
be when its readout switches from *writing* the answer (LM) to *deciding* among the listed options (DM)? In three
regimes: held out (no training on the target task), single-task, cross-trained on all 8 tasks. Plus Shannon
information (E13). Brief and every decision: `05_process/LAB_LOG.md`, 2026-11-29 night. Report:
`06_results/REPORT_overnight.md`.

| Folder | What |
|---|---|
| `E11_equal_training/eqlib.py` | lettered prompts, the two readouts, variants (cut, mean pooling, trimmed input table), training loop (resumable), LP-FT, prediction, input bits |
| `E11_equal_training/run_e11.py` | single task: learning-rate search on the full model, then the variants; `--stage mvs` (cut 1/2, cut l*) or `ext` (mean pooling, trim, cut 1/4 and 3/4) |
| `E11_equal_training/run_base.py` | references without training: prompted base model (0-shot, few-shot) in the lettered format, pretrained input bits whole and cut |
| `E11_equal_training/cluster/` | `array.sbatch` (one job-list line per array task, 30-min resumable slots) and the job lists |
| `E12_cross_training/run_e12.py` | cross-training on all 8 tasks, held-out families, held-out workflow, soft labels |
| `E13_information/run_e13_probes.py` | per-layer probe bits and MDL (E7 sweep), cross-task retention (GPU, probes only) |
| `E13_information/analyze_e13.py` | everything else (CPU): matched ratios, contributions, regimes, pseudo-Jev, I_V, input bits, complementarity, figures |

**Readouts.** LM: the whole language model, loss = −log P(correct letter) over the whole vocabulary on the token after
the prompt; scored by ranking the allowed letters. DM: backbone without output layer + 5-slot letter head (A–E) on the
last token's final hidden state (or the mean, variant `pool_mean`), letters a question lacks masked out, head started
from a logistic-regression probe (LP-FT). Sizes: LM = all parameters (tied table once); DM = backbone + head.

**Recipe (both sides).** AdamW (wd 0.01), 6% warm-up then linear decay, batch 16, clip 1.0, fp32, TF32 off, 3
epochs, seed 0 (same item order), prompts cut to 640 tokens from the left (long field to 384 as E1). Learning rates:
see the LAB_LOG (grid reduced to {4.1e-6, 8.2e-6} for both sides at 0.5B/410M for budget).

**Run.** On the cluster, from `~/JEV_shrinkage`:
`sbatch -p mit_preemptable --gres=gpu:h200:1 --exclude=node4301 -J e11mvsQ --array=0-5 --export=ALL,LIST=04_experiments/E11_equal_training/cluster/jobs_e11_mvs_qwen.txt 04_experiments/E11_equal_training/cluster/array.sbatch`.
Results: `results/<model>/<task>/<side>/` (`records.jsonl`, `preds/<variant>.npz` with test and validation scores,
`bits/<variant>.json`); models (fp32 state dicts) in `~/orcd/pool/ckpt/e11/`.
