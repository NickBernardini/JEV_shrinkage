# Overnight report, 29–30 Nov 2026: one checkpoint, two readouts, identical training (E11–E13)

> **Status: final, 07:00.** Minimum set complete, plus part of every extension (§1). Every number below comes from
> `04_experiments/E13_information/analysis/` (written by `analyze_e13.py` from the saved test predictions; copies in
> `06_results/tables/` and `06_results/figures/` under `e11_*`, `e12_*`, `e13_*`); the run-by-run record is
> `05_process/LAB_LOG.md`. Unfinished runs were put on hold at 06:37 and can be resumed (§6).

**Bottom line.**

* **Trained identically, a general model switched to deciding is about the same size.** With the same base
  checkpoint, data, steps, learning-rate rule and test items, the decision readout (DM) and the language readout (LM)
  land within 4 points of each other in all nine single-task pairs, either side ahead, and the matched size ratio
  DM/LM has a median of 1.03 over the 34 DM variants that clear the noise rule (range 0.6–2.8). The only systematic
  saving is the output layer itself: 1.08–1.15× for Pythia (separate output table) and 1.00× for Qwen2.5, whose output
  layer *is* the input table.
* **Per regime.** *Single-task*: the DM is ahead on Jev all at 0.5B (+3.7 points with Qwen2.5, worth an LM 1.6× larger
  [1.2, 2.2] once Qwen2.5-1.5B is on the curve) but tied at 1.5B (0.789 vs 0.791); the LM is ahead on BoolQ (−1.3 points
  at 0.5B, −1.8 at 1.5B) and MMLU (−2.6); Pythia's pairs are within 3 points either way. *Cross-trained on all 8
  tasks*: equal (DM +0.5 points on average; every task's interval contains 0). *Held out*: the LM transfers better on
  Jev, BoolQ and MMLU (by 2–14 points), the DM on IMDB (+2.0); both stay at or below the prompted base model, except
  the LM on Jev yes/no.
* **So E1's large ratios measure task training, not the decision format** (as E9 said; this run confirms it with
  identical training and the same lettered format on both sides, and adds cut, pooled, trimmed and 1.5B/1.4B models).
* **Shannon.** Trained alike, the two readouts carry the same bits about the answer (within 0.07), pooled each adds at
  most 0.11 bits to the other, and their per-block probe profiles coincide (Pythia IMDB). Single-task training costs
  little language (+0.03 bits per character or less on other tasks' inputs for Qwen2.5, +0.10–0.25 for Pythia);
  cross-training costs ten times more (+0.36–0.39); cutting blocks costs most (2–7 bits per character after half the
  blocks, against 0.75–1.6 for the whole model). Held-out tasks get at most 0.08 usable bits from either readout,
  except IMDB (0.43).
* **The DM's probe initialisation (LP-FT) had two pitfalls, found and fixed tonight**; together they moved
  Qwen2.5-0.5B's DM on Jev all from 0.688 to 0.767. E1 used the same probe rule, and its Qwen2.5-0.5B DM on Jev all
  scored the same 0.688, below E9's fine-tuned LM (0.714); at 1.5B, where E1's probe was better regularised, E1 and E9
  agree with tonight's runs. So E9's "writing the answer does as well or better on Jev's tasks" may partly reflect an
  under-initialised DM at 0.5B (§4, item 4; nothing in E1/E9 was changed).

## 1. What ran, what was dropped, and why

**Cluster.** Nick's 22:54 login stayed open all night (no Duo needed); `caffeinate` kept the Mac awake. Our fair share
had fallen to 0.08 after E1–E10, and 6-hour jobs were estimated to start on Dec 3. Everything therefore ran as
resumable 30-minute slots (checkpoint and self-requeue 4 min before the limit; the scheduler backfills short jobs),
first on H200s, then also on H100s, RTX PRO 6000s and B200s when H200s were taken (fp32 with TF32 off computes the
same on all of them). At most 4 GPUs at a time (our cap).

**Ran (minimum viable set, complete).**

| Part | What | Models |
|---|---|---|
| References | prompted base model, 0-shot and few-shot, lettered format, all 8 tasks; pretrained input bits, whole and cut | Qwen2.5-0.5B, Pythia-410M |
| E11 single-task | DM and LM, full + cut at 1/2 + cut at E7's l*, then mean pooling, trimmed input table, cut at 1/4 and 3/4 | Qwen2.5-0.5B: Jev all, BoolQ, MMLU; Pythia-410M: IMDB, Jev all, BoolQ |
| E12 | cross-trained on all 8 tasks; held out: Jev (all + yes/no), BoolQ (+ without passage), MMLU | Qwen2.5-0.5B, DM and LM |
| E13 | answer bits (I_V) for every model; input bits for every saved model; LM–DM complementarity | all of the above |

**Extensions that finished.**

| Part | What | Models |
|---|---|---|
| E11 | the MMLU LM's trimmed table and cuts at 1/4 and 3/4 | Qwen2.5-0.5B |
| E11 at 1.5B/1.4B | DM and LM, full models only | Qwen2.5-1.5B: Jev all, BoolQ (+ prompted references, all 8 tasks); Pythia-1.4B: Jev all |
| E12 | held out: IMDB | Qwen2.5-0.5B, DM and LM |
| E13 item 2 | per-layer bits and MDL | Pythia-410M IMDB (frozen base, DM/LM full, DM/LM cut at l*); frozen base on Jev all |

**Held at 06:37, not finished (each keeps its checkpoint; §6 says how to resume).** The brief asked for training to
end by about 7 am, so at 06:37 every remaining task was put on hold (`scontrol hold`). The four slots then running
(31039878_9, _10, _11 and 31039881_2) were confirmed held at 06:44 and were due to end by 07:05 and requeue as held;
the overnight SSH connection closed before 07:07, so that last step could not be checked (first thing to look at
with `squeue -u nickb9`, §6). Held: E12 held-out AG News, ANLI (LM at step 5,400 of 5,907) and one Jev workflow
(agent_trace_observability); soft labels (not started); Qwen2.5-1.5B MMLU and Pythia-1.4B IMDB and BoolQ (started at
06:10 on B200s, part-trained) and Pythia-1.4B's prompted references; five E13 layer sweeps and both cross-task
retention sets (E13 item 5).

**GPU time:** 24.0 GPU-hours to 06:40 (sacct, every requeued slot: H100 9.3, RTX PRO 6000 8.9, H200 5.5, B200 0.2),
plus the last slots (due to end by 07:05), so about 25 in all.

**Dropped or cut, with reasons.**
* *Width pruning*: dropped at the start (no time to build and check it).
* *Learning-rate grid*: two values {4.1e-6, 8.2e-6} instead of four, for both sides (budget; these are the values E1/E9
  chose most often at this size); {2.1e-6, 4.1e-6} at 1.5B/1.4B. Eight of the twelve small full models and all six
  1.5B/1.4B models chose the larger value, so a wider grid could raise both sides (§4).
* *1.5B/1.4B checkpoints*: full models only (no cuts); the three most informative (checkpoint, task) pairs ran first on
  RTX PRO 6000s and finished; the rest were held (above).
* *Held-out rotation on the larger checkpoints*: not attempted.

**Deviations from the brief, each logged before use.** Prompts cut from the left at 640 tokens (never losing the
options); a held-out task is held out together with its twin that shares its questions (BoolQ with BoolQ-without-
passage, Jev all with Jev yes/no); E12 batches are length-bucketed (same data per epoch, identical for both sides;
2× less padding); the DM's probe initialisation was fixed twice (§4).

## 2. The core answer per regime

Test accuracy on the same 2,000 test items per task (Jev yes/no: 600), lettered prompts for every model. DM − LM
with a 90% paired-bootstrap interval. "Matched R" = LM size needed to reach the DM's accuracy ÷ DM size, read off the
LM's accuracy-vs-size curve built from all its variants (cuts, trim) and the family's 1.5B/1.4B LM where it ran, with
E1's conventions and noise rule ("> x": no LM variant gets there, a lower bound; intervals from a paired bootstrap over
test items).

### Single-task (E11): within a few points, ratio ~1

| Model | Task | Prompted (best of 0/few-shot) | LM | DM | DM − LM | Size LM / DM | Matched R (full DM) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | Jev all | 0.432 | 0.730 | **0.767** | +0.037 [+0.025, +0.051] | 1.00 | 1.63 [1.24, 2.16] |
| Qwen2.5-0.5B | BoolQ | 0.636 | **0.820** | 0.807 | −0.013 [−0.025, 0.000] | 1.00 | 0.81 [0.79, 0.92] |
| Qwen2.5-0.5B | MMLU | **0.496** | 0.488 | 0.462 | −0.026 [−0.042, −0.011] | 1.00 | 0.78 [0.75, 0.80] |
| Qwen2.5-1.5B | Jev all | 0.505 | 0.791 | 0.789 | −0.002 [−0.012, +0.008] | 1.00 | 0.95 [0.74, 1.00] |
| Qwen2.5-1.5B | BoolQ | 0.766 | **0.860** | 0.842 | −0.018 [−0.027, −0.008] | 1.00 | 0.61 [0.44, 0.78] |
| Pythia-410M | IMDB | 0.482 | 0.928 | 0.927 | −0.002 [−0.009, +0.005] | 1.15 | 1.13 [0.71, 1.15] |
| Pythia-410M | Jev all | 0.368 | 0.730 | 0.736 | +0.006 [−0.006, +0.020] | 1.15 | > 4.0 (not above noise) |
| Pythia-410M | BoolQ | 0.594 | 0.734 | 0.752 | +0.018 [+0.004, +0.034] | 1.15 | > 1.15 (not above noise) |
| Pythia-1.4B | Jev all | – | 0.698 | **0.728** | +0.030 [+0.017, +0.044] | 1.08 | > 1.08 (not above noise) |

The LM curve for each family now includes the 1.5B/1.4B models, so a 0.5B DM can be matched against a larger LM. Over
every DM variant whose accuracy clears the noise rule, matched R runs from 0.60 (Pythia BoolQ, mean pooling) to 2.76
(Qwen2.5-0.5B Jev all cut at 3/4, interval 2.17–3.71), median 1.03 over 34 variants (`e11_matched_ratios.csv`).
Two readings need care. On Jev all the Qwen2.5-0.5B DM is worth an LM 1.6× (full) to 2.8× (cut at 3/4) its size, but
the 0.5B LM's own variants are not monotone (cut at 3/4: 0.763; full: 0.730), so part of this rests on one weak
full-LM run, and at 1.5B the two readouts tie. Pythia-1.4B scored below Pythia-410M on both sides (LM 0.698 vs 0.730,
DM 0.728 vs 0.736), both at the top of their two-value learning-rate grid, so the Pythia Jev all bounds (> 4.0 for the
410M DM) are not above noise and are not read as savings.
MMLU: neither readout beats the untrained prompted model (task training on MMLU's auxiliary questions does not help
at 0.5B: the knowledge floor again).

### Cross-trained on all 8 tasks (E12, Qwen2.5-0.5B): equal

LM / DM test accuracy: IMDB 0.932/0.929, AG News 0.922/0.922, BoolQ 0.780/0.784, BoolQ without passage 0.642/0.647,
ANLI 0.451/0.457, MMLU 0.434/0.439, Jev all 0.771/0.778, Jev yes/no 0.833/0.852. **Mean 0.721 vs 0.726**; every
per-task 90% interval for DM − LM contains zero (largest +0.018 [−0.003, +0.040], Jev yes/no). At equal
size (tied table) the matched ratio is therefore ≈ 1; a larger cross-trained LM would be needed to bound it more
tightly (not run). Against its own single-task models the general model is better on Jev all (LM +4.2, DM +1.1
points) and worse on BoolQ (−3.9, −2.3) and MMLU (−5.5, −2.4).

### Held out (E12, Qwen2.5-0.5B, no example of the family): the LM transfers better on three of four families

| Held-out family | Task | Prompted 0-shot / few-shot | LM | DM | DM − LM |
|---|---|---|---|---|---|
| Jev | Jev all | 0.418 / 0.432 | 0.417 | 0.322 | −0.095 [−0.113, −0.078] |
| Jev | Jev yes/no | 0.505 / 0.508 | 0.647 | 0.507 | −0.140 [−0.172, −0.107] |
| BoolQ | BoolQ | 0.636 / 0.635 | 0.581 | 0.552 | −0.028 [−0.046, −0.012] |
| BoolQ | BoolQ without passage | 0.399 / 0.608 | 0.585 | 0.567 | −0.018 [−0.034, −0.002] |
| MMLU | MMLU | 0.496 / 0.494 | 0.360 | 0.326 | −0.034 [−0.052, −0.016] |
| IMDB | IMDB | 0.901 / 0.902 | 0.830 | **0.850** | +0.020 [+0.007, +0.033] |

The LM is ahead on three of the four held-out families; the DM's 5-slot letter head, learned on other tasks, does not
carry Jev's option structure (it falls below Jev all's floor of 0.48). On IMDB the DM is ahead by 2 points, perhaps
because its two options line up with the letters of the trained yes/no tasks (not tested). Both readouts end *below* the untrained
prompted model on BoolQ, MMLU and IMDB: training on seven other tasks' lettered format made the model worse at an
unseen task than not training. Only the LM on Jev yes/no clearly beats prompting (0.647 vs 0.508). In this regime the
decision readout would need more parameters on three families out of four (not quantified: no larger held-out models).

### Pseudo-Jev (Qwen2.5-0.5B, Jev all; Jev's published numbers as a reference only)

| Model | Accuracy | ECE raw | Temperature (fitted on validation) | ECE after |
|---|---|---|---|---|
| Cross-trained DM (pseudo-Jev) | 0.778 | 0.133 | 2.70 | 0.051 |
| Cross-trained LM | 0.771 | 0.136 | 2.54 | 0.050 |
| Single-task DM | 0.767 | 0.082 | 1.63 | 0.029 |
| Single-task LM | 0.730 | 0.076 | 1.41 | 0.028 |
| Jev, published (reference) | 0.727 | 0.144 | – | – |

The pseudo-Jev beats Jev's published accuracy at 0.5B and is as well calibrated before a temperature (better after),
but it trained on typed-decisions' own training split, so this is the paper's effective-size caveat again, not a
verdict on Jev. Soft labels: not run (held at 06:37 before starting).

### Which modifications explain it

| Modification | Size factor it buys | Accuracy cost (single-task, 6 model–task pairs) |
|---|---|---|
| Output layer (DM vs LM, full depth) | 1.15× Pythia-410M and 1.08× Pythia-1.4B (separate output table of 51.5M and 103M parameters), 1.00× Qwen2.5 (tied) | −2.6 to +3.7 points over all nine pairs, sign depends on the task |
| Depth, cut at 3/4 | 1.22–1.27× | small: −2.3 to +3.4 for both readouts |
| Depth, cut at E7's l* (15/13/16 of 24 for Qwen; 13/10/4 for Pythia) | 1.32–3.5× | ≤ 1 point on Qwen Jev all/BoolQ(DM)/MMLU and Pythia IMDB; 5–10 on Pythia Jev all and BoolQ (l* = 10, 4) |
| Depth, cut at 1/2 | 1.57–1.75× | 0 (Pythia IMDB) to 20 points (Qwen MMLU) |
| Mean pooling instead of last token (DM) | 1× | never helps: −0.3 to −5.4 |
| Input table trimmed to training tokens | 1.06–1.15× (Pythia, input only), 1.28–1.37× (Qwen, tied table both uses) | DM −4.3 to +0.2; LM −5.1 to +2.4 |

At the same cut, the DM is ahead on Jev all (Qwen: +3.6 points at l*, +1.5 at 1/2 and 3/4; Pythia: +5.6 at l*) and
the LM on Qwen BoolQ at 1/2 and 1/4 (−2.3, −2.5) and MMLU at l* (−2.8); IMDB ties at every depth. So depth and the
input table are real, readout-independent savings of 1.2–1.6× when the decision is in the input (both readouts stay
within about 2 points when cut at 3/4, or at l* on Qwen), and the output layer adds 1.15× only where it is a separate table.
The decision format by itself buys nothing beyond that.

## 3. Shannon findings

All bits come from `shrinklab/info.py` (usable information I_V = H(answer | floor) − cross-entropy, temperature
cross-fitted on two halves of the test set; untrained prompted models also get a per-answer bias) and
`shrinklab/entropy.py` (E10's input code length). Tables: `e13_models.csv`, `e13_complementarity.csv`,
`e13_input_bits.csv`, `e11_matched_ratios_bits.csv`; figures `e13_answer_bits_vs_size.png`, `e13_input_bits.png`.

### Bits about the answer: the same for both readouts, task-specific in every regime

| Model | Task | Floor H (bits) | Prompted (best) | LM | DM | Cross-trained LM / DM | Held-out LM / DM |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | Jev all | 1.47 | −0.16 | 0.574 | 0.627 | 0.601 / 0.632 | −0.249 / −0.273 |
| Qwen2.5-0.5B | BoolQ | 0.96 | 0.073 | 0.336 | 0.314 | 0.237 / 0.252 | −0.009 / −0.035 |
| Qwen2.5-0.5B | MMLU | 2.00 | 0.383 | 0.288 | 0.216 | 0.173 / 0.194 | 0.082 / 0.060 |
| Qwen2.5-0.5B | IMDB | 1.00 | 0.661 | – | – | 0.723 / 0.722 | 0.435 / 0.430 |
| Qwen2.5-1.5B | Jev all | 1.47 | −0.041 | 0.753 | 0.742 | – | – |
| Qwen2.5-1.5B | BoolQ | 0.96 | 0.273 | 0.434 | 0.424 | – | – |
| Pythia-410M | IMDB | 1.00 | 0.000 | 0.714 | 0.729 | – | – |
| Pythia-410M | Jev all | 1.47 | −0.245 | 0.543 | 0.531 | – | – |
| Pythia-410M | BoolQ | 0.96 | 0.000 | 0.182 | 0.214 | – | – |
| Pythia-1.4B | Jev all | 1.47 | – | 0.488 | 0.551 | – | – |

1. **Same training, same bits.** The two readouts extract within 0.07 bits of each other (DM/LM ratio 0.75–1.18) on
   every single-task pair and within 0.06 bits on every task after cross-training. Read off the bits-vs-size curves
   instead of accuracy, the matched ratio for the full DM is 0.74–0.92 on Qwen2.5 BoolQ (0.5B and 1.5B), MMLU and Jev
   all at 1.5B, 1.16 [0.73, 1.35] on Qwen2.5-0.5B Jev all (1.63 in accuracy), and a bound elsewhere (> 1.08 to > 4.0;
   the Pythia Jev all bounds come from the weak 1.4B LM). Intervals: paired bootstrap over test items on the per-item
   bits; E1's noise rule is defined on accuracy and is not applied (`e11_matched_ratios_bits.csv`). The same answer
   as accuracy gives, with the one Jev all advantage at 0.5B no longer clear of 1.
2. **Training buys bits where the prompted model has none.** Prompted Pythia carries no usable information on any of
   the eight tasks (≤ 0.03 bits, negative on Jev; the per-answer bias does not rescue it), and prompted Qwen has
   ≤ 0.07 bits on BoolQ at 0.5B (0.27 at 1.5B) and less than zero on Jev. Training brings them to 0.18–0.75 bits.
   On MMLU training *removes*
   bits (0.38 → 0.22–0.29): the trained models are confidently wrong (raw ECE 0.44), which a temperature cannot repair.
3. **Held-out bits are near or below zero, except on IMDB.** Negative I_V means worse than knowing only the base rate
   of each question type (Jev) or the answer frequencies (BoolQ); held-out MMLU keeps 0.06–0.08 bits against the
   prompted model's 0.38. Held-out IMDB keeps 0.43 bits for both readouts (prompted: 0.66; trained on it: 0.72).
   Training on seven other tasks gives both readouts information about those tasks (AG News 1.65 of 2.0 bits) and,
   except for sentiment, almost none about the eighth.

### Complementarity: one readout adds at most a tenth of a bit to the other

Pooling both readouts' answer distributions (`e13_complementarity.csv`): for the full single-task models the LM adds
0.006–0.071 bits to the DM and the DM adds 0.004–0.076 bits to the LM; the largest anywhere is 0.109 bits [0.091,
0.129] (DM added to LM, Qwen Jev all cut at l*). After cross-training: ≤ 0.040 bits either way except Jev (DM adds
0.060–0.064); held out, the LM adds up to 0.079 bits to the DM (on IMDB, where the DM is the more accurate one).
Against floors of 0.96–2.0 bits, the two readouts know almost the same thing; whichever readout is
ahead on a task contributes the few hundredths of a bit that the other lacks.

### Language kept or lost (input code length, bits per character)

The pretrained whole models code the eight tasks' inputs at 0.82–1.52 bpc (Pythia-410M) and 0.75–1.57 (Qwen2.5-0.5B).
DM backbones are scored with the pretrained final norm and output layer re-attached, as the brief asked, so the LM's
numbers include its trained output layer and the DM's do not.

* **Single-task training barely touches Qwen's language**: +0.03 bpc or less on the other seven tasks' inputs for both
  readouts, +0.03 to +0.19 on its own task's inputs. **Pythia loses more**: +0.10 to +0.25 on others' inputs, +0.10 to
  +0.80 on its own; on its own inputs the Pythia LM loses more than the DM on IMDB (+0.70 vs +0.36) and Jev all
  (+0.80 vs +0.29), less on BoolQ (+0.10 vs +0.15).
* **Cross-training costs ten times more** (6,843 steps): +0.36 (DM) and +0.39 (LM) bpc averaged over all eight tasks'
  inputs; held-out runs lose +0.14 to +0.21 (DM) and +0.23 to +0.30 (LM) on the held-out family's inputs, which they
  never saw. The LM loses more than the DM in every cross-trained run (by 0.04–0.14 bpc on average over tasks).
* **Depth**: the cut models code text at 1.4–5.0 bpc (Pythia) and 2.4–7.7 (Qwen), so the blocks that a decision can
  do without are where next-token prediction lives. Against the untrained model cut at the same depth, a trained cut
  LM codes other tasks' text better (−0.02 to −0.31 bpc at every Qwen depth and at half depth or less on Pythia),
  because its loss teaches the final norm and output layer to read an earlier block; on its own task's inputs the
  change runs from −0.58 (Qwen Jev all) to +0.54 (Pythia Jev all cut at 3/4). Cut DMs move by −0.17 to +0.19.
* **Trimmed tables** lose +0.4 to +2.7 bpc on other tasks' inputs and +0.1 to +0.8 on their own: tokens never seen
  in training share one unknown row. That is the price of the 1.06–1.37× table saving, paid mostly off-task.
* **Mean pooling** spends more language than the last token: +0.46 bpc on Jev all's own inputs for both
  checkpoints (last-token DM: +0.19 to +0.29), because every position receives gradient.

### Per-layer bits and MDL (E13 item 2, partial); cross-task retention (item 5, not run)

Finished: Pythia-410M IMDB (frozen base, DM and LM full, DM and LM cut at l* = 13) and the frozen base on Jev all
(`e13_layer_summary.csv`, `e13_layer_bits.png`). The bits per block are recomputed with the cross-fitted temperature:
E7's sweep picks each probe's C on validation accuracy and, at one block where it chose C = 10, its raw cross-entropy
gave 0.005 bits between neighbours at 0.60 (raw values kept in `e13_layer_bits.csv`, column `info_bits_raw`).

* **Same profile for both readouts.** The trained DM and LM both come within 0.05 bits of their best by block 12 of
  24 and stay at 0.71–0.72 bits to the last block; the frozen base peaks at block 14 (0.62) and falls back to 0.57.
  Training adds 0.10–0.15 bits in the upper half of the network, equally for both readouts. The models cut at l*
  reach 0.70–0.71 bits by block 10 of their 13.
* **Description length** of the 2,000 answers given the last block (online code): 952 bits for the frozen base, 26
  for the DM and 34 for the LM after training, 44–45 for the cut models. After training the answer is almost free to
  read off the last block, whichever readout was trained.
* The frozen Pythia base has at most 0.18 bits about Jev all at any block (0.07 at the last), against 0.53–0.54 for
  the trained models.
* Cross-task retention probes (item 5) did not run: they queued behind training and were held at 06:37 (§1).

## 4. Caveats and next steps

**Caveats.**

1. *One seed, one split.* Intervals are paired bootstraps over test items, so they leave out seed-to-seed variation,
   which in fine-tuning at this scale is often 1–2 points. DM − LM differences of 1–4 points should be read as "about
   equal"; the robust part is the pattern (DM ahead on Jev all at 0.4–0.5B and at 1.4B but tied at 1.5B; LM ahead on
   Qwen2.5 BoolQ at both sizes and on MMLU), not the exact sizes.
2. *Two learning rates per side* (§1). Eight of the twelve small full models picked the larger one, four on each side,
   and all six 1.5B/1.4B models did, so both sides may be under-trained, most likely at 1.4B, where both readouts
   scored below their 410M counterparts on Jev all. The rule was the same for both sides. E12 used 8.2e-6 for both
   sides by the rule logged before it ran (lower median of the single-task choices).
3. *The DM depends on its initialisation as much as on its readout.* LP-FT starts the head from a linear probe on
   standardised features. Two failure modes showed up tonight and were fixed before the final runs: (a) Qwen2.5 has a
   near-constant feature (dimension 490, a "massive activation") whose tiny spread became raw head weights of up to
   295 once the standardisation was undone (the spread is now floored at the median); (b) choosing the probe's
   regularisation on validation accuracy picked C ≥ 1, whose large weights started training at a loss of 6–13 (C is
   now fixed at 0.01). With both fixed, Qwen2.5's DM on Jev all went from 0.688 to 0.767. The first versions are kept
   in `results_lpinit_v1/` and `results_lpinit_v2/`. Pythia IMDB's DM ran with C = 0.01 but before the floor (largest
   raw weight 0.16, so unaffected).
4. *E1 and E9 may share failure (b).* `shrinklab/models.fit_probe`, which E1's `run_finetune.py` uses, picks
   C ∈ {0.01, 0.1, 1, 10} on validation accuracy and has no floor. E1's Qwen2.5-0.5B DM on Jev all started from a
   C = 1.0 probe (its `val_accuracy_before` 0.636 is that probe's) and reached 0.6875 on test, the same as E11's first
   DM with that initialisation, while E9's fine-tuned LM scored 0.714. Where E1's probe picked C = 0.01 (Qwen2.5-0.5B
   BoolQ and MMLU), E1's DMs (0.817, 0.482) agree with E11's to within 2 points. So E9's "a language model fine-tuned to
   write the answer does as well or better on Jev's tasks" may partly reflect an under-initialised DM; with the fixed
   initialisation E11 finds the DM ahead on Jev all by 3.7 points (Qwen2.5-0.5B), 0.6 (Pythia-410M) and 3.0
   (Pythia-1.4B). At Qwen2.5-1.5B, where E1's probe picked C = 0.1, E1's DM (0.784) and E9's LM (0.791) agree with
   tonight's (0.789, 0.791), so the problem looks confined to the C = 1.0 probes; E1's Qwen2.5-0.5B DM on Jev yes/no
   (C = 0.1) is unchecked.
5. *Lettered prompts everywhere.* The prompted references here use the lettered format, so they differ from E1's
   prompted numbers (Qwen2.5-0.5B on Jev all: 0.432 here); compare within this report only.
6. *E12's batches and length.* E12 used length-bucketed batches (identical for both sides) and 6,843 steps (7× a
   single-task run), so cross-trained vs single-task differences mix the regime with both.
7. *Held-out asymmetry.* The DM's five letter slots are trained on tasks where "A" means different things, so an
   unseen task's options cannot be read through them, while the LM's letter tokens keep their pretrained embeddings.
   Part of the held-out gap is this structural difference (next step 4 removes it).
8. *"Matched" mostly means within one checkpoint.* The LM's curve is the full model plus its cuts and trim (about
   0.4–1× of its size) and, for Jev all and BoolQ only, the family's 1.5B/1.4B LM. Elsewhere a full-size DM's ratio above
   1.15× (Pythia) or 1.00× (Qwen2.5) can only be a lower bound, and the 1.5B/1.4B points are single runs at the edge
   of their learning-rate grid. These ratios answer "how much of this model can the decision readout drop", not E1's
   cross-size question.
9. *Pseudo-Jev is not Jev.* It was trained on typed-decisions' own training split with lettered prompts and scored on
   its test split; Jev's 72.7% and 0.144 come from Jev's own evaluation and are a reference only.
10. *Bits.* Input code length uses 200 inputs per task (E10's measure on a subsample); Jev's I_V uses a
    per-question-type floor; the DM's language is read with the pretrained final norm and output layer re-attached.
11. *E7's per-layer probes share the C problem.* E7's sweep picks C on validation accuracy and reports raw test
    cross-entropy, so a single block can lose almost all its bits (§3). Accuracy-based results (l*, the depth
    ratios) are unaffected; per-layer *bits* need the temperature. If the paper's depth paragraph (l. 393, d_50)
    uses E7's per-layer bits, check them the same way.

**Next steps, in order of value for the paper.**

1. Re-initialise and re-run E1's decision models whose probe picked C ≥ 0.1 (compare `val_accuracy_before` in E1's
   `finetune_summary.csv` with the C in `probe_summary.csv`; Qwen2.5's typed tasks first) with C = 0.01 and the spread
   floor, then redo E9's DM − LM comparison. About 1 GPU-hour per 0.5B–1.5B model. E1's ratios should only grow if
   those DMs improve; E9's conclusion on Jev may change sign.
2. Two more seeds for the six single-task full pairs (~4 GPU-hours on H100s) to put seed intervals on DM − LM.
3. The learning rate 1.64e-5 for the eight models that picked 8.2e-6 (~3 GPU-hours).
4. A held-out DM whose five slots start from the output layer's rows for " A" … " E" (at step 0 it equals the LM
   restricted to the letters): separates "deciding transfers worse" from "this head cannot carry letter meaning".
5. Finish what is still queued (§6 says how to collect it).
6. A larger cross-trained LM (Qwen2.5-1.5B on all 8 tasks) to bound the cross-trained ratio from above.
7. Width pruning (Wanda), dropped tonight.

## 5. Proposed paper edits (not applied; line numbers refer to `07_paper/final/paper.tex` as of 29 Nov)

1. **"5-shot" is 3–5 balanced demonstrations.** `run_prompt.py` takes `max(1, shots // K)` solved examples per answer
   from a fixed-seed sample of 100 training items: 4 in all for the yes/no tasks, IMDB, AG News and MMLU, 3 for ANLI,
   up to 5 for Jev all. Proposed wording for l. 140–141: "…with no examples (zero-shot) or with a few solved examples
   balanced over the answers (\emph{few-shot}: $\lfloor 5/K \rfloor$ per answer, 3–5 in all)"; and "5-shot" →
   "few-shot" in l. 152, 186, 212 and 369.
2. **Cite Cagnetta et al. (2026) for H3's idea (verified).** F. Cagnetta, A. Raventós, S. Ganguli, M. Wyart, "Deriving
   neural scaling laws from the statistics of natural language", arXiv:2602.07488 (v3, 3 Jul 2026), ICML 2026
   (authors' page). Its §3 derives a data-dependent horizon n*(P) ≍ P^{1/(2β)}: how far back in its context a model
   trained on P tokens can use. Proposed sentence for l. 413–416: "This prediction borrowed the idea that how far back
   a model can use its input limits what it learns, a horizon that grows with training data \cite{cagnetta2026}; for
   decisions, the horizon at which a fine-tuned model settles does not predict the saving."
   ```
   @inproceedings{cagnetta2026,
     title     = {Deriving neural scaling laws from the statistics of natural language},
     author    = {Cagnetta, Francesco and Ravent{\'o}s, Allan and Ganguli, Surya and Wyart, Matthieu},
     booktitle = {International Conference on Machine Learning (ICML)},
     year      = {2026},
     eprint    = {2602.07488},
     archivePrefix = {arXiv}
   }
   ```
3. **Lead with Qwen2.5; present Pythia as the weak-prompter case.** Abstract l. 42–45, proposed: "With Qwen2.5, whose
   prompted base models read a prompt far better, decision models match prompted models 1.2–5.7× their size on BoolQ
   and more than 30× on Jev's benchmark (fitted 54×). With Pythia, whose prompted models barely leave the floor, the
   ratios are larger lower bounds (49–61× on movie reviews, > 265× on news topics and Jev's benchmark): they measure a
   weak prompter, not a large saving." Same order in `tab:results` and the `fig:ratios` caption. Tonight's bits back
   the framing: prompted Pythia-410M carries at most 0.03 bits about the answer on every task (§3).
4. **State the claim as task training, not output format.** l. 257 already does. Abstract, proposed: "…the saving
   comes from training on the task: a whole language model fine-tuned on the same data to write the answer comes within
   a few points of the decision model." Conclusion l. 434, proposed: "a model trained on the task, whether it writes the
   answer or picks it with a K-way layer, can be tens to hundreds of times smaller than a prompted model…". E11 now
   backs this with identical training on both sides (within 4 points either way; full-model matched ratios 0.78–1.15).
5. **How tonight's results could enter the paper.**
   * A paragraph "Equal training on both sides" under "Where does the saving come from?", with §2's single-task table
     and modifications table: the output layer is worth 1.00–1.15×, depth 1.2–2× where the decision is in the input,
     the trimmed table 1.06–1.37×, mean pooling nothing, and the decision format nothing beyond these. Figure
     `e11_accuracy_vs_size.png` (appendix).
   * A short "three regimes" paragraph: equal when trained on the task (alone or with seven others, at 0.5B and
     1.5B); held out, the LM ahead by 2–14 points on three families and the DM by 2 on IMDB, both at or below the
     prompted model. The decision readout's saving exists only for trained tasks. Figure `e12_regimes.png`.
   * In the Jev section: a 0.5B DM cross-trained on the eight tasks reaches 0.778 on Jev's benchmark with ECE 0.133
     (0.051 after a temperature), against Jev's published 72.7% and 0.144, as effective-size evidence under the
     paper's existing caveat (trained on the benchmark's own training split). No parameter counts for Jev.
   * One Shannon paragraph: identical training gives the same bits (within 0.07); pooled, the readouts add ≤ 0.11 bits
     to each other; task training costs Qwen2.5 ≤ 0.03 bits per character on other tasks' text, cross-training ten
     times more; held-out bits are near or below zero except on IMDB; the per-block profiles of the two readouts
     coincide. Figures `e13_answer_bits_vs_size.png`, `e13_layer_bits.png` (appendix).
   * Limitations: the LP-FT initialisation caveat for E1/E9 (§4, items 3–4), or updated E1/E9 numbers if next step 1
     is done before Dec 11.

## 6. Rebuild, collect, stop

Everything runs from the repository root: `~/Desktop/JEV_shrinkage` on the Mac, `~/JEV_shrinkage` on Engaging. The
overnight SSH connection closed shortly before 07:07, so log in again first (Kerberos + Duo), then check
`squeue -u nickb9`: every task should be pending with reason `JobHeldUser` (priority 0); hold anything that is not
with `scontrol hold <id>`.

* **Cluster state:** `ssh orcd-login 'squeue -u nickb9'`, or the summary script
  `ssh orcd-login 'bash ~/JEV_shrinkage/04_experiments/E11_equal_training/cluster/status.sh'`. Job ids with notes:
  `~/JEV_shrinkage/04_experiments/E11_equal_training/cluster/submitted_ids.txt` (on the cluster). Logs:
  `~/orcd/pool/logs/` (`e11*`, `e12*`, `e13*`, `x15*`). Trained models and checkpoints: `~/orcd/pool/ckpt/e11/`.
* **Collect results on the Mac:**
  ```
  cd ~/Desktop/JEV_shrinkage
  for e in E11_equal_training E12_cross_training E13_information; do
    rsync -az orcd-login:JEV_shrinkage/04_experiments/$e/results/ 04_experiments/$e/results/
  done
  ```
* **Rebuild every table and figure:** `~/Desktop/JEV/.venv/bin/python 04_experiments/E13_information/analyze_e13.py`
  writes `04_experiments/E13_information/analysis/` (summary.md, CSVs, figures) and copies the `e11_*`, `e12_*` and
  `e13_*` tables to `06_results/tables/` and the figures to `06_results/figures/`.
* **Re-run one job-list line** (array index = line number − 1), from `~/JEV_shrinkage` on the cluster:
  `sbatch -p mit_preemptable --gres=gpu:h100:1 --exclude=node4301 -J rerun --array=<index> --export=ALL,LIST=04_experiments/E11_equal_training/cluster/<list>.txt 04_experiments/E11_equal_training/cluster/array.sbatch`.
  Every script resumes: finished runs are skipped (`records.jsonl`), unfinished ones restart from their last
  10-minute checkpoint.
* **Held work (since 06:37) and how to resume or drop it.** Seven job arrays hold every unfinished task:

  | Job | Tasks (array index: run) |
  |---|---|
  | 31039878 (B200) | 2, 3: Pythia-1.4B IMDB DM/LM; 8, 9: Qwen2.5-1.5B MMLU DM/LM; 10, 11: Pythia-1.4B BoolQ DM/LM; 13: Pythia-1.4B prompted references |
  | 31039881 (RTX PRO 6000) | 2, 3: E12 held-out AG News DM/LM; 4, 5: held-out ANLI; 6, 7: held-out Jev workflow agent_trace_observability |
  | 31039893 (RTX PRO 6000) | 8, 9: E12 soft labels DM/LM |
  | 31039897, 31039898 (H100) | E13 layer sweeps still to run |
  | 31039900, 31039903 (H100) | E13 cross-task retention |

  Resume everything: `ssh orcd-login 'scontrol release 31039878 31039881 31039893 31039897 31039898 31039900 31039903'`
  (or single tasks, e.g. `scontrol release 31039878_8 31039878_9`); every task restarts from its checkpoint. Roughly
  10–12 GPU-hours remain, about 3 hours at our 4-GPU cap. Drop everything:
  `ssh orcd-login 'scancel 31039878 31039881 31039893 31039897 31039898 31039900 31039903'` (models and checkpoints
  stay in `~/orcd/pool/ckpt/e11/`). Then collect and rebuild as above.
