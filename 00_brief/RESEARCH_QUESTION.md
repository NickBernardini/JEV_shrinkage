# Research question, goal and hypotheses

*9.520/6.7910 project 00, group 13 (Nick Bernardini, solo). Written 2026-11-21 from the research brief of
the same date, updated with E0. Presentation Dec 1–4, 2026; paper due Dec 11, 2026.*

## 1. The question

**How much smaller can a language model be when it only has to output a decision (yes/no, or one of a few options)
instead of free text, at similar accuracy? And what sets that number?**

**Motivating case: TypeSafe's Jev.** Jev is a "System One" model: it reads a case (an invoice, a security alert, a
support ticket) and returns a choice with a probability, without writing text. On the community typed-decisions
benchmark (LocalLLaMA/typed-decisions) it agrees with the teacher 72.7% of the time. **Correction (2026-11-21):** the
brief said the teacher is the average of GPT-6 Astra and Claude Fable 5.1 at high thinking; that is the reference of
TypeSafe's in-house evals. The typed-decisions dataset card says its gold is the mean of three samples from "a teacher
of roughly 4B-class capability". A fresh teacher sample agrees with that gold 73.5% of the time (the ceiling the card
gives). Jev costs $0.0004 and 0.4 s per case. No parameter count is public for Jev, Astra or Fable, and this study
never states one.

**The intuition to test.** Frontier models spend their parameters on English and world knowledge so they can write
anything. A decision model only has to pick. How much does size fall when the output is cut down like this, why is it
possible, and where does it stop?

## 2. Working answer

1. **The output itself is almost irrelevant.** Replacing the vocabulary layer by a K-way head saves at most 1.6× on
   Pythia-70M and 2% on Pythia-12B (exact count; FRAMEWORK.md §3a).
2. **What costs parameters is what the decision depends on:** reading the input, stored facts not in the input
   (about 1 parameter per 2 bits), and the skills that combine them.
3. **Labels cannot supply facts**, so a decision model's knowledge must come from pretraining: a knowledge floor.
4. **A prompted general model also pays to infer the task from the prompt.** E0 suggests this cost is large when the
   decision is a label word (yes/no, entailment) and small when it is a choice a language model scores natively.

Predicted pattern: large shrinkage on reading tasks posed as labels (sentiment, topic, passage-based yes/no), small
shrinkage on knowledge tasks (MMLU, closed-book questions).

## 3. The law to be learned

Definitions are in FRAMEWORK.md §1. The candidate law has three parts.

```
Shape          log10 R_T(u) = Δ_T + δ_T · logit(u)            (two numbers per task)
Bookkeeping    R_T = R_head × R_infer × R_adapt               (exact; measured with prompt, probe and fine-tune curves)
Cause          N_dec ≳ N_read + K_T/c + N_skill,  R_T = 1 + N_other/N_dec,  R_T ≤ c·N_gen/K_T
```

* R_T(u): shrink ratio = (general size)/(decision size) at headroom fraction u of task T.
* Δ_T: decades of shrinkage at the half-way accuracy; δ_T: how shrinkage changes toward the ceiling.
* c ≈ 2 bits per parameter; K_T = bits of facts the task needs beyond its input.

The goal of the paper is to **measure Δ_T, δ_T and the three factors on existing benchmarks and models, and test
how well a small set of task properties predicts them out of sample**. No benchmark is invented: every task is an
existing dataset, and the one manipulation (BoolQ with the passage removed) uses the same questions.

## 4. Hypotheses

| | Statement | Test |
|---|---|---|
| H0a (sanity null) | No shrinkage beyond the output layer | Δ_total − log10 R_head = 0 |
| H0 (main null) | The same discount on every task | Δ_T constant across tasks |
| H1 (knowledge floor) | The more stored facts a task needs, the less it shrinks; N_dec ≥ K_T/c | Δ(BoolQ) > Δ(BoolQ without passage); Δ lower for memory tasks |
| H1b (format, from E0) | Label-word decisions carry a task-inference cost a decision model avoids | Δ_infer large for label-word tasks, ≈ 0 for LM-native ones |
| H2 / H2′ | Decision and general curves parallel / decision curve steeper | δ_T = 0 / δ_T > 0 |
| H3 (horizon) | Tasks settled by the first few words shrink most | Spearman(h90_T, Δ_T) < 0 |
| H4 (honesty) | Smaller students keep ranking quality but become overconfident faster than they lose accuracy | E6 slopes |

The main result would reject H0 in the direction of H1 (and H1b).

## 5. What is new

Published work reports single shrink factors (700× in Hsieh et al. 2023; 2–4× in Minitron; 20–75% pruned in
LLM-Sieve), compression paths for one task (Ghita et al. 2026), sample-count break-even points (Pecher et al. 2024),
or mechanisms on synthetic tasks (Michaud et al. 2025). To our knowledge none (i) defines shrinkage as a
matched-accuracy size ratio across tasks and targets, (ii) gives its closed form under S-shaped size curves,
(iii) splits it into output-layer, task-inference and adaptation factors, and (iv) tests a knowledge-floor explanation
across existing benchmarks with an out-of-sample accuracy score. See `01_literature/PAPERS_READ.md` §F.

## 6. Scope rules (from the guidance so far)

* Performance against model size only. No compute-vs-data trade-offs (no 20-tokens-per-parameter rule, no inference
  cost scaling, no precision scaling); Chinchilla appears only for its loss-vs-size term.
* Accuracy means agreement with the reference labels (teacher answers on typed-decisions, gold labels elsewhere).
* Sizes are measured on open ladders; Jev appears only as an effective size.
* Jev's published answers (round 1, Zenodo) are licensed for research and evaluation only: **no training on them**.
  They are used only to place Jev on the curves.

## 7. Open items

* Confirm the pivot from "Honest probabilities from parallel samples" at office hours (and that a now-solo group
  keeps the same project number). H4 and E6 carry
  round 1's calibration results into the new paper.
* ~~Record the Hugging Face id of typed-decisions~~ Done: `LocalLLaMA/typed-decisions` (see `03_data/DATA_SOURCES.md`).
* GPU time: E1 needs a Colab A100 or an MIT cluster allocation for sizes above 410M.
