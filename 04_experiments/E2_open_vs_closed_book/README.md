# E2: open vs closed book (the causal test of the knowledge floor)

**Status: code ready (it is E1 run on task `boolq_closed`).**

## Goal and hypothesis
H1 says shrinkage falls when the answer needs facts that are not in the input. Across different benchmarks this is
confounded with format, length and domain (E0 shows format matters). E2 removes those confounds: **the same BoolQ
questions, the same labels, the same yes/no format**, once with the Wikipedia passage that contains the answer
(`boolq`) and once without it (`boolq_closed`). Only the need for stored facts changes.

Prediction: Δ(boolq) − Δ(boolq_closed) > 0, i.e. the passage version shrinks by more decades. A difference ≤ 0
rejects H1.

## Inputs
`google/boolq`: 9,427 training questions (minus 1,000 for validation), 3,270 validation questions used as test (2,000
drawn with seed 0, identical uids in both conditions). Templates in `shrinklab/data.py`:
* with passage: `Passage: … / Question: …? / Answer (yes or no):`
* without passage: `Question: …? / Answer (yes or no):`

## Steps
1. Run E1's three scripts on both tasks with the same ladder (Pythia; for the closed version also Qwen2.5, because
   small Pythia models know few of the facts).
2. `analyze.py` reports the paired difference: both tasks use the same test questions and the same bootstrap
   resamples, so the interval for Δ(boolq) − Δ(boolq_closed) is paired.

## Outputs
`E1_student_ladder/results/analysis/cross_task.md`, line "H1 within BoolQ", and both rows of `law_fits.csv`.

## How to read it
* A positive difference with an interval above 0 supports the knowledge floor in a design where nothing else changes.
* Also compare the fine-tuned curves alone: the closed-book decision curve should sit to the right (bigger models
  needed), because labels cannot teach the missing facts (FRAMEWORK.md §4, step 5).
* Floor note: closed-book BoolQ has a lower attainable ceiling; the analysis uses the best model observed, and every
  comparison is at the same headroom fraction u, so each version is judged against its own floor and ceiling.

## Optional extensions with existing data (tier 3)
OpenBookQA (`allenai/openbookqa`, config `additional` includes the core science fact per question) and SciQ
(`allenai/sciq`, includes a support paragraph) allow the same with/without-evidence contrast. Add loaders only if
tier 1 and 2 are done.
