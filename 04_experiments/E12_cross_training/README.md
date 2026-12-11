# E12: cross-training, held-out tasks and a pseudo-Jev (overnight, 29–30 Nov 2026)

One LM and one DM per checkpoint (Qwen2.5-0.5B) trained on several tasks together, with the same mixture, steps, item
order and learning-rate rule on both sides; scored on all 8 tasks (test once). Shared code: `../E11_equal_training/
eqlib.py`; overview: `../E11_equal_training/README.md`.

| `--run` | Training data | What it measures |
|---|---|---|
| `all8` | all 8 tasks (5,000 items each; Jev yes/no 1,494) | cross-trained regime; its DM is the pseudo-Jev |
| `ho_<family>` | all tasks but one family; twins held out together (BoolQ with BoolQ-without-passage, Jev all with Jev yes/no) | held-out regime: no example of the target task |
| `ho_wf_agent_trace_observability` | all 8 tasks minus that workflow's typed-decisions items | a held-out Jev workflow (the alphabetically first of four) |
| `soft_all8` | all 8, Jev's items on the teacher's averaged probabilities | soft labels (both sides) |

Learning rate: per side, the median of the rates that side chose in its single-task E11 searches on the same checkpoint.
Batches: random pools of 50 batches sorted by length, then shuffled (identical for both sides). Results:
`results/<model>/<run>/<side>/` (`records.jsonl`, `preds/<task>.npz`, `bits/model.json`).
