# E9: two controls

**1. Generative fine-tuning** (`run_finetune_gen.py`). Is the decision model's advantage due to training on the task
or to replacing the word-output layer by a K-way layer? The whole language model is fine-tuned on E1's training items
with E1's recipe (3 epochs, AdamW, warm-up and decay, batch 16, fp32), learning to write the correct answer word
(cross-entropy over the whole vocabulary on that token), and is evaluated like prompting (the allowed answer word
with the highest probability). It keeps its word-output layer and can still write free text. Learning rates: E1's
decision-model grid plus one value twice its largest, chosen on validation. Same sizes as E1's fine-tuning (Pythia
70M–1.4B on 8 tasks, Qwen2.5 0.5B/1.5B on 5).

**2. Instruction-tuned prompting** (`run_prompt_chat.py`). Are the ratios an artefact of prompting base models?
Qwen2.5-Instruct 0.5B–14B through the chat format: each E1 prompt is the user's message; the decision is read from the
first token of the reply, adding the probabilities of each answer word's usual forms (with and without a leading
space, lower case and capitalised). 5-shot: E1's five demonstrations as earlier exchanges. Output in E1's format.

**Run.** `bash cluster/submit_e7_e9.sh gen` and `bash cluster/submit_e7_e9.sh chat` (`cluster/e9_controls.sbatch`),
then `scripts/merge_results.py` on `results_cluster_gen`, `results_cluster_gen_qwen`, `results_cluster_instruct`.
Smoke tests on the Mac passed on 2026-11-24 (Pythia-70M generative fine-tuning; Qwen2.5-0.5B-Instruct, zero- and
5-shot: 95–100% of the reply's first-token probability on the answer words). Submitted 2026-11-24 (LAB_LOG).
