# Glossary

Every term and symbol used in this folder, with units and an example. Alphabetical within each table.

## Words

| Term | Meaning | Example |
|---|---|---|
| Accuracy | Share of test items answered correctly | 0.90 = 90% |
| AUROC | How well a model's confidence ranks its right answers above its wrong ones; 0.5 = random, 1 = perfect | Used in H4 |
| Backbone | The network without its output layer: embedding + transformer blocks | Pythia-1.4B backbone = 1.31B parameters |
| Bit / nat | Units of information. One bit settles a fair yes/no question; 1 nat = 1.44 bits | A yes/no label carries at most 1 bit |
| Bootstrap (paired) | Resample the test items with replacement, the same draw for every model, and recompute everything; the spread gives intervals | 500 resamples, 90% interval = 5th–95th percentile |
| Calibration | Whether stated probabilities match how often the model is right | Answers given at 80% are right 80% of the time |
| Ceiling | Best accuracy attainable on a task (human or teacher self-agreement, or the best model observed) | typed-decisions 73.5% |
| Checkpoint | A saved copy of a model's parameters | `--save_dir` in run_finetune.py |
| Code length | Bits needed to write a string down with a model's probabilities: the sum over its tokens of −log2 q(token given everything before it). A compressor driven by the model (arithmetic coding) achieves it to within a few bits (E10) | An IMDB review under Qwen2.5-14B: 969 bits on average |
| Complementarity | Bits per decision gained by pooling two models' probabilities (one weight each, one bias per answer, cross-fitted) over one model alone: what the second model knows that the first does not (E8) | Prompted Qwen2.5-14B adds 0.89 bits to the 0.5B decision model on MMLU |
| Decade | A factor of 10. "2 decades of shrinkage" = 100× smaller | log10 R = 2 |
| Decision family | Pretrained models whose vocabulary output layer is replaced by a K-way head, trained on labels | Pythia-410M + 2-way head |
| Decision horizon | How many tokens of the input a model needs before its decision stops changing (E3) | h90 = 30 tokens |
| Distillation | Training a student on a teacher's outputs instead of human labels | Jev is in effect a distilled decision model |
| ECE | Expected calibration error: average gap between confidence and accuracy over 15 confidence bins | Round 1: Jev ≤ 0.10 |
| Effective parameter size | The size a reference family needs to match a model's score; places a model of unknown size on a ladder | "Jev matches a 3B decision model" (hypothetical) |
| Embedding (input) | The table that turns each token id into a vector of d numbers: V × d parameters | Pythia-70M: 50,304 × 512 |
| Entropy (Shannon) | Average −log2 p over the outcomes of a distribution: how many bits it takes, on average, to say which outcome occurred | A balanced yes/no answer: 1 bit |
| Entropy rate, strings of length t | Code length of the first t characters (or tokens) of a text divided by t; falls as context accumulates (Shannon 1951) | 1.7–2.9 bits per character over the first 8 characters, 0.5–0.9 over the first 1,024 (E10) |
| Fano's inequality | Ties an error rate P_e to the information it requires: H(Y given X) ≤ h(P_e) + P_e·log2(K − 1), so an accuracy implies a minimum I(X;Y) | ANLI's 75% ceiling implies I(X;Y) ≥ 0.52 bits |
| Fine-tuning | Continuing to train a pretrained model on a task's labels | run_finetune.py |
| Floor | Accuracy of the best constant answer, which ignores the input: the most frequent label, or on typed-decisions the most frequent answer of each question type (the dataset card's "prior") | IMDB 50%, BoolQ 62%; typed-decisions prior 47% |
| Format bits | −log2 of the probability a prompted model puts on the allowed answer words at all (E8) | 5 format bits: only 3% of the probability is on an answer |
| fp32 / fp16 / bf16 | Number formats for the model's arithmetic: 32-bit float, 16-bit float, 16-bit "brain float" (fp32's range, fewer digits). bf16 is fast but too coarse for small Pythia models | Pythia-70M in bf16 gave the fp32 answer on 1 of 16 prompts |
| Frontier (size frontier) | For a set of models of mixed origin: the best accuracy reached by any model at or below each size; a step curve that never goes down | E0b's three frontiers |
| General decision model | A model trained to answer typed decisions in general, on other data, and used zero-shot on a new schema | d3-mini (4B), Jev |
| General family | Models used as released, asked by prompt, answer read from next-token probabilities | GPT-3 few-shot |
| Gibbs' inequality | Any model's cross-entropy on a distribution is at least the distribution's entropy, so a model's average code length is an upper bound on H(X) (E10) | Every one of the 13 models bounds H(X) from above |
| Gradient checkpointing | Saving memory in training by recomputing activations during the backward pass instead of storing them; the gradients are the same | Needed for LoRA on Pythia-410M on the Mac |
| Headroom fraction | u = (accuracy − floor)/(ceiling − floor) | 0.5 = half-way |
| Irreducible loss | The part of the loss no model can remove because the text itself is uncertain | E ≈ 1.82 nats/token (Chinchilla, corrected) |
| Isotonic interpolation | Make the measured curve non-decreasing (pool adjacent violators), then interpolate | Used for nonparametric R |
| Knowledge floor | A decision model must store the facts its answers need but its input lacks: at least K_T/c parameters | H1 |
| Label-word format | A decision posed as a word the model must produce (yes/no, true/false, entailment) | BoolQ, RTE |
| LM-native format | A decision posed as a choice between continuations or fillers a language model scores directly | COPA, ReCoRD |
| Linear probe | Logistic regression trained on a frozen model's hidden state | run_probe.py |
| LoRA | Fine-tuning only small low-rank add-on matrices (rank r) next to each weight matrix, instead of all weights; after training they can be merged into the weights, so the deployed size is unchanged | `--lora_r 32` in the Mac pilot |
| Logit | logit(u) = ln(u/(1 − u)); turns a fraction into an unbounded number | logit(0.9) = 2.20 |
| Log loss (cross-entropy) | −log of the probability given to the right answer, averaged; lower is better | p = 0.5 → 0.69 nats |
| MDL (online code length) | Bits needed to send the training labels with a probe retrained on the labels already sent; reported as compression over a uniform code (E7) | AG News 3.9×, MMLU (Pythia) 0.96× |
| Memorisation share | Share of inputs whose main field a model codes at < 0.1 bits per character: near-verbatim recall (E10) | BoolQ passages under Qwen2.5-14B: 5.8%; all other tasks 0 |
| Model ladder | One model family trained at several sizes with the same data and recipe | Pythia 70M … 12B |
| Mutual (Shannon) information | I(X;Y) = H(Y) − H(Y given X): the bits the input carries about the answer; H(Y) minus any model's cross-entropy is a lower bound (E8) | IMDB: at least 0.80 of 1.00 bit |
| Parameter | One number in the network, set during training. Model size = number of parameters | "7B" = 7 billion |
| Power law | y = a·x^(−k): multiplying x by a fixed factor cuts y by a fixed percentage; a straight line on log-log axes | Loss vs size |
| Pruning | Deleting parameters from a trained model and checking what still works | E4 |
| Quanta | Discrete skills or facts a network either has or lacks (Michaud et al. 2023) | Closing a bracket |
| Quantisation | Storing each parameter with fewer bits | int8 keeps the 2 bits/parameter capacity |
| Scaling law | A fitted formula predicting loss (or accuracy) from model size | L(N) = E + A/N^α |
| S-curve | A curve rising from a lower to an upper level along a sigmoid; here accuracy vs log size | Section 2 of FRAMEWORK.md |
| Shrink ratio | R = N_gen / N_dec at the same accuracy | R = 100 |
| Specialist | A decision model fitted on one benchmark's own training split; it answers only those question types | Laya fine-tuned on typed-decisions |
| Teacher / student | The model whose answers are copied / the model trained to copy them | typed-decisions: a ~4B-class teacher, three samples averaged; TypeSafe's own evals: Astra + Fable average |
| Teacher agreement | Share of items where a model gives the teacher's answer; our accuracy on typed-decisions | Jev 72.7% |
| Typed decision | One question about a case with a fixed answer type: `noul` (yes/no, answered with a probability), `choice` (one of a few labels), `score` (a level on an ordered scale) | typed-decisions: 600 noul, 600 choice, 800 score test decisions |
| Temperature | Divides a model's logits before the softmax; a fitted T > 1 means the model was overconfident | Round 1: Jev 1.03–1.59 |
| Tied embeddings | The output matrix is the same matrix as the input embedding | Then R_head = 1 |
| Token | A chunk of text the model reads per step, usually a word or part of one | ≈ 4.5 characters of English |
| Unembedding (output matrix) | The V × d matrix that turns the last hidden state into scores over the vocabulary | Pythia-12B: 260M parameters |
| Usable information | I_V = H_floor − cross-entropy: the part of the Shannon information a given model extracts (Xu et al. 2020; E8) | Best IMDB decision model: 0.80 bits |
| Verbalizer | The word whose probability stands for an option when prompting | " positive" / " negative" |

## Symbols

| Symbol | Meaning | Unit / typical value |
|---|---|---|
| A, A_F(N) | Accuracy; accuracy of family F at size N | fraction |
| B | Number of bootstrap resamples | 500 |
| c | Bits of retrievable facts stored per parameter | ≈ 2 (Allen-Zhu & Li); 3.6 = raw-memorisation ceiling (Morris et al.) |
| c_T | Ceiling of task T | fraction |
| d | Model width (hidden size) | Pythia-70M: 512 |
| d50, d90 | Share of the depth at which a probe has 50% / 90% of the last block's gain over the floor (E7) | Pythia IMDB 0.04 / 0.31 |
| D(n) | Share of decisions that change when the input is cut to its first n tokens (E3) | fraction |
| Δ_T | Shift: log10 R at the half-way target, Δ_T = m_gen − m_dec | decades |
| Δ_head, Δ_infer, Δ_adapt | The three parts of Δ_T (output layer, task inference, adaptation) | decades |
| δ_T | Tilt: 1/s_gen − 1/s_dec; how shrinkage changes toward the ceiling | decades per logit unit |
| E, A, α | Chinchilla loss-vs-size term L(N) = E + A/N^α | E ≈ 1.82 nats, A ≈ 482, α ≈ 0.348 |
| ε | How far below the ceiling still counts as "matching" (brief's notation; here replaced by u) | e.g. 2 points |
| f_T | Floor of task T | fraction |
| γ | Exponent of D(n) ≈ n^(−γ) (E3) | dimensionless |
| H(X) | Shannon entropy of a task's input strings (E10); bounded above by the best model's mean code length | 54–969 bits per input |
| H(Y) | Shannon entropy of the answers (per question type for Jev's tasks) | 0.87–2 bits |
| H_floor | Cross-entropy of the training answer frequencies (ignores the input); within 0.05 bits of H(Y) | bits |
| H_t | Code length of the first t characters of an input: an upper bound on the entropy of strings of length t (E10) | bits; rate H_t/t in bits per character |
| h90 | Smallest input length at which D(n) ≤ 0.10 (E3) | tokens |
| I(X;Y) | Mutual (Shannon) information between input and answer | bits; at most H(Y) |
| I_V | Usable information of a model (E8) | bits per decision |
| K | Number of answer options | 2 for yes/no |
| K_T | Bits of facts task T needs that are not in its input | bits |
| L | Number of transformer blocks | Pythia-1.4B: 24 |
| l* | First sufficient layer: the first block whose probe is within 1 point of the last block's on validation and passes a non-inferiority test on test (E7) | Pythia median 0.50 of the blocks |
| m_F | log10 of the half-way size of family F | 9 = 1B parameters |
| N | Number of parameters | 10⁷ – 10¹² |
| N_gen, N_dec | Size the general / decision family needs for a given u | parameters |
| N_read, N_skill, N_other | Parameters for reading, for skills, and for everything else a general model holds | parameters |
| n | Number of test items, or (E3) number of input tokens kept | |
| R_T(u) | Shrink ratio on task T at headroom u | dimensionless |
| R_head, R_infer, R_adapt | Factors of R (section 3 of FRAMEWORK.md) | dimensionless |
| R_depth | Whole decision model ÷ the model cut after l* (E7) | median 1.55 (Pythia), 1.35 (Qwen2.5) |
| R_format, R_task | E0b's two factors of R_total on typed-decisions: prompted general size ÷ general-decision size, and general-decision size ÷ specialist size; R_total = R_format × R_task | about 7 and 34 at 0.735 |
| r_m, m | Rank of the lowest-priority piece a task needs, and how many pieces it needs ("rank dilution") | |
| s_F | Steepness of family F's S-curve | logit units per decade |
| σ(z) | Sigmoid, 1/(1 + e^(−z)) | between 0 and 1 |
| T | A task | IMDB, MMLU |
| u | Headroom fraction (accuracy − floor)/(ceiling − floor) | 0 to 1 |
| V | Vocabulary size | Pythia: 50,304 (padded) |
