# Framework: what sets how much smaller a decision model can be

*Written 2026-11-21. Every symbol is defined where it first appears and again in `GLOSSARY.md`. Numbers marked
"E0" come from `04_experiments/E0_published_tables/results/e0_summary.md`.*

**The question.** A general model writes any text; a decision model only picks one of K answers. At the same
accuracy on a task, how many times fewer parameters does the decision model need, and what sets that number?

**The answer this framework proposes, in three parts.**
1. *Shape:* for every task, shrinkage follows `log10 R(u) = Δ + δ·logit(u)`, two numbers per task (section 2).
2. *Bookkeeping:* the ratio splits exactly into three factors, `R = R_head × R_infer × R_adapt` (section 3).
3. *Cause:* the output layer is almost irrelevant; shrinkage is large when the general model must learn much more than
   the decision needs (reading tasks posed as label words) and small when the decision itself needs many stored
   facts, which labels cannot supply (the knowledge floor) (section 4).

---

## 1. Definitions

| Term | Meaning | Example |
|---|---|---|
| Task T | Inputs x (English text), each with one correct answer y among K options | IMDB: x = a review, y ∈ {negative, positive}, K = 2 |
| Accuracy A | Share of test items answered correctly (for typed-decisions: agreement with the teacher) | 0.90 = 90% |
| Floor f_T | Accuracy of always giving the most frequent answer | IMDB 0.50; BoolQ 0.62 |
| Ceiling c_T | Best accuracy attainable: human or teacher self-agreement, or the best model seen | typed-decisions 0.735 |
| Headroom fraction u | u = (A − f_T)/(c_T − f_T): how far from floor to ceiling a model gets | BoolQ, A = 0.765: u = 0.145/0.29 = 0.5 |
| Family | One model recipe at several sizes N (number of parameters) | Pythia 70M … 12B |
| General family | The model as released, asked by prompt; its answer is the option word it finds most likely | Pythia-1.4B prompted |
| Decision family | The same pretrained model with the vocabulary output layer replaced by a K-way head, trained on labels | Pythia-1.4B + 2-way head |
| N_F(T, u) | Smallest size in family F that reaches headroom u on task T (read off a fitted curve) | parameters |
| Shrink ratio | R_T(u) = N_gen(T, u) / N_dec(T, u) | R = 100: 100× fewer parameters |
| Decade | One factor of 10. log10 R = 2 means 100×; log10 R = 3 means 1,000× | |

Comparisons are always made **at the same accuracy** (same u). Comparing accuracies at the same size would mix two
things, how much better and how much smaller, into one number.

**Worked example (E0, BoolQ).** T5-Small (60M parameters, fine-tuned) scores 76.4%. Prompted GPT-3 scores 70.2% at
13B and 77.5% at 175B. Interpolating in log size, GPT-3 reaches 76.4% at about 1.2×10¹¹ parameters. So
R ≈ 1.2×10¹¹ / 6×10⁷ ≈ 1,950, log10 R = 3.29.

---

## 2. Law, part 1: the shape of shrinkage

**Step 1. How accuracy grows with size.** On a fixed task, accuracy rises from the floor to the ceiling along an
S-shaped curve in log size. (Task scaling-law work maps loss to accuracy the same way, through a sigmoid; see
Bhagia et al. 2024 in `01_literature/PAPERS_READ.md`.) We write, for family F:

```
A_F(N) = f_T + (c_T − f_T) · σ( s_F · (log10 N − m_F) ),        σ(z) = 1 / (1 + e^(−z))
```

* `m_F` is log10 of the **half-way size**, where u = 0.5. Example: m = 9 means 1 billion parameters.
* `s_F` is the **steepness**: how fast u climbs per factor of 10 in size (units: logit-units per decade).

**Step 2. Invert it.** Since u = σ(s_F (log10 N − m_F)),

```
log10 N_F(u) = m_F + logit(u) / s_F,          logit(u) = ln( u / (1 − u) )
```

logit(0.5) = 0, logit(0.9) = 2.20, logit(0.25) = −1.10.

**Step 3. Subtract the two families.**

```
log10 R_T(u) = (m_gen − m_dec) + logit(u) · (1/s_gen − 1/s_dec)  =  Δ_T + δ_T · logit(u)
```

* **Δ_T (shift)**: orders of magnitude of shrinkage at the half-way target.
* **δ_T (tilt)**: how shrinkage changes as the target moves toward the ceiling. δ_T > 0 means the decision curve is
  steeper, so shrinkage grows when more accuracy is demanded.

**Worked example.** m_gen = 9.5 (3.2B), m_dec = 7.5 (32M), s_gen = 1, s_dec = 2. Then Δ = 2.0 and
δ = 1 − 0.5 = 0.5.
* u = 0.25: log10 R = 2 − 0.5 × 1.10 = 1.45, R ≈ 28
* u = 0.50: log10 R = 2.0, R = 100
* u = 0.90: log10 R = 2 + 0.5 × 2.20 = 3.10, R ≈ 1,260

Two numbers per task describe all of its shrinkage. The hypothesis of equal slopes (H2) is δ_T = 0; the quanta view
(H2′) predicts δ_T > 0.

**Safeguard.** Every R is also computed without any curve shape: monotone (isotonic) interpolation of the general
curve at each decision-model point (`shrinklab/curves.py: matched_ratios`). If the two disagree, the S-curve
assumption is the suspect.

---

## 3. Law, part 2: an exact decomposition

```
R_T(u) = R_head × R_infer(u) × R_adapt(u)          (in decades the terms add: Δ_T = Δ_head + Δ_infer + Δ_adapt)
```

**3a. R_head, the output layer.** A language model with vocabulary size V and width d has an output matrix of V·d
numbers. A decision model on the same backbone needs only a K·d head plus K biases. If the input and output
embeddings are separate matrices (as in Pythia):

```
R_head = N / (N − V·d + K·d + K)
```

If they are tied (one shared matrix), **R_head = 1**: the decision model still needs that matrix to read its input.

| Pythia size | 70M | 160M | 410M | 1B | 1.4B | 2.8B | 6.9B | 12B |
|---|---|---|---|---|---|---|---|---|
| Output matrix (V·d) | 25.8M | 38.6M | 51.5M | 103M | 103M | 129M | 207M | 260M |
| R_head (K = 2) | 1.58 | 1.31 | 1.15 | 1.11 | 1.08 | 1.05 | 1.03 | 1.02 |

So **the narrow output by itself buys at most 1.6×, and about 2% at 12B**. Everything beyond that must come from the
body of the network. (Numbers from the Pythia model card; `python shrinklab/params.py` reproduces the table.)

**3b. R_infer, inferring the task.** Compare the prompted general model with a **linear probe** on the *same frozen*
model (logistic regression on its last-token hidden state), both measured without the output matrix. If the probe
reaches a given accuracy at a much smaller size than prompting, the needed information was already inside the small
model. What the general model lacked was working out, from a prompt alone, what to compute and how to say it as an
answer word. Labels supply that cheaply: about 200 free numbers recover 90% of full fine-tuning on MRPC
(Aghajanyan et al. 2021).

**3c. R_adapt, adapting the reader.** Compare the probe with full fine-tuning. This is what training the reader itself,
not just a readout, adds.

**3d. A probe on early layers** keeps only the embedding and the first l blocks. Its size is a direct, training-free
measure of how much of the general network a decision needs (`probe_best` in E1).

---

## 4. Law, part 3: why the body can shrink, and the knowledge floor

**Step 1. A general model spreads its capacity over all of text.** Trained to predict every next token, it stores
grammar, style, rare words and a vast range of facts, roughly in order of how much each helps prediction: the
quantization model finds skills ("quanta") learned in order of how often they are used (Michaud et al. 2023).

**Step 2. Capacity is finite and has been measured.** About **2 bits of retrievable facts per parameter**
(Allen-Zhu & Li), once each fact has been seen about 1,000 times; about **3.6 bits per parameter** has been measured
for raw memorisation (Morris et al. 2026, who call it a lower bound on true capacity). Both are averages over a whole
model.

**Step 3. A decision model is judged only on its answer.** Capacity spent on things the answer never uses earns
nothing, so in principle it can go.

**Step 4. Three things cannot go.**
1. *Reading* the input: N_read(T, u).
2. *Facts* the answer needs that are not in the input: K_T(u) bits, hence at least K_T(u)/c parameters, c ≈ 2 bits.
3. *Skills* that combine them (comparing numbers, following a negation): N_skill(T, u).

```
N_dec(T, u)  ≳  N_read(T, u) + K_T(u)/c + N_skill(T, u)
```

The sum assumes the three parts use separate parameters (an upper estimate); full sharing would replace the sum by the
largest term (a lower estimate).

**Step 5. Labels cannot supply facts.** n training examples with K options carry at most n·log2 K bits about the
labels. A fact must be seen about 1,000 times to be stored. Example: MMLU's auxiliary training set has about 100,000
four-option questions, so at most 2×10⁵ bits, against the ~1.4×10¹⁰ bits Allen-Zhu & Li estimate a 7B model holds.
So the facts of a decision model must come from pretraining, and **for closed-book tasks the backbone must be at
least as large as the knowledge it needs: the knowledge floor.**

**Step 6. The general model needs all of that, plus more.** It must also hold whatever its training ranked ahead of
the task's needs, and the ability to infer the task from a prompt. Writing N_gen = N_dec + N_other:

```
R_T(u) = 1 + N_other(T, u) / N_dec(T, u)
```

* Large when the decision floor is small compared with what the general model must learn first (reading tasks asked
  as label words: yes/no, true/false, entailment).
* Small when the floor itself is large (knowledge tasks, where K_T/c dominates N_dec), or when the decision is
  native to next-token prediction (choosing between continuations), so N_other is small.

**Knowledge bound.** Since N_dec ≥ K_T/c: `R_T(u) ≤ c · N_gen(T, u) / K_T(u)`.

**One formula for the intuition ("rank dilution").** Suppose skills and facts have one global priority order and
the task needs m of them, the lowest-priority one at rank r_m. The general model must hold about r_m pieces, an ideal
decision model only m: `R_ideal ≈ r_m / m`. Knowledge tasks need very many pieces, so m is comparable to r_m and
R is small. Narrow reading tasks need few pieces scattered through the list, so R is large. Real decision models fall
short of the ideal, because skills are not perfectly local and some narrow skills only form under broad training
(Michaud, Parker-Sartori & Tegmark 2025), so `R_measured ≤ R_ideal`.

---

## 5. The hypotheses, as statements about Δ, δ and the factors

| | In words | Measured as | Rejected if |
|---|---|---|---|
| H0a | No shrinkage beyond the output layer | Δ_total − log10 R_head = 0 | its 90% interval excludes 0 |
| H0 | The same discount on every task | Δ_T equal across tasks | weighted χ² test rejects; the law beats a constant out of sample |
| H1 | Knowledge floor: needing stored facts reduces shrinkage | Δ(BoolQ with passage) − Δ(BoolQ without) > 0; Δ_T lower for memory tasks | the difference is ≤ 0 |
| H1b | Format: label-word decisions carry a task-inference cost | Δ_infer large for label-word tasks, ≈ 0 for LM-native ones | probe ≈ prompt curve on label-word tasks |
| H2 / H2′ | Equal slopes / decision curve steeper | δ_T = 0 / δ_T > 0 | interval of δ_T excludes the hypothesis |
| H3 | Tasks settled by the first few words shrink most | Spearman(h90_T, Δ_T) < 0 | correlation ≥ 0 |
| H4 | Small students rank well but become overconfident | slopes of ECE and log T vs log N steeper than the error slope; AUROC flat | ECE tracks error |

H1b is new: it comes from E0 (section 6) and is tested in E1.

---

## 6. First evidence: E0, published GPT-3 (prompted) vs T5 (fine-tuned) on SuperGLUE

No new compute: GPT-3 at 8 sizes, 125M to 175B (Brown et al. 2020, Table H.1), against T5 at 5 sizes, 60M to 11B
(Raffel et al. 2020, Table 14).

| Task | Answer in input? (a priori) | log10 R at T5-Small | Δ [90% CI] | δ [90% CI] |
|---|---|---|---|---|
| BoolQ | yes | 3.29 | 3.13 [2.98, 3.28] | 0.20 [0.10, 0.29] |
| CB | yes | 3.43 | 3.61 [2.65, 4.84] | 0.51 [−0.19, 1.90] |
| MultiRC | yes | 2.16 | 2.91 [2.64, 3.22] | 0.56 [0.38, 0.80] |
| RTE | yes | > 3.46 | 3.43 [3.09, 3.87] | 0.18 [−0.15, 0.50] |
| ReCoRD | partial | < 0.32 | −0.51 [−0.58, −0.44] | 0.52 [0.47, 0.57] |
| WiC | partial | > 3.46 | not estimable (prompted GPT-3 never rises) | — |
| COPA | no | < 0.32 | 0.31 [−0.12, 0.58] | 0.77 [0.41, 1.22] |
| WSC | no | 2.17 | 3.19 [2.49, 5.09] | 0.00 [−0.60, 0.91] |

What it shows:
1. **Shrinkage is not one number.** It runs from below 1× (ReCoRD and COPA at small sizes, where the *general* model
   is better) to above 2,900× (RTE, WiC, where even 175B GPT-3 never reaches the 60M T5): more than three decades of
   spread. H0 is not plausible.
2. **Label-word tasks with the answer in the input** (BoolQ, CB, MultiRC, RTE): Δ = 2.9–3.6, about 800–4,000×.
3. **ReCoRD and COPA**, where the decision is a choice between fillers or continuations that a language model scores
   directly, and commonsense is needed: Δ = −0.5 and 0.3, about 0.3–2×. T5-Small fails COPA (46%, below the 50%
   floor) where the smallest GPT-3 already gets 66–67%: the small decision model lacks the commonsense, as the
   knowledge floor predicts.
4. **Shrinkage grows toward the ceiling** (δ > 0, interval above 0) for BoolQ, MultiRC, ReCoRD and COPA, the H2′ side.
5. The a priori "answer in the input" label explains part of the spread (0.82 decades; exact permutation p = 0.13,
   8 tasks). A post hoc "LM-native format" label separates more (1.58 decades, p = 0.036), but it was chosen after
   looking, so it is a hypothesis (H1b), not a result. WSC needs commonsense yet is posed as true/false, and it shrinks
   like a reading task: the format can matter as much as the knowledge.

**Limits of E0.** The two families differ in more than the output: GPT-3 saw about 300B tokens, T5 about 1T and was
also pre-trained on a multi-task mixture of supervised tasks; GPT-3 is scored on dev sets, T5 on test sets; one is a
decoder, the other an encoder-decoder. E0 motivates the design; E1 removes these differences by using one family in
all three ways.

### 6b. E0b: the same question on Jev's own benchmark (typed-decisions leaderboard)

The typed-decisions leaderboard scores about 90 models with stated sizes on the same 2,000 test decisions, in three
families: **prompted general LLMs** (no decision training), **general decision models** (trained for typed
decisions on other data, zero-shot here) and **specialists** (fitted on the benchmark's train split). Each family is
summarised by its frontier, the best accuracy of any model at or below a size (04_experiments/E0_published_tables).

| Target accuracy | Prompted | General decision | Specialist | R_total | R_format | R_task |
|---|---|---|---|---|---|---|
| 0.55 | 3.1B | 0.94B | 0.02B | 155× | 3× | 47× |
| 0.65 | 8.5B | 2.6B | 0.04B | 193× | 3× | 58× |
| 0.735 (teacher agreement) | 26B | 3.9B | 0.11B | **230×** [160, 260] | 7× | 34× |

What it adds:
1. **On the vendor task itself, the decision model is about 230× smaller** at the teacher-agreement level, and the
   ratio rises toward the ceiling (δ > 0), as in E0.
2. **The shrinkage splits into two parts.** Training a model to answer typed decisions *in general* (no task data)
   buys only 3–7×; fitting *this task's labels* buys another 34–58×. In the language of §3a this is the analogue of
   R_infer (knowing which decision is asked, learned from the format) and R_adapt (learning this decision).
3. **Jev as an effective size** (never its real size): at 0.727 it sits where a ~24B prompted Qwen, a ~3.8B general
   decision model or a ~0.1B specialist sits. Jev is a general decision model (it takes any schema), so the fair
   comparison is the middle family.
4. The task is synthetic and reading-heavy: states are rendered from a few latent factors, and a model fitted to
   those factors scores 0.704. Little stored knowledge is needed, so H1 predicts large shrinkage, as observed.

Limits: the families differ in pretraining, architecture and generation; most scores are self-reported; the
frontier favours families with many entries. E1 repeats the comparison on one family (Pythia) with only the
readout changing (task `typed_noul`).

### 6c. E1/E2: one model family used both ways (Pythia and Qwen2.5; run 2026-11-21/22)

Each base model is used as a prompted general model (zero- and 5-shot; size = all parameters) and as a decision
model (frozen + linear probe, or fine-tuned with a K-way head; size = backbone + head), on the same test items
(2,000 per task; 600 for typed_noul). R is read at matched test accuracy against the best decision model per size
(chosen on validation). Only ratios above the noise count (decision accuracy at least 2 standard errors and 10% of the
headroom above the floor; a lower bound also 2 standard errors of a difference above the best prompted accuracy).
Fitted R(u) is shown only where both curves were measured at that u (within 0.5 decades of the sizes run).

| Task | Ladder | Measured R (accuracy) | Lower bound (accuracy) | Fitted R where both curves were measured |
|---|---|---|---|---|
| IMDB | Pythia | 69× (0.844), 49× (0.904) | | 75× at u = 0.75 [59, 98] |
| AG News | Pythia | | > 265× (0.902) | |
| BoolQ | Pythia | | > 96× (0.676) | |
| BoolQ | Qwen2.5 | 12×, 6×, 3×, 2.5× (0.82–0.87) | | 6× at u = 0.75 [3, 10] |
| typed_noul | Pythia | | > 265× (0.727) | |
| typed_noul | Qwen2.5 | | > 30× (0.775) | 33× against 5-shot, at every u |
| typed_all | Pythia | | > 265× (0.597) | |
| typed_all | Qwen2.5 | | > 30× (0.688) | 88× (u = 0.25), 54× (0.5), 33× (0.75) |
| ANLI | Pythia | | > 33× (0.406) | |
| BoolQ, no passage | Pythia | none: no decision model above the noise | | |
| BoolQ, no passage | Qwen2.5 | 9×, 5×, 2× (0.66–0.69) | | |
| MMLU | Pythia | none: every family at chance | | |
| MMLU | Qwen2.5 | 0.89×, 0.47×, 0.45×, 0.30× (0.60–0.66) | | 1.0× at u = 0.5 [0.85, 1.1] |

What it shows, hypothesis by hypothesis:
1. **H0a is rejected.** The output layer accounts for 0.00–0.06 decades (at most 1.15×) wherever the fit is not an
   extrapolation, while the measured total ratios on input-bound tasks run from 2.5–12× (BoolQ, Qwen2.5) to 50–90×
   (IMDB with Pythia, typed_all with Qwen2.5), and beyond 265× where prompted Pythia never rises.
2. **H1b is supported: the cost is task inference.** A linear probe on the frozen general model is far above the
   prompted curve on every label-word task; prompted base Pythia often never leaves the floor up to 12B while the
   probe on the same weights does. On typed_all with Qwen2.5, Δ_total = 1.73 decades splits into Δ_infer 1.56,
   Δ_adapt 0.15, Δ_head 0.03.
3. **H1, the knowledge floor, is supported across tasks.** Where the decision needs stored facts the advantage
   vanishes or reverses: on MMLU a decision model built from Qwen2.5 needs 1.1–3.3× the parameters of the prompted
   model; without its passage, BoolQ gives no measurable shrinkage with Pythia (no decision model learns it) and
   2–9× with Qwen2.5. The within-BoolQ contrast is clear for Pythia (> 96× with the passage, nothing without) but not
   for Qwen2.5 (2.5–12× with, 2–9× without, at different accuracies).
4. **H2′ (shrinkage grows toward the ceiling) is not supported within a ladder.** Where R(u) is measured at several
   u it falls or stays flat (Qwen2.5 typed_all 88× → 54× → 33×; typed_noul about 33× throughout), unlike E0 and E0b.
5. **H3 is not supported.** The decision horizon (E3, fine-tuned Pythia-1.4B) is longest on the typed tasks (90% of
   decisions settled only after 200–290 tokens, nearly the whole case), which are among those that shrink most
   (> 265×); AG News is settled after about 17 tokens and also shrinks more than 265×. Shrinkage tracks how badly
   prompting reads the decision out, not how early the decision is settled. (Most ratios are bounds, so no rank
   correlation was computed.)
6. **The general family matters as much as the task.** Qwen2.5, a far better prompted model, gives much smaller
   ratios than Pythia on the same tasks (BoolQ: 2.5–12× against more than 96×; typed_all: 33–88× against more than
   265×), through Δ_infer: the decision models are similar in size, the prompted model needed is not. R is a property
   of the pair (task, general model), as the decomposition says.
7. **H4 is not supported as stated (E6).** Smaller models rank worse too (AUROC rises with size in most families),
   and overconfidence does not grow as models shrink: fine-tuned Pythia becomes *more* overconfident as it grows on
   ANLI, BoolQ and closed-book BoolQ. A single temperature removes most miscalibration at every size (median ECE
   0.08–0.15 before, 0.02–0.04 after).

Limits: on most input tasks the decision curve is already past half-way at the smallest size (45M parameters on
IMDB) and prompted base Pythia often never rises, so Δ at u = 1/2 is rarely measurable; the matched ratios (with
their bounds) are the results. Base models with plain templates: instruction-tuned general models prompt better
(E0b) and would lower R. Qwen2.5 was fine-tuned at two sizes only. Files: `06_results/tables/e1_*`, LAB_LOG
2026-11-22.

### 6d. E8: the same results in bits (2026-11-24)

Bits per decision on the same test items, from E1's saved predictions (`04_experiments/E8_information/`, definitions
in `shrinklab/info.py`). H(Y): Shannon entropy of the answers (per question type for Jev's tasks). I = H_floor −
cross-entropy: usable information (Xu et al. 2020), after a cross-fitted temperature; for prompted models also with a
fixed preference for one answer removed (one bias per answer, cross-fitted on labelled test halves: an upper bound
in prompting's favour). Complementarity: two models' probabilities pooled (one weight each, one bias per answer,
cross-fitted); "adds" = bits the second model adds to the first. Smallest decision model: 70M (Pythia), 0.5B (Qwen2.5).

| Task | Ladder | H(Y) | Best decision model: I (share) | Best prompted: I, preference removed | Prompted adds to smallest decision model | Smallest decision model adds to prompted |
|---|---|---|---|---|---|---|
| IMDB | Pythia | 1.00 | 0.80 (0.80) | 0.75 | 0.27 | 0.01 |
| AG News | Pythia | 2.00 | 1.69 (0.84) | 1.12 | 0.01 | 0.50 |
| BoolQ | Pythia | 0.96 | 0.29 (0.31) | 0.09 | 0.08 | 0.03 |
| BoolQ | Qwen2.5 | 0.96 | 0.52 (0.54) | 0.58 | 0.26 | 0.02 |
| Jev yes/no | Pythia | 0.87 | 0.19 (0.22) | −0.02 | 0.00 | 0.12 |
| Jev yes/no | Qwen2.5 | 0.87 | 0.39 (0.44) | 0.12 | 0.07 | 0.15 |
| Jev, all | Pythia | 1.42 | 0.44 (0.30) | −0.21 | 0.00 | 0.36 |
| Jev, all | Qwen2.5 | 1.42 | 0.72 (0.49) | 0.32 | 0.06 | 0.22 |
| ANLI | Pythia | 1.58 | 0.08 (0.05) | 0.02 | 0.00 | 0.00 |
| BoolQ, no passage | Pythia | 0.96 | 0.03 (0.03) | 0.00 | 0.00 | 0.03 |
| BoolQ, no passage | Qwen2.5 | 0.96 | 0.17 (0.18) | 0.23 | 0.20 | 0.00 |
| MMLU | Pythia | 2.00 | 0.01 (0.00) | 0.01 | 0.00 | 0.00 |
| MMLU | Qwen2.5 | 2.00 | 0.71 (0.36) | 1.15 | 0.89 | 0.00 |

What it adds:
1. **The ratios survive the change of yardstick.** Matched on bits instead of accuracy (same noise rules, smaller of
   the zero- and 5-shot ratios): Pythia IMDB 14–58× (by decision size and calibration), AG News and Jev all > 265×,
   BoolQ > 33×; Qwen2.5 BoolQ 4.8× (0.5B) and 2.7× (1.5B), MMLU 0.16–1×.
2. **The knowledge floor, measured directly.** When the answer is in the input, the most informative prompted model
   adds about 0 bits to even the smallest decision model (AG News, Jev's tasks, ANLI with Pythia; 0.06–0.07 with
   Qwen2.5 on Jev's tasks): the small decision model already knows what the big generalist knows about these answers,
   and adds 0.12–0.50 bits of its own. When the answer must come from stored facts it reverses: prompted
   Qwen2.5-14B adds 0.89 bits (MMLU) and 0.20 (closed-book BoolQ) to the 0.5B decision model, which adds nothing back.
   IMDB and open-book BoolQ sit in between (world knowledge helps a little; on IMDB the gap is gone by 410M: 0.05).
3. **Prompted Pythia barely reads the evidence.** Bits that come from the BoolQ passage (cross-entropy without it
   minus with it, same questions): at most 0.06 for prompted Pythia (0.09 with 5 examples), 0.02–0.28 for decision
   models built from the same weights, 0.15–0.46 for prompted Qwen2.5. Consistent with H1b: the cost is reading the
   decision out, not knowing facts.
4. **A fixed answer preference explains little.** Removing it lifts prompting substantially only on AG News (Pythia,
   0.71 → 1.12 bits, still below the 70M decision model's 1.59). On Jev's tasks prompted Pythia stays below 0 bits:
   less informative than the answer frequencies of each question type.
5. **The format is expensive for base models.** The largest prompted Pythia puts on average (geometric mean) only
   3% (IMDB), 6% (AG News) and 19–23% (ANLI, both BoolQs) of its next-word probability on the answer words at all,
   48–76% when the answers are letters (Jev's tasks, MMLU); Qwen2.5 34–91%. Ranking the answer words hides this cost
   from our accuracies; a deployed free-text system pays it.
Files: `06_results/tables/e8_*`, `06_results/figures/e8_*`, LAB_LOG 2026-11-24.

### 6e. E7: decision depth (2026-11-25)

A logistic-regression probe after every block of every model (Pythia 8 sizes × 8 tasks, Qwen2.5 5 × 5; E1's items),
`04_experiments/E7_decision_depth/`. l* = the first block within 1 accuracy point of the last block on validation
that also passes, on the test items, a one-sided non-inferiority test at a 1-point margin. Only model–task pairs whose
last-block probe clears the noise (E1's rule) count: 37 for Pythia, 22 for Qwen2.5.

| | Pythia | Qwen2.5 |
|---|---|---|
| l* as a share of the blocks, median (from 1B up) | 0.50 (0.44) | 0.70 (0.75) |
| by task, from 1B up | BoolQ 0.38, Jev all 0.41, ANLI 0.44, IMDB 0.46, Jev yes/no 0.59, AG News 0.64 | BoolQ 0.66, Jev all 0.75, MMLU 0.78, Jev yes/no 0.88 |
| R_depth = whole decision model / model cut after l*, median (range) | 1.55 (1.0–3.0) | 1.35 (1.0–1.9) |
| best block, median share of depth (accuracy vs last block) | 0.58 (+0.7 points) | 0.83 (+1.0 point) |

What it adds:
1. **The decision is readable well before the last block**, around the middle of the stack for Pythia and at about
   three quarters for Qwen2.5. Cutting the decision model there shrinks it a further 1.3–1.6× (median; up to 3×), on
   top of the ratios of §6c. Like the output layer (≤ 1.15×), depth is a second-order term next to task inference.
2. **Two kinds of depth profile** (`fig_depth_*.pdf`; read off the test curves, median over sizes: share of the depth
   at which the probe has 50% / 90% of the last block's gain over the floor). Decisions whose evidence is in the input
   appear almost at once: AG News 0.04 / 0.04, IMDB 0.04 / 0.31, Jev all 0.05 / 0.29, Jev yes/no 0.04 / 0.17 (Pythia);
   the rest of the stack adds the last points. Decisions that need stored knowledge or reading comprehension appear
   only in the middle of the stack, abruptly: Qwen2.5 BoolQ 0.50 / 0.58, closed-book BoolQ 0.56 / 0.62, MMLU 0.64 /
   0.69 (Pythia BoolQ 0.18 / 0.32). Knowledge-bound decisions need depth as well as parameters, which is one more
   face of the knowledge floor.
3. **The exact layer is noisy.** Chosen on validation alone, l* comes earlier (median 0.29 of the depth for Pythia)
   but is then often worse on test (median −1 point; within −2 points with 90% confidence in only 12 of 37 Pythia
   pairs): 1,000 validation items (306 for Jev yes/no) cannot place a 1-point threshold reliably. The test set cannot
   show equality within 1 point either (a layer difference has a standard error of about 0.6 points), so a strict
   top-down sequence of tests stops near the top. The depth profiles (`analysis_*/fig_depth_*.pdf`) are the robust
   result; l* is a summary of them.
4. **How easy the decision is to learn.** Online code length (MDL) at the last block, as compression over a uniform
   code (median over sizes): AG News 3.9×, IMDB 3.1×, Jev all 1.3×, Jev yes/no 1.2×, BoolQ 1.08×, ANLI 1.03×, MMLU 0.96×
   (Pythia); MMLU 2.4×, BoolQ 1.7×, Jev all 1.5× (Qwen2.5). The order broadly follows the usable information of §6d.
5. **Labels the shrinkage costs.** Labelled examples a last-block probe needs to match the most accurate prompted
   model of its ladder: 8–16 on AG News (every Pythia size); IMDB 13 (12B), 244 (6.9B), 595 (2.8B); BoolQ 566–4,938
   (Pythia 1.4B up). Qwen2.5: Jev yes/no 9–62 against zero-shot and 107 to over 1,494 against 5-shot prompting; Jev all
   97–2,198; BoolQ only the 14B probe (1,313); MMLU never.
Files: `06_results/tables/e7_*`, `06_results/figures/e7_*`, LAB_LOG 2026-11-25.

### 6f. E9: two controls (2026-11-25)

**Generative fine-tuning.** The whole language model, fine-tuned with E1's recipe to write the answer word and read
out like prompting (`04_experiments/E9_controls/`), matches the decision model with a K-way head built from the same
base model: within 1 point in 27 of 50 model–task pairs, better by more than a point in 17 (MMLU with Pythia
1B/1.4B: +10 and +9 points; Jev all with Pythia 410M–1.4B: +3 to +6), worse in 6 (Jev's tasks at 70M–160M: −3 to −8;
closed-book BoolQ at 410M: −3). After fine-tuning it puts essentially all of its next-word probability on the answer words. Its shrink
ratios, counting the whole language model, are close to the decision models' (AG News > 168× vs > 265× at 70M; IMDB
68× vs 61×; Qwen2.5 BoolQ 5.5× vs 5.7×). **The shrinkage comes from training on the task, not from giving up free
text:** a "decision model" in the sense of this study is a task-trained model, whatever its output layer.

**Instruction-tuned prompting.** Against Qwen2.5-Instruct (chat format, zero- and 5-shot) the ratios of E1's Qwen2.5
decision models are as large or larger than against base prompting: BoolQ 9.8× at 0.5B (base 5.7×), closed-book BoolQ
6.8×/3.7×/1.7× (base 5.1×/2.9×/1.3×), Jev all 28.6× at 0.5B (base > 29.9×), Jev yes/no 29× at 0.5B, MMLU 0.38–1.19×
(base 0.30–1×). The caveat of §6c ("instruction tuning would lower R") is not borne out at these sizes. Limitation:
the decision is read from the first token of the reply; the largest instruct model puts almost all of that token's
probability on the answer words on BoolQ but little on MMLU and Jev all (format bits 7.9 and 3.5), where it often
starts with other words, so first-token scoring may understate it there.
Files: `06_results/tables/e9_*`, LAB_LOG 2026-11-25.

### 6g. E10: Shannon information of the inputs (2026-11-28/29)

E8 measured the decision side (H(Y), lower bounds on I(X;Y)). E10 measures the input side: the Shannon entropy H(X)
of each task's input strings, in total and for strings of length t (`04_experiments/E10_input_entropy/`,
`shrinklab/entropy.py`). The code length of an input under a language model q is Σ −log2 q(token | everything before
it) over the tokens of the input's own fields, plus one terminator token per field; the fixed template, the same for
every input, is not counted. Its mean over a task's test inputs is q's cross-entropy on the input distribution, never
below H(X) (Gibbs' inequality): every model gives an upper bound, the best model the tightest. All 13 models (Pythia
70M–12B, Qwen2.5 0.5B–14B) code the same strings (E1's test items and prompts, long field cut to 384 Pythia tokens),
in fp32 with eager attention, once with '<|endoftext|>' before the prompt and once with nothing; the shorter code is
kept per model and task (naming the choice costs 1 bit per task, so the bound stays valid).

| Task | Characters per input | H(X) ≤ (bits, 90% CI) | bits/char | Best model | bits/char, first 8 chars | first 1,024 chars | H(Y) | I(X;Y) ≥ |
|---|---|---|---|---|---|---|---|---|
| IMDB | 1,078 | 969 [954, 984] | 0.90 | Qwen2.5-14B | 1.72 | 0.88 | 1.00 | 0.80 |
| AG News | 237 | 217 [215, 219] | 0.92 | Qwen2.5-14B | 2.94 | – | 2.00 | 1.68 |
| BoolQ | 603 | 297 [289, 305] | 0.49 | Qwen2.5-14B | 1.93 | 0.53 | 0.96 | 0.58 |
| BoolQ, no passage | 43 | 54 [54, 55] | 1.26 | Qwen2.5-7B | 2.90 | – | 0.96 | 0.23 |
| ANLI | 381 | 239 [236, 243] | 0.63 | Qwen2.5-14B | 2.76 | – | 1.58 | 0.06 |
| MMLU | 446 | 272 [263, 280] | 0.61 | Qwen2.5-14B | 1.70 | 0.54 | 2.00 | 1.15 |
| Jev yes/no | 882 | 799 [789, 809] | 0.91 | Qwen2.5-14B | 2.83 | 0.71 | 0.87 | 0.38 |
| Jev, all | 977 | 837 [830, 843] | 0.86 | Qwen2.5-14B | 2.90 | 0.71 | 1.42 | 0.67 |

First t characters of the main field, averaged over the inputs at least t characters long (at 1,024 characters: 962
IMDB, 147 BoolQ, 112 MMLU, 45 Jev yes/no and 225 Jev-all inputs; "–": none that long). I(X;Y) ≥ from E8 (H(Y) minus
the cross-entropy of the most informative model).

What it adds:
1. **Inputs carry tens to hundreds of bits; answers at most two.** 54–969 bits per input, 0.5–1.3 bits per character
   (the order of Shannon's 1951 estimates for English, about 0.6–1.3), against H(Y) ≤ 2 bits. A general model,
   trained to predict every token, models all of the input's bits; a decision needs at most two.
2. **Strings of length t.** The entropy per character falls as a string gets longer: 1.7–2.9 bits per character over
   the first 8 characters, 0.5–0.9 over the first 1,024 (`fig_e10_length.pdf`): later characters are predictable
   from earlier ones (Shannon's entropy-rate estimate).
3. **The bound tightens slowly with size** (`fig_e10_scaling.pdf`): IMDB 1.38 bits per character at Pythia-70M, 0.96
   at 12B; 1.12 at Qwen2.5-0.5B, 0.90 at 14B. It is still falling at the largest size, so the true H(X) is lower than
   the table's bounds.
4. **The input's bits do not set R.** MMLU inputs carry about as many bits as BoolQ's (272 vs 297), yet with Qwen2.5
   BoolQ shrinks (1.2–5.7×) and MMLU does not (0.30–0.82×); among the tasks whose answer is in the input, AG News has
   the fewest input bits per answer bit (109) and shrinks the most (> 265×), as do Jev's tasks with 590–915. H(X)/H(Y),
   57 (BoolQ without passage) to 969 (IMDB), is only indicative (an upper bound divided by an exact value) and does
   not order the tasks by R.
5. **Memorisation is negligible except for BoolQ's passages.** The share of inputs whose main field a model codes at
   < 0.1 bits per character (near-verbatim recall) is zero for every model and task except BoolQ's Wikipedia
   passages under Qwen2.5 (14B 5.8%, 7B 2.6%, 3B 0.45%, 1.5B 0.1%): BoolQ's bound may be too low. Jev's benchmark
   was published after both families were trained.
6. **The start token matters little, except once.** Coding with or without '<|endoftext|>' changes the code length
   by at most 20 bits per input for 12 of the 13 models; for Qwen2.5-3B it costs 198 bits per input on ANLI (487 vs
   290), 42 on BoolQ and 19–34 on Jev's tasks (`e10_start_conventions.csv`), which is why both were run.
Files: `06_results/tables/e10_*`, `06_results/figures/fig_e10_*.pdf`, LAB_LOG 2026-11-28/29.

---

## 7. How the law is tested, and how its accuracy is scored

**Cases:** tasks (IMDB, AG News, BoolQ, BoolQ without passage, ANLI, MMLU; typed-decisions once its data are in) ×
ladders (Pythia; Qwen2.5 for knowledge tasks) + the published families of E0.

| Test | What it checks | Where |
|---|---|---|
| T1 Fit quality | Residuals of every S-curve; parametric vs nonparametric R agree | E0, E1 |
| T2 Uncertainty | Paired bootstrap over test items: 90% intervals for Δ, δ and each factor | E1 |
| T3 Out-of-sample accuracy | Leave-one-task-out error of Δ (in decades): law vs constant (H0) | E1 |
| T4 Replication | Rank agreement of Δ_T across Pythia, Qwen2.5 and E0 (Spearman) | E0, E1 |
| T5 Causal check | BoolQ with vs without the passage: same questions, only the need for stored facts changes | E2 |
| T6 Mechanisms | Probe vs prompt (R_infer); decision horizon (E3); pruning bound R ≥ 1/(1 − pruned share) (E4); intrinsic dimension (E5) | E1, E3–E5 |

The paper reports one scorecard: for each test, the statistic, its interval, and which hypotheses it supports or
rejects.

---

## 8. What would falsify the framework

* MMLU or BoolQ without passage shrinking about as much as IMDB at the same u: the knowledge floor is wrong.
* Probe and prompt curves coinciding on label-word tasks: there is no task-inference cost, and large R must come from
  adaptation instead.
* R_head accounting for most of R: the output format matters after all.
* S-curves failing on most tasks: part 1 is wrong; the nonparametric ratios remain valid.

---

## 9. What this says about Jev

Jev's parameter count is not public, and this study never states one (nor Astra's or Fable's). What the framework
predicts: on typed-decisions (label-word decisions about texts that hold most of the evidence) shrinkage relative to a
general model can be large, of the order E0 shows for label-word reading tasks, and E0b measures about 230× on the
leaderboard; on MMLU-style knowledge, Jev cannot be much smaller than a general model of the same MMLU accuracy
(knowledge floor). Jev enters only as an *effective
size*: the size at which our decision ladder matches its score. Above the top of the ladder this is reported as
"larger than the largest size", never extrapolated.

E1 (§6c) gives these effective sizes on our own ladders. On typed_noul (Jev 0.775), Pythia decision models reach
Jev's accuracy at about 0.7–0.8B (best decision model 0.79B, fine-tuned 0.69B), while no prompted Pythia up to 12B
gets there (zero- or 5-shot), nor any prompted Qwen2.5 up to 14.8B. On typed_all (Jev 0.727), Qwen2.5 decision
models reach it at about 0.8–1.0B (fine-tuned 0.79B, best decision model 1.0B) and the prompted Qwen2.5 never does
(0.576 zero-shot, 0.612 5-shot at 14.8B). A fine-tuned Qwen2.5-1.5B scores 0.783 on typed_all, above Jev; it is a
specialist trained on this benchmark's own train split, whereas Jev is a general decision model, so this is the
specialist comparison of §6b, not a verdict on Jev.
