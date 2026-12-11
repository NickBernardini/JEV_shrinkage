# Papers: what each one asked, did, found, and why it matters here

*Checked 2026-11-21 against each paper's abstract page or the table we use. "Body, confirm" marks a detail taken from
the paper body or the earlier background doc that you should confirm when you read the PDF (the course requires
reading the main sources yourselves). Only the loss-vs-size part of scaling-law papers is used.*

Corrections to the brief found while checking are listed at the end.

---

## A. How much one parameter can hold

**1. Allen-Zhu & Li, "Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws"** (arXiv:2404.05405,
ICLR 2025). https://arxiv.org/abs/2404.05405
* *Question.* How many bits of facts can a language model store per parameter?
* *Did.* Synthetic biographies with randomly drawn attributes (so the information content is known), models of many
  sizes trained from scratch, retrievable knowledge converted to bits.
* *Found.* Models store **2 bits of knowledge per parameter**, even when quantised to int8; a 7B model can hold
  14B bits, more than English Wikipedia plus textbooks by their estimate. Prepending the source domain
  (e.g. wikipedia.org) raises capacity. Confirmed in the PDF (pp. 3–4): reaching 2 bits/parameter needs each fact
  to be seen about **1,000 times** ("1000-exposure"); with 100 exposures capacity falls to about 1 bit/parameter;
  int8 keeps capacity, int4 lowers it to 0.7 bit/parameter.
* *Why it matters.* Gives the constant c ≈ 2 in the knowledge floor N_dec ≥ K_T/c (FRAMEWORK.md §4).

**2. Morris, Sitawarin, Guo, Kokhlikyan, Suh, Rush, Chaudhuri & Mahloujifar, "How much can language models
memorize?"** (ICML 2026, PMLR 306:90392–90411). https://proceedings.mlr.press/v306/morris26a.html
* *Question.* How much can a model store, separately from what it learns as general rules?
* *Did.* Separated "unintended memorisation" from generalisation; trained hundreds of GPT-style models from 500K to
  1.5B parameters, including on data with no patterns.
* *Found.* About **3.6 bits per parameter** (3.5–3.6 across their models, p. 5). Models memorise until capacity
  fills; then unintended memorisation falls as they start to generalise. The authors call this a **lower bound** on
  capacity, because gradient descent need not reach the optimum (p. 5).
* *Why it matters.* The highest measured value of c (raw memorisation, not retrievable facts). For facts a decision
  must *retrieve*, 2 bits/parameter is the safer value.

## B. Loss against size (the reference form only)

**3. Kaplan et al. 2020, "Scaling Laws for Neural Language Models"** (arXiv:2001.08361).
* *Found.* Loss falls as a power law in non-embedding parameters, L ∝ N^(−α_N) with α_N ≈ 0.076 (no floor term).
* *Why it matters.* Origin of the power-law picture; we use only the size dependence.

**4. Hoffmann et al. 2022 (Chinchilla, arXiv:2203.15556) and Besiroglu, Erdil, Barnett & You 2024, "Chinchilla
Scaling: A replication attempt"** (arXiv:2404.10102).
* *Found.* L(N, D) = E + A/N^α + B/D^β. Re-fit by Besiroglu et al.: **E = 1.8172, A = 482.01, α = 0.3478**
  (B = 2085.43, β = 0.3658). The published fit (E = 1.69, A = 406.4, α = 0.34) was rounded and its optimiser stopped
  early.
* *Why it matters.* The standard loss-vs-size term; its floor E is the analogue of our accuracy ceiling.

## C. Why accuracy grows with size: theories that predict different things for a decision output

**5. Sharma & Kaplan, "Scaling Laws from the Data Manifold Dimension"** (JMLR 23(9), 2022).
https://www.jmlr.org/papers/v23/20-1111.html
* *Found.* If networks regress on a data manifold of intrinsic dimension d, the size exponent is α ≈ 4/d;
  confirmed in teacher/student setups, image classifiers and GPT-type language models.
* *Why it matters.* If the exponent is set by the input, narrowing the output should shift curves, not steepen them
  (H2).

**6. Bahri, Dyer, Kaplan, Lee & Sharma, "Explaining Neural Scaling Laws"** (PNAS 2024; arXiv:2102.06701).
* *Found.* Four regimes (variance- vs resolution-limited, for data and for size). Variance-limited exponents are 1;
  resolution-limited ones scale like 1/d. Merging CIFAR-100 into fewer superclasses left the **data-size** exponent
  unchanged (α_D ≈ 0.38–0.42 for every number of classes), while input noise changed it strongly (0.58 → 0.29).
  Their reading: networks largely learn the input manifold regardless of the labels.
* *Why it matters.* The basis for H2, with a caveat: it concerns data size and fewer classes, not model size and a
  yes/no decision.

**7. Michaud, Liu, Girit & Tegmark, "The Quantization Model of Neural Scaling"** (NeurIPS 2023; arXiv:2303.13506).
* *Found.* If skills ("quanta") are learned in order of decreasing use frequency and frequencies follow a power law,
  loss falls as a power law. Clustering language-model gradients gives quanta whose frequencies roughly match the
  measured exponent.
* *Why it matters.* Basis for H2′ (narrow tasks use few quanta, so the decision curve can be steeper) and for the
  "rank dilution" formula R_ideal ≈ r_m/m.

**8. Cagnetta, Raventós, Ganguli & Wyart, "Deriving Neural Scaling Laws from the statistics of natural language"**
(arXiv:2602.07488, 2026).
* *Found.* Two statistics of language, the decay of pairwise token correlations with distance and the decay of
  next-token conditional entropy with context length, predict **data-limited** scaling exponents with no free
  parameters (GPT-2 and LLaMA-style models on TinyStories and WikiText).
* *Why it matters.* The template for E3: we measure how fast decision uncertainty falls with input length. The link
  to *model size* is our hypothesis (H3), not their result.

## D. Specifying a decision is cheap once a reader exists

**9. Aghajanyan, Zettlemoyer & Gupta, "Intrinsic Dimensionality Explains the Effectiveness of Language Model
Fine-Tuning"** (ACL 2021; arXiv:2012.13255).
* *Found.* Training only **200 parameters** (randomly projected into the full space) reaches 90% of full fine-tuning
  on MRPC with RoBERTa. Larger pretrained models have lower intrinsic dimension after a fixed amount of pretraining.
  Compression-based generalisation bounds follow that do not depend on the full parameter count.
* *Why it matters.* Why R_infer can be large: telling a reader *which* decision to make costs almost nothing when it
  comes from labels, while a prompted model must infer it.

## E. Measured shrinkage (each holds different things fixed)

**10. Hsieh et al., "Distilling Step-by-Step!"** (ACL Findings 2023; arXiv:2305.02301).
* *Found.* A fine-tuned **770M T5 beats few-shot-prompted 540B PaLM** using 80% of the data on one of their four
  benchmarks, trained on PaLM's answers plus rationales; standard fine-tuning of the same T5 cannot match it with
  100%. Confirmed in the PDF: the benchmark is **ANLI** (p. 8). Across tasks they beat few-shot PaLM with a 220M T5
  on e-SNLI ("over 2000× smaller"), 770M on ANLI and SVAMP ("over 700× smaller") and 11B on CQA ("over 45× smaller")
  (p. 7).
* *Why it matters.* Published shrink factors of 45× to over 2,000× against a *prompted* general model, made
  possible by richer supervision than labels; the knowledge-heavy task (CQA, commonsense QA) shrinks least, as H1
  predicts.

**11. Schick & Schütze, "It's Not Just Size That Matters: Small Language Models Are Also Few-Shot Learners"**
(NAACL 2021; arXiv:2009.07118).
* *Found.* GPT-3-level few-shot SuperGLUE performance with models "several orders of magnitude smaller", by turning
  inputs into cloze questions and training with gradients. Confirmed in the PDF: ALBERT-xxlarge-v2, **223M
  parameters** (Table 4, p. 8), **32 labelled examples** per task, "only 0.1% of its parameters" (p. 2).
* *Why it matters.* Large shrinkage even with tiny label sets: consistent with R_infer being cheap to remove.

**12. Reda, Jangda & Chintalapudi, "How Many Parameters Does Your Task Really Need? Task Specific Pruning with
LLM-Sieve"** (arXiv:2505.18350, 2025).
* *Found.* On 3.8B–70B models, **20–75% of weights removed for 1–5% accuracy loss**, using output-aligned
  projections and a genetic algorithm that sets a pruning level per matrix; a few "bottleneck" matrices concentrate
  task-critical knowledge.
* *Why it matters.* A top-down bound: R ≥ 1.25–4× by pruning alone (E4).

**13. Eldan & Li, "TinyStories"** (arXiv:2305.07759, 2023).
* *Found.* Models **below 10M parameters** (even with one transformer block) write fluent, consistent stories when
  trained on simple child-vocabulary text, whereas ~125M models trained on broad text rarely stay coherent beyond a
  few words.
* *Why it matters.* Narrowing the *input* distribution shrinks the reader: N_read depends on how varied inputs are.

**14. Muralidharan et al., "Compact Language Models via Pruning and Knowledge Distillation" (Minitron)**
(NeurIPS 2024; arXiv:2407.14679).
* *Found.* Nemotron-4 15B compressed **2–4×** (to 8B and 4B) with <3% of the original data; up to 40× fewer training
  tokens per model and up to 16% better MMLU than training from scratch.
* *Why it matters.* The contrast case: when the small model must stay *general*, shrinkage is only 2–4×.

**15. Abbes et al., "Small Encoders Can Rival Large Decoders in Detecting Groundedness"** (arXiv:2506.21288, 2025).
* *Found.* Fine-tuned RoBERTa and NomicBERT match Llama3-8B and GPT-4o at deciding whether a document grounds a query,
  with latency lower by orders of magnitude.
* *Why it matters.* A binary reading decision kept up at a small fraction of the size.

**16. Ghita, Desai & Boier (NVIDIA), "Scaling Laws for Task-Specific LLM Distillation"** (arXiv:2606.24747, 2026).
* *Found.* On a 35-class financial-headline task, Qwen3-32B pruned and distilled to **16% of its size (5.24B)** keeps
  Macro-F1 ≈ 0.78 (unpruned self-distilled baseline 0.85), while **MMLU falls from 83.6 to about 26, chance level**.
  Chain-of-thought supervision recovers general knowledge that label-only training loses.
* *Why it matters.* Direct evidence for the knowledge floor's mirror image: a narrow decision survives compression that
  destroys general knowledge.

**17. Busbridge et al., "Distillation Scaling Laws"** (ICML 2025; arXiv:2502.08606).
* *Found.* A law for student loss from compute split between teacher and student; with an existing teacher,
  distillation beats supervised training up to a compute level that grows with student size. Confirmed in the PDF
  (pp. 2, 5): the **capacity gap**, where a stronger teacher produces a worse student; they show it is a gap in
  learning capacity, not only in relative size.
* *Why it matters.* Our teacher exists (the favourable case); the capacity gap warns about the smallest students.

## F. Closest work, and what is new here

**18. Michaud, Parker-Sartori & Tegmark, "On the creation of narrow AI: hierarchy and nonlocality of neural network
skills"** (NeurIPS 2025; arXiv:2505.15811).
* *Found.* On a synthetic compositional task, some narrow skills are learned only when training covers a broad
  distribution (it acts as a curriculum). Skills are not localised to prunable parts, yet pruning still beats
  distillation; a regulariser can align skills with prunable components.
* *Why it matters.* The closest conceptual work. It explains why real decision models fall short of the ideal
  shrinkage (R_measured ≤ R_ideal) but does not measure size ratios on real benchmarks.

**19. Pecher, Srba & Bielikova, "Comparing Specialised Small and General Large Language Models on Text
Classification: 100 Labelled Samples to Achieve Break-Even Performance"** (arXiv:2402.12819, 2024).
* *Found.* Fine-tuned small models match or beat prompted large models after roughly 10–1,000 labelled samples,
  depending on the task (8 classification datasets).
* *Why it matters.* Studies the *label* budget at which specialisation wins, not the *size* ratio.

**20. Cao et al., "Task-Specific Efficiency Analysis: When Small Language Models Outperform Large Language Models"**
(arXiv:2603.21389, 2026).
* *Found.* Across 16 models (0.5B–72B) on five tasks, prompted IMDB accuracy is flat: Qwen2.5-0.5B 91.7% vs
  Qwen2.5-72B 88.6%.
* *Why it matters.* Prompted curves can already be at the ceiling for easy reading tasks in heavily trained families,
  so R must be read at targets both curves actually cross.

**What is new here.** None of 1–20 defines shrinkage as a matched-accuracy size ratio across tasks and targets, gives
log10 R(u) = Δ + δ·logit(u), splits R into output-layer, task-inference and adaptation factors, or tests a knowledge
floor across existing benchmarks with an out-of-sample error score. Closest: 16 (one task, compression path) and
18 (mechanisms on synthetic data).

## G. Tools and data

**21. Xiao et al., "Densing Law of LLMs"** (arXiv:2412.04315, 2024). Effective parameter size = the size a reference
family needs (via a fitted scaling law) to match a model's score; capacity density = effective/actual size; it
doubles roughly every three months. *Use:* the way Jev is placed on our ladder.

**22. Biderman et al., "Pythia"** (ICML 2023; arXiv:2304.01373). Eight sizes, 70M–12B, all trained on the same
299.9B tokens of the Pile in the same order; parameter counts from the model card are in `shrinklab/params.py`.
*Use:* the controlled ladder of E1.

**23. Brown et al. 2020 (GPT-3, arXiv:2005.14165, Table H.1); Raffel et al. 2020 (T5, arXiv:1910.10683, Table 14);
Wang et al. 2019 (SuperGLUE, arXiv:1905.00537, Tables 1, 3, 4).** *Use:* every number in E0, copied in
`03_data/raw/published/`.

**24. Bhagia et al. 2024, "Establishing Task Scaling Laws via Compute-Efficient Model Ladders"** (AI2;
arXiv:2412.04403). Size and data predict a task loss, and a sigmoid maps task loss to accuracy, within 2 points on
four multiple-choice tasks. *Use:* precedent for the S-shaped accuracy curve.

**25. Hinton, Vinyals & Dean 2015, "Distilling the Knowledge in a Neural Network"** (arXiv:1503.02531).
Background: soft targets carry more information per example than hard labels.

**26. Kumar, Raghunathan, Jones, Ma & Liang 2022, "Fine-Tuning can Distort Pretrained Features and Underperform
Out-of-Distribution"** (ICLR 2022; arXiv:2202.10054). https://arxiv.org/abs/2202.10054
* *Question.* Why can full fine-tuning do worse than a linear probe on frozen features?
* *Did.* Theory for two-layer linear networks plus experiments on 10 distribution-shift datasets.
* *Found.* Fine-tuning a randomly initialised head distorts the pretrained features in the first steps. Training
  the head first as a linear probe and then fine-tuning everything ("LP-FT") is about 1% better in-distribution
  and about 10% better out-of-distribution than full fine-tuning (abstract).
* *Why it matters.* Our fine-tuned decision models use LP-FT. With a random head, Pythia-70M/160M trained on 1,494
  typed-decisions labels learned little more than each question type's most frequent answer, while a linear probe on
  the same frozen features reached about 0.75 (LAB_LOG, 2026-11-21).

---

## Corrections to the brief found while checking (2026-11-21)

1. Cagnetta et al. 2026 is titled "Deriving Neural Scaling Laws from the statistics of natural language" and predicts
   **data-limited** exponents. E3/H3 borrows the idea by analogy.
2. Bahri et al.'s superclassing result is about the **data-size** exponent, not model size.
3. "Small Encoders Can Rival Large Decoders" compares RoBERTa and **NomicBERT** (not ModernBERT) with Llama3-8B and
   GPT-4o.
4. The Densing Law abstract gives a doubling time of about three months.
5. The brief's optional "Jev's probabilities as distillation targets" is not allowed with the round-1 responses
   (licence: research and evaluation only, no imitation training). Removed from E1.
6. Hsieh et al.'s 770M-vs-540B result is on ANLI (confirmed in the PDF, p. 8).
7. Morris et al.'s 3.6 bits/parameter is **not an upper bound**: the authors call their measurement a lower bound on
   capacity (p. 5). It is simply the highest measured value of c.
8. **The typed-decisions teacher is not GPT-6 Astra + Claude Fable 5.1.** The dataset card says the gold is the mean
   of three samples (temperature 0.7) from "a teacher of roughly 4B-class capability". The Astra + Fable average is
   the reference of TypeSafe's in-house evals (evals.typesafe.ai), a different set of cases. The 73.5% ceiling is
   right, but it is one fresh teacher sample against gold, so a model that predicts the teacher's average answer can
   legitimately exceed it.

PDF checks (2026-11-21, `scripts/check_claims.py` on the files in `pdfs/`) confirmed items 1, 2, 10, 11, 16 and 17
above, with page numbers in each entry.
