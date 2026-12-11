# Data sources

Everything here is an existing, public dataset, model or published table. Nothing is generated or invented. The only
manipulation is a reading condition: BoolQ with its passage removed (same questions, same labels).

## 1. Tasks (loaded by `shrinklab/data.py` from Hugging Face `datasets`)

| Task | HF id | Splits we use | Sizes | Labels | Where the answer comes from |
|---|---|---|---|---|---|
| IMDB | `stanfordnlp/imdb`, config `plain_text` | train → train (minus 2,500 val, seed 0); test → test | 25,000 / 25,000 | negative, positive | the review (input) |
| AG News | `fancyzhx/ag_news` | train → train (minus 6,000 val); test → test | 120,000 / 7,600 | World, Sports, Business, Sci/Tech | the article (input) |
| BoolQ | `google/boolq` | train → train (minus 1,000 val); validation → **test** (test labels are not public) | 9,427 / 3,270 | no, yes | the passage (input) |
| BoolQ, passage removed | same | same items as BoolQ | same | no, yes | stored facts (memory) |
| ANLI | `facebook/anli`, `plain_text` | train_r1–r3 → train; dev_r1–r3 → val; test_r1–r3 → test | 162,865 / 3,200 / 3,200 | entailment, neutral, contradiction | the premise (input), plus reasoning |
| MMLU | `cais/mmlu` | `auxiliary_train` → train (4-option questions only); `all` validation → val; `all` test → test | ≈100k / 1,531 / 14,042 | A–D | stored facts (memory) |

**Subsamples (config.json):** 5,000 train, 1,000 val, 2,000 test per task, drawn once with seed 0. Every model of every
family sees exactly the same items, which is what makes the paired bootstrap valid. Long fields are cut to their first
384 tokens of the model's tokenizer (`max_field_tokens`) so every prompt fits.

**Licences** (read each dataset card before redistributing anything): BoolQ CC BY-SA 3.0; ANLI CC BY-NC 4.0; MMLU MIT;
IMDB and AG News research use as stated on their cards.

**Prompts** are fixed in `shrinklab/data.py` (`TASKS[...]["template"]`), with one answer word per option (the
verbalizer, e.g. " positive"). The same rendered text goes to the prompted model, the probe and the fine-tuned model.

## 2. typed-decisions (Jev's benchmark): `LocalLLaMA/typed-decisions`

Checked 2026-11-21 on the dataset card (https://huggingface.co/datasets/LocalLLaMA/typed-decisions). Apache-2.0.
* **What it is.** Synthetic cases from four workflows (agent traces, customer service, invoices, security incidents);
  each case is one state (JSON, 300–450 characters) plus five typed questions: `noul` (yes/no), `choice` (one of 4–5
  labels) or `score` (an ordered scale of 4–5 levels). Every option has a written description in `criteria`.
* **Sizes.** Config `all`: train 1,200 cases (6,000 decisions), test 400 cases (2,000 decisions). By type in test:
  noul 600, choice 600, score 800. 20 question types (4 workflows × 5), each with a fixed option set.
* **Labels.** Gold = mean of three samples (temperature 0.7) from "a teacher of roughly 4B-class capability"
  (**not** the Astra + Fable average of TypeSafe's own evals). Accuracy = argmax agreement with gold.
* **Reference points (card).** Prior that ignores the input 0.470; a model fitted to the latent factors that
  generated each case 0.704; a fresh teacher sample against gold 0.735 (per question 0.560 to 0.937). Jev 1.13.0
  0.727 (by type: noul 0.775, choice 0.720, score 0.696, as given on the card).
* **Our loader** (`shrinklab/data.py`, task `typed_noul`): the 6 yes/no question types; one example per
  (case, question); label = gold argmax; validation = 200 whole train cases, so no case straddles two splits.
  Sizes: train 1,494, val 306, test 600 decisions; majority class 50.8% (test). Mean per-item teacher self-agreement
  on these test items (`label_agreement.argmax_agree`): 0.712 (0.58 to 0.84 by question type). Choice and score
  questions (variable option sets) are not loaded yet.
* **Published scores of about 90 models** (sizes as stated by their sources) are copied into
  `raw/published/typed_decisions_leaderboard.csv` and analysed in E0b.

## 3. Published tables (E0) — copied exactly, one CSV per source table

| File | Source | What |
|---|---|---|
| `raw/published/gpt3_tableH1_superglue.csv` | Brown et al. 2020, Table H.1, p. 63 | GPT-3 125M–175B, zero/one/few-shot (K = 32), SuperGLUE dev |
| `raw/published/t5_table14_superglue.csv` | Raffel et al. 2020, Table 14, p. 39 | T5 60M–11B fine-tuned, SuperGLUE test |
| `raw/published/superglue_task_meta.csv` | Wang et al. 2019, Tables 1, 3, 4 | split sizes, most-frequent-class floors, human estimates; our two task labels |
| `raw/published/typed_decisions_leaderboard.csv` | typed-decisions dataset card (zero-shot and fitted-on-train tables) + open-alternative-jev README | about 90 models: family, stated size, accuracy, who scored it, whether it enters the frontier (E0b) |

The `evidence_in_input` label was fixed before running E0; `lm_native_format` was added after seeing it and is marked
post hoc in the file and in every result that uses it.

## 4. Model ladders

| Ladder | Ids | Sizes | Why |
|---|---|---|---|
| Pythia (EleutherAI, Apache-2.0) | `EleutherAI/pythia-{70m,160m,410m,1b,1.4b,2.8b,6.9b,12b}` | exact counts in `shrinklab/params.py` (model card) | same data in the same order at every size: size is the only change |
| Qwen2.5 base | `Qwen/Qwen2.5-{0.5B,1.5B,3B,7B,14B}` | counted at run time | strong enough for knowledge tasks where Pythia stays at chance; check each model card's licence |

Parameter counts are always measured on the loaded model (`models.count_params`), never typed in, except the Pythia
table, which is copied from the model card and checked by the smoke test.

## 5. Round-1 material that can be reused (read-only, in ~/Desktop/JEV)

* **Jev's answers** (jev-1.13.0, Zenodo doi:10.5281/zenodo.23039006, via `results/predictions/jev/`): licensed for
  research and evaluation only, **no training on them**. Used only to place Jev on our curves as an effective size.
* **Zero-pretraining decision models of known size** (`results/tables/tfidf_lr_params.csv`, `scores_test.csv`):
  TF-IDF logistic regression with 401,267 features on IMDB (≈0.4M parameters, 90.4%) and 440,714 features × 4 classes
  on AG News (≈1.8M parameters, 92.4%). These show how far a reader with no pretraining gets on label-learnable tasks,
  and how it fails where knowledge is needed (MMLU 28.0%).
* Note: round-1 test sets are the full test splits; E1 uses 2,000-item subsamples, so compare round-1 numbers only
  with their own intervals in mind.

## 6. Where processed data go

`processed/` is empty by design: datasets are read from the Hugging Face cache each run. Per-item predictions go to
`04_experiments/E*/results/preds/` and are the raw material of every figure.

## 7. Ceilings used in E1 (config.json → "ceilings")

The analysis uses max(value below, best accuracy observed in E1 + 0.005), so a ceiling can only rise with the data.

| Task | Value | Source (all verified numbers) |
|---|---|---|
| IMDB | 0.97 | Jev 1.13 and Qwen3.8-27B both 96.5% on the full test set (round 1, `scores_test.csv`) |
| AG News | 0.93 | best round-1 model, TF-IDF LR 92.4% (Jev 88.5%); published state of the art is higher, so treat as a minimum |
| BoolQ | 0.912 | T5-11B 91.2% (Raffel Table 14); Jev 91.2% (round 1) |
| BoolQ, passage removed | data-driven | no external reference; best model observed in E1 |
| ANLI | 0.75 | Jev 74.0%, Qwen3.8-27B 74.0% (round 1) |
| MMLU | 0.92 | Jev 91.8% (round 1) |
| typed-decisions | 0.735 | teacher self-agreement (one fresh sample vs gold; a model can exceed it) |
| typed_noul (our yes/no subset) | 0.84 | best published yes/no accuracy (meraGPT Decider 1, 0.840 on `noul`; dataset card) |
