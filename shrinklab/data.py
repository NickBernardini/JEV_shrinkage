"""Tasks in one standard format, loaded from Hugging Face `datasets` (cached copies work offline).

Each example is a dict:
    uid       stable id ("<split>/<row>")
    label     int, index into TASKS[name]["labels"]
    evidence  the text the answer is read from (review, article, passage, premise); '' if none
    question  the question/hypothesis ('' if none)
    options   answer texts for multiple-choice tasks (MMLU)
    subject   MMLU subject
Every model family (prompted, probe, fine-tuned) sees exactly the same rendered prompt, so the only thing that
changes between families is how the decision is read out.

Splits: 'train' (what decision models learn from), 'val' (hyperparameters), 'test' (what every model is scored on).
Validation sets are carved from train with seed 0, as in round 1.
"""

import re

import numpy as np

_BR = re.compile(r"<br\s*/?>", re.I)


def clean(s):
    return re.sub(r"\s+", " ", _BR.sub(" ", str(s))).strip()


TASKS = {
    "imdb": dict(labels=["negative", "positive"], verbalizers=[" negative", " positive"], truncate_field="evidence",
                 template="Review: {evidence}\nSentiment (positive or negative):", knowledge="input"),
    "ag_news": dict(labels=["World", "Sports", "Business", "Sci/Tech"],
                    verbalizers=[" World", " Sports", " Business", " Science"], truncate_field="evidence",
                    template="Article: {evidence}\nTopic (World, Sports, Business or Science):", knowledge="input"),
    "boolq": dict(labels=["no", "yes"], verbalizers=[" no", " yes"], truncate_field="evidence",
                  template="Passage: {evidence}\nQuestion: {question}?\nAnswer (yes or no):", knowledge="input"),
    # E2: the same BoolQ questions with the passage removed. Same format, same labels; the facts must come from memory.
    "boolq_closed": dict(labels=["no", "yes"], verbalizers=[" no", " yes"], truncate_field="question",
                         template="Question: {question}?\nAnswer (yes or no):", knowledge="memory"),
    "anli": dict(labels=["entailment", "neutral", "contradiction"], verbalizers=[" true", " neither", " false"],
                 truncate_field="evidence",
                 template="Premise: {evidence}\nHypothesis: {question}\n"
                          "Given the premise, is the hypothesis true, false or neither? Answer:", knowledge="input"),
    "mmlu": dict(labels=["A", "B", "C", "D"], verbalizers=[" A", " B", " C", " D"], truncate_field="question",
                 template="The following is a multiple choice question about {subject}.\n\n{question}\n"
                          "A. {o0}\nB. {o1}\nC. {o2}\nD. {o3}\nAnswer:", knowledge="memory"),
    # Jev's own benchmark (LocalLLaMA/typed-decisions), yes/no ("noul") questions only: 6 question types,
    # 1,800 train and 600 test decisions. Label = argmax of the teacher's gold distribution (the benchmark's accuracy).
    "typed_noul": dict(labels=["false", "true"], verbalizers=[" no", " yes"], truncate_field="evidence",
                       template="Case: {evidence}\nStatement: {question}\nIs the statement true? Answer (yes or no):",
                       knowledge="input"),
    # All 2,000 test decisions of typed-decisions (noul, choice, score), as lettered options A-E. Each question has
    # its own number of options (2-5): `n_options` per example; models mask the letters a question does not have.
    "typed_all": dict(labels=["A", "B", "C", "D", "E"], verbalizers=[" A", " B", " C", " D", " E"],
                      truncate_field="evidence", knowledge="input", variable_options=True,
                      template="Case: {evidence}\nQuestion: {question}\n{options_block}Answer:"),
}


def n_classes(task):
    return len(TASKS[task]["labels"])


# ---------------------------------------------------------------------------------------------------------------
# Loading

def _hold_out(n, n_val, seed=0):
    rng = np.random.default_rng(seed)
    val = np.sort(rng.choice(n, size=n_val, replace=False))
    mask = np.ones(n, bool)
    mask[val] = False
    return np.flatnonzero(mask), val


def _subsample(rows, n, seed):
    if n is None or n >= len(rows):
        return rows
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(rows), size=n, replace=False))
    return [rows[i] for i in idx]


def load_task(task, split, n=None, seed=0):
    """List of examples for task/split; n = fixed-seed random subsample (the same items for every model)."""
    from datasets import load_dataset
    if task == "imdb":
        if split == "test":
            d = load_dataset("stanfordnlp/imdb", "plain_text", split="test")
            rows = [dict(uid=f"test/{i}", label=int(r["label"]), evidence=clean(r["text"]), question="")
                    for i, r in enumerate(d)]
        else:
            d = load_dataset("stanfordnlp/imdb", "plain_text", split="train")
            tr, va = _hold_out(len(d), 2500)
            rows = [dict(uid=f"train/{i}", label=int(d[int(i)]["label"]), evidence=clean(d[int(i)]["text"]),
                         question="") for i in (tr if split == "train" else va)]
    elif task == "ag_news":
        if split == "test":
            d = load_dataset("fancyzhx/ag_news", split="test")
            rows = [dict(uid=f"test/{i}", label=int(r["label"]), evidence=clean(r["text"]), question="")
                    for i, r in enumerate(d)]
        else:
            d = load_dataset("fancyzhx/ag_news", split="train")
            tr, va = _hold_out(len(d), 6000)
            rows = [dict(uid=f"train/{i}", label=int(d[int(i)]["label"]), evidence=clean(d[int(i)]["text"]),
                         question="") for i in (tr if split == "train" else va)]
    elif task in ("boolq", "boolq_closed"):
        if split == "test":  # BoolQ test labels are not public: the official validation set is our test set
            d = load_dataset("google/boolq", split="validation")
            idx = range(len(d))
            pre = "test"
        else:
            d = load_dataset("google/boolq", split="train")
            tr, va = _hold_out(len(d), 1000)
            idx = tr if split == "train" else va
            pre = "train"
        rows = []
        for i in idx:
            r = d[int(i)]
            rows.append(dict(uid=f"{pre}/{i}", label=int(r["answer"]), question=clean(r["question"]),
                             evidence=clean(r["passage"]) if task == "boolq" else ""))
    elif task == "anli":
        hf = {"train": "train", "val": "dev", "test": "test"}[split]
        rows = []
        for rnd in ("r1", "r2", "r3"):
            d = load_dataset("facebook/anli", "plain_text", split=f"{hf}_{rnd}")
            rows += [dict(uid=f"{hf}_{rnd}/{i}", label=int(r["label"]), evidence=clean(r["premise"]),
                          question=clean(r["hypothesis"])) for i, r in enumerate(d)]
    elif task == "mmlu":
        rows = _load_mmlu(split)
    elif task == "typed_noul":
        rows = _load_typed(split, kinds=("noul",))
    elif task == "typed_all":
        rows = _load_typed_all(split)
    else:
        raise KeyError(f"unknown task {task!r}; known: {sorted(TASKS)} (typed-decisions: see 03_data/DATA_SOURCES.md)")
    return _subsample(rows, n, seed)


def _load_mmlu(split):
    from datasets import load_dataset
    if split == "train":  # MMLU has no training set; Hendrycks et al. ship 'auxiliary_train' (ARC, OBQA, RACE, MCTest)
        d = load_dataset("cais/mmlu", "auxiliary_train", split="train")
        rows = []
        for i, r in enumerate(d):
            r = r.get("train", r)  # some revisions nest each row under a 'train' key
            if len(r["choices"]) == 4:
                rows.append(dict(uid=f"aux/{i}", label=int(r["answer"]), question=clean(r["question"]),
                                 options=[clean(c) for c in r["choices"]], subject="general knowledge", evidence=""))
        return rows
    d = load_dataset("cais/mmlu", "all", split="validation" if split == "val" else "test")
    return [dict(uid=f"{split}/{i}", label=int(r["answer"]), question=clean(r["question"]),
                 options=[clean(c) for c in r["choices"]], subject=str(r["subject"]).replace("_", " "), evidence="")
            for i, r in enumerate(d)]


def _load_typed(split, kinds=("noul",), n_val_cases=200):
    """typed-decisions, one example per (case, question) of the given types. Validation = 200 whole train cases
    (no case appears in two splits). Extra fields: gold_p (teacher probability of 'true'), agree (whether a fresh
    teacher sample's argmax matched gold: its mean is the per-question ceiling), qname, workflow."""
    import json

    from datasets import load_dataset
    d = load_dataset("LocalLLaMA/typed-decisions", "all", split="test" if split == "test" else "train")
    cases = range(len(d))
    if split != "test":
        tr, va = _hold_out(len(d), n_val_cases)
        cases = tr if split == "train" else va
    rows = []
    for i in cases:
        r = d[int(i)]
        qs, gold = json.loads(r["questions"]), json.loads(r["gold"])
        agree = json.loads(r["label_agreement"]) if r.get("label_agreement") else {}
        for name, spec in qs.items():
            if spec["type"] not in kinds:
                continue
            crit = spec.get("criteria") or {}
            q = spec["instructions"]
            if isinstance(crit, dict) and crit.get("true") and crit.get("false"):
                q += f" (yes means: {crit['true']} no means: {crit['false']})"
            q = clean(q)
            g = gold[name]
            rows.append(dict(uid=f"{split}/{r['id']}/{name}", label=int(g["label"] == "true"),
                             evidence=clean(f"[{r['workflow'].replace('_', ' ')}] {r['state']}"), question=q,
                             gold_p=float(g["probabilities"]["true"]), qname=f"{r['workflow']}/{name}",
                             agree=float(agree.get(name, {}).get("argmax_agree", np.nan)), workflow=r["workflow"]))
    return rows


def _load_typed_all(split, n_val_cases=200):
    """typed-decisions, every question, as lettered options in the order the question schema lists them
    (noul: no, yes; choice: the criteria keys; score: levels 0, 1, ...). Same case split as _load_typed."""
    import json

    from datasets import load_dataset
    d = load_dataset("LocalLLaMA/typed-decisions", "all", split="test" if split == "test" else "train")
    cases = range(len(d))
    if split != "test":
        tr, va = _hold_out(len(d), n_val_cases)
        cases = tr if split == "train" else va
    rows = []
    for i in cases:
        r = d[int(i)]
        qs, gold = json.loads(r["questions"]), json.loads(r["gold"])
        agree = json.loads(r["label_agreement"]) if r.get("label_agreement") else {}
        for name, spec in qs.items():
            crit, g, kind = spec.get("criteria") or {}, gold[name], spec["type"]
            if kind == "noul":
                keys = ["false", "true"]
                opts = [f"{w}: {crit[k]}" if isinstance(crit, dict) and crit.get(k) else w
                        for w, k in (("no", "false"), ("yes", "true"))]
            elif kind == "choice":
                keys = list(crit)
                opts = [f"{k.replace('_', ' ')}: {v}" for k, v in crit.items()]
            else:  # score: an ordered list of level descriptions
                keys = [str(j) for j in range(len(crit))]
                opts = [f"{j}: {v}" for j, v in enumerate(crit)]
            if str(g["label"]) not in keys:
                continue
            rows.append(dict(uid=f"{split}/{r['id']}/{name}", label=keys.index(str(g["label"])),
                             evidence=clean(f"[{r['workflow'].replace('_', ' ')}] {r['state']}"),
                             question=clean(spec["instructions"]), options=[clean(o) for o in opts],
                             n_options=len(opts), kind=kind, qname=f"{r['workflow']}/{name}",
                             gold_probs=[float(g["probabilities"].get(k, 0.0)) for k in keys],
                             agree=float(agree.get(name, {}).get("argmax_agree", np.nan)), workflow=r["workflow"]))
    return rows


def majority_rate(rows):
    """Accuracy of always answering the most frequent label: the floor of every size curve."""
    labels = np.array([r["label"] for r in rows])
    return float(np.bincount(labels).max() / len(labels))


# ---------------------------------------------------------------------------------------------------------------
# Prompts

def render(task, ex, tokenizer=None, max_field_tokens=None, truncate_to=None):
    """Prompt text for one example.

    max_field_tokens: cap the task's long field (evidence or question) so every prompt fits the context window.
    truncate_to: E3 only. Keep just the first `truncate_to` tokens of that field (0 = remove it entirely).
    """
    spec = TASKS[task]
    field = spec["truncate_field"]
    vals = dict(evidence=ex.get("evidence", ""), question=ex.get("question", ""), subject=ex.get("subject", ""))
    for i, o in enumerate(ex.get("options", [])):
        vals[f"o{i}"] = o
    vals["options_block"] = "".join(f"{L}. {o}\n" for L, o in zip("ABCDEFGH", ex.get("options", [])))
    cap = truncate_to if truncate_to is not None else max_field_tokens
    if cap is not None and tokenizer is not None and vals[field]:
        ids = tokenizer(vals[field], add_special_tokens=False)["input_ids"]
        if len(ids) > cap:
            vals[field] = tokenizer.decode(ids[:cap]).strip()
    return spec["template"].format(**vals)


def few_shot_prefix(task, demos, tokenizer=None, max_field_tokens=None):
    """k worked examples (prompt + correct verbalizer), separated by blank lines, for the k-shot general curve."""
    spec = TASKS[task]
    parts = [render(task, ex, tokenizer, max_field_tokens) + spec["verbalizers"][ex["label"]] for ex in demos]
    return "\n\n".join(parts) + "\n\n"
