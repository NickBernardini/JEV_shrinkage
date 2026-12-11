"""E11-E13 shared code: one pretrained checkpoint, two readouts, identical training (written 2026-11-29 night).

  LM  the whole causal language model, trained to WRITE the answer letter: cross-entropy over the whole vocabulary
      on the one token after the prompt (the language-modelling loss). Evaluated by ranking the allowed letters.
      Size = all parameters (a tied input/output table counted once).
  DM  the same backbone without the output layer + a 5-slot letter head (A-E) on a hidden state; letters a question
      lacks are masked out; the head starts from a linear probe on the frozen features (LP-FT, as E1); cross-entropy
      over the allowed letters. Size = backbone kept + head.

Every task is rendered as lettered options listed in the prompt (render_lettered), so one model can answer any task.
Variants (both sides unless noted):
  full       the whole model
  cut<l>     cut after l blocks: the first l blocks + the final norm (+ the ORIGINAL output layer for the LM), retrained
  pool_mean  mean of the final hidden states over the prompt's tokens instead of the last token (DM only)
  trim       input table trimmed to the tokens of the training prompts, every other token mapped to one shared
             unknown row (initialised as the mean of the dropped rows); for a tied model (Qwen2.5) the shared table
             shrinks for both uses; the answer letters are always kept
Recipe (both sides, identical): AdamW (weight decay 0.01), 6% linear warm-up then linear decay to 0, batch 16, clip
1.0, fp32 with TF32 off (models._dtype), prompts cut to 640 tokens from the LEFT (the long field to 384 tokens, as
E1), the same seed and therefore the same item order. Runs resume from a checkpoint after preemption.
"""
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from shrinklab import data, entropy, metrics, models, runner  # noqa: E402

LETTERS = "ABCDE"
K = 5
TASKS8 = ["imdb", "ag_news", "boolq", "boolq_closed", "anli", "mmlu", "typed_noul", "typed_all"]
# Twins share their questions (and labels): holding one out holds out both.
FAMILY = {"imdb": "imdb", "ag_news": "ag_news", "boolq": "boolq", "boolq_closed": "boolq", "anli": "anli",
          "mmlu": "mmlu", "typed_noul": "typed", "typed_all": "typed"}
N = dict(train=5000, val=1000, test=2000)
SEED, MAX_FIELD, MAX_LEN, BATCH, EPOCHS = 0, 384, 640, 16, 3
# Width-scaled grid of E1 (config.json) plus one value twice its largest (E9's LM grid); the SAME grid for LM and DM.
GRID = {"below_600M": [2.1e-6, 4.1e-6, 8.2e-6, 1.64e-5], "above_600M": [1.0e-6, 2.1e-6, 4.1e-6, 8.2e-6]}
NOMINAL = {"EleutherAI/pythia-410m": 4.05e8, "EleutherAI/pythia-1.4b": 1.41e9, "Qwen/Qwen2.5-0.5B": 4.94e8,
           "Qwen/Qwen2.5-1.5B": 1.54e9, "EleutherAI/pythia-70m": 7.0e7, "EleutherAI/pythia-160m": 1.62e8}
POOL = Path(os.environ.get("E11_MODELS", str(Path.home() / "orcd" / "pool" / "ckpt" / "e11")))

LETTERED = {  # (header, fixed options or None = the item's own options)
    "imdb": ("Review: {evidence}\nQuestion: What is the sentiment of the review?\n", ["negative", "positive"]),
    "ag_news": ("Article: {evidence}\nQuestion: What is the topic of the article?\n",
                ["World", "Sports", "Business", "Science and technology"]),
    "boolq": ("Passage: {evidence}\nQuestion: {question}?\n", ["no", "yes"]),
    "boolq_closed": ("Question: {question}?\n", ["no", "yes"]),
    "anli": ("Premise: {evidence}\nHypothesis: {question}\n"
             "Question: Given the premise, is the hypothesis true, false or neither?\n", ["true", "neither", "false"]),
    "mmlu": ("The following is a multiple choice question about {subject}.\n\n{question}\n", None),
    "typed_noul": ("Case: {evidence}\nStatement: {question}\nQuestion: Is the statement true?\n", ["no", "yes"]),
    "typed_all": ("Case: {evidence}\nQuestion: {question}\n", None),
}


# SIGTERM (Slurm preemption, or our own requeue a few minutes before the 1 h limit): inside the training loop, finish
# the step, save a checkpoint and exit; anywhere else, exit at once (finished steps are in records.jsonl).
_STOP = {"flag": False, "in_train": False}


def _on_term(signum, frame):
    if _STOP["in_train"]:
        _STOP["flag"] = True
    else:
        raise SystemExit(143)


signal.signal(signal.SIGTERM, _on_term)


def grid_for(name, n_params=None):
    n = NOMINAL.get(name, n_params or 0)
    return GRID["below_600M" if n < 6e8 else "above_600M"]


def safe(name):
    return runner.safe(name)


# ---------------------------------------------------------------------------------------------------------------
# Data in the lettered format

def render_lettered(task, ex, tok=None, max_field_tokens=MAX_FIELD):
    header, opts = LETTERED[task]
    opts = opts if opts is not None else ex["options"]
    field = data.TASKS[task]["truncate_field"]
    vals = dict(evidence=ex.get("evidence", ""), question=ex.get("question", ""), subject=ex.get("subject", ""))
    if tok is not None and max_field_tokens and vals[field]:  # same rule as data.render
        ids = tok(vals[field], add_special_tokens=False)["input_ids"]
        if len(ids) > max_field_tokens:
            vals[field] = tok.decode(ids[:max_field_tokens]).strip()
    return header.format(**vals) + "".join(f"{L}. {o}\n" for L, o in zip(LETTERS, opts)) + "Answer:"


def n_options(task, ex):
    fixed = LETTERED[task][1]
    return len(fixed) if fixed is not None else int(ex.get("n_options", len(ex["options"])))


def soft_target(task, ex):
    """Teacher's averaged probabilities over the options (typed-decisions only), else None."""
    if task == "typed_all":
        q = np.asarray(ex["gold_probs"], float)
    elif task == "typed_noul":
        q = np.array([1.0 - ex["gold_p"], ex["gold_p"]])
    else:
        return None
    out = np.zeros(K)
    out[: len(q)] = q
    s = out.sum()
    if not np.isfinite(s) or s <= 0:
        out[:] = 0.0
        out[int(ex["label"])] = 1.0
        return out
    return out / s


_ROWS = {}


def rows(task, split, n=None):
    key = (task, split, n)
    if key not in _ROWS:
        _ROWS[key] = data.load_task(task, split, n if n is not None else N[split], SEED)
    return _ROWS[key]


def items(task, split, tok, n=None):
    """Lettered prompts and labels of one task and split (E1's fixed-seed items)."""
    rs = rows(task, split, n)
    soft = [soft_target(task, r) for r in rs]
    hard = np.eye(K)
    return dict(task=task, split=split, X=[render_lettered(task, r, tok) for r in rs],
                y=np.array([int(r["label"]) for r in rs], dtype=int),
                nopt=np.array([n_options(task, r) for r in rs], dtype=int),
                uid=np.array([str(r["uid"]) for r in rs]),
                soft=np.stack([s if s is not None else hard[int(r["label"])] for s, r in zip(soft, rs)]),
                has_soft=np.array([s is not None for s in soft]),
                workflow=np.array([str(r.get("workflow", "")) for r in rs]),
                tasks=np.array([task] * len(rs)))


def concat(parts):
    if len(parts) == 1:
        return parts[0]
    out = dict(task="+".join(p["task"] for p in parts), split=parts[0]["split"],
               X=[x for p in parts for x in p["X"]])
    for k in ("y", "nopt", "uid", "soft", "has_soft", "workflow", "tasks"):
        out[k] = np.concatenate([p[k] for p in parts])
    return out


def subset(d, mask):
    out = dict(task=d["task"], split=d["split"], X=[x for x, m in zip(d["X"], mask) if m])
    for k in ("y", "nopt", "uid", "soft", "has_soft", "workflow", "tasks"):
        out[k] = d[k][mask]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Models

def load_tok(name):
    tok = models.load_tokenizer(name)  # pad = eos, left padding (E1)
    tok.truncation_side = "left"       # a prompt over 640 tokens loses its start, never its options or "Answer:"
    return tok


def letter_ids(tok):
    ids = [tok(" " + L, add_special_tokens=False)["input_ids"] for L in LETTERS]
    if not all(len(i) == 1 for i in ids):
        raise ValueError(f"answer letters are not single tokens: {ids}")
    return [i[0] for i in ids]


def load_lm(name, device, attn=None):
    from transformers import AutoModelForCausalLM
    kw = dict(dtype=models._dtype(device))  # fp32; sets TF32 off on CUDA unless SHRINK_TF32=1
    if attn:
        kw["attn_implementation"] = attn
    try:
        lm = AutoModelForCausalLM.from_pretrained(name, **kw)
    except TypeError:
        kw["torch_dtype"] = kw.pop("dtype")
        lm = AutoModelForCausalLM.from_pretrained(name, **kw)
    lm.config.use_cache = False
    return lm.to(device)


def n_blocks_of(lm):
    return len(lm.base_model.layers)


def final_norm_name(bb):
    return "norm" if hasattr(bb, "norm") else "final_layer_norm"


def cut_blocks(lm, l):
    """Keep the first l blocks (the final norm and, for the LM, the output layer stay)."""
    bb = lm.base_model
    if l is None or l >= len(bb.layers):
        return
    bb.layers = nn.ModuleList(list(bb.layers)[:l])
    cfg = lm.config
    cfg.num_hidden_layers = l
    if getattr(cfg, "layer_types", None) is not None:
        cfg.layer_types = list(cfg.layer_types)[:l]


def is_tied(lm):
    out = lm.get_output_embeddings()
    return out is not None and out.weight.data_ptr() == lm.get_input_embeddings().weight.data_ptr()


def trim_table(lm, keep_ids, tied):
    """Input table reduced to keep_ids + one unknown row (mean of the dropped rows). Returns the id map (old -> new)."""
    emb = lm.get_input_embeddings()
    w = emb.weight.data
    V, d = w.shape
    keep = np.unique(np.asarray(keep_ids, dtype=np.int64))
    keep = keep[(keep >= 0) & (keep < V)]
    n = len(keep)
    kt = torch.as_tensor(keep, device=w.device)
    remap = torch.full((V,), n, dtype=torch.long, device=w.device)
    remap[kt] = torch.arange(n, device=w.device)
    drop = torch.ones(V, dtype=torch.bool, device=w.device)
    drop[kt] = False
    unk = w[drop].mean(0) if bool(drop.any()) else w.mean(0)
    new = nn.Embedding(n + 1, d).to(device=w.device, dtype=w.dtype)
    with torch.no_grad():
        new.weight.copy_(torch.cat([w[kt], unk[None]], 0))
    lm.set_input_embeddings(new)
    if tied:  # the shared table shrinks for both uses
        out = nn.Linear(d, n + 1, bias=False).to(device=w.device, dtype=w.dtype)
        out.weight = new.weight
        lm.set_output_embeddings(out)
        lm.config.vocab_size = n + 1
    return remap


def _ids(remap, ids):
    return remap[ids] if remap is not None and remap.numel() else ids


class DM(nn.Module):
    """Backbone (no output layer) + 5-slot letter head on the last token's (or the mean) final hidden state."""

    def __init__(self, backbone, d, pool="last", remap=None):
        super().__init__()
        self.backbone, self.pool = backbone, pool
        self.head = nn.Linear(d, K)
        self.register_buffer("remap", remap if remap is not None else torch.zeros(0, dtype=torch.long))

    def features(self, ids, att):
        h = models._forward(self.backbone, _ids(self.remap, ids), att).last_hidden_state
        if self.pool == "last":
            return h[:, -1, :].float()  # left padding: the last position is the prompt's last token
        m = att.unsqueeze(-1).to(h.dtype)
        return ((h * m).sum(1) / m.sum(1).clamp(min=1.0)).float()

    def scores(self, ids, att):
        return self.head(self.features(ids, att))


class LMR(nn.Module):
    """The whole language model; scores = log P(letter | prompt) over the whole (output) vocabulary."""

    def __init__(self, lm, letters_out, remap=None):
        super().__init__()
        self.lm = lm
        self.register_buffer("letters", torch.as_tensor(letters_out, dtype=torch.long))
        self.register_buffer("remap", remap if remap is not None else torch.zeros(0, dtype=torch.long))

    def scores(self, ids, att):
        out = models._forward(self.lm, _ids(self.remap, ids), att, logits_to_keep=1)
        return torch.log_softmax(out.logits[:, -1, :].float(), -1)[:, self.letters]


def keep_ids_from(tok, texts, extra=()):
    enc = tok(list(texts), add_special_tokens=False, truncation=True, max_length=MAX_LEN)["input_ids"]
    s = set(extra)
    for e in enc:
        s.update(e)
    return np.array(sorted(s), dtype=np.int64)


def build(name, side, variant, device, keep_ids=None, attn=None, grad_ckpt=False):
    """(net, tokenizer, info) for one side and variant. variant: dict(cut=int|None, pool='last'|'mean', trim=bool)."""
    tok = load_tok(name)
    letters = letter_ids(tok)
    lm = load_lm(name, device, attn)
    tied = is_tied(lm)
    L = n_blocks_of(lm)
    cut = variant.get("cut")
    cut_blocks(lm, cut)
    remap = None
    if variant.get("trim"):
        if keep_ids is None:
            raise ValueError("trim needs keep_ids")
        extra = list(letters) + [tok.eos_token_id, tok.pad_token_id]
        remap = trim_table(lm, np.union1d(keep_ids, extra), tied)
    if grad_ckpt:
        try:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            lm.gradient_checkpointing_enable()
    if side == "lm":
        letters_out = letters
        if remap is not None and tied:  # the output table is the trimmed table
            letters_out = remap[torch.as_tensor(letters, device=remap.device)].tolist()
        net = LMR(lm, letters_out, remap)
        size = models.count_params(lm)["params_total"]
    else:
        d = lm.get_input_embeddings().weight.shape[1]
        net = DM(lm.base_model, d, variant.get("pool", "last"), remap)
        del lm  # the output layer goes (for a tied model it is the input table, which the backbone keeps)
        size = sum(p.numel() for p in net.parameters())
    net.to(device)
    return net, tok, dict(size=int(size), n_blocks_full=L, n_blocks=cut if cut and cut < L else L, tied=bool(tied),
                          n_kept=None if remap is None else int(remap.max().item()))


# ---------------------------------------------------------------------------------------------------------------
# Training (identical for LM and DM) and prediction

def batch_loss(side, s, y, nopt, soft=None):
    """LM: -log P(letter) over the whole vocabulary (s already holds those log-probabilities).
    DM: cross-entropy over the allowed letters (the others masked out)."""
    if side == "dm":
        k = torch.arange(s.shape[1], device=s.device)
        lp = torch.log_softmax(s.masked_fill(k[None, :] >= nopt[:, None], -1e4), -1)
    else:
        lp = s
    if soft is None:
        return -lp.gather(1, y[:, None]).squeeze(1).mean()
    return -(soft * torch.where(soft > 0, lp, torch.zeros_like(lp))).sum(1).mean()


def batch_order(n, epochs, seed, lengths=None, bucket=50, bs=BATCH):
    """Item order per epoch. Default: a random permutation per epoch (E1's recipe). With lengths: random pools of
    `bucket` batches, sorted by length inside the pool and cut into batches, batches shuffled (less padding when
    tasks of very different lengths are mixed; same data per epoch)."""
    rng = np.random.default_rng(seed)
    orders = []
    for _ in range(epochs):
        perm = rng.permutation(n)
        if lengths is None:
            orders.append(perm)
            continue
        batches = []
        for i in range(0, n, bucket * bs):
            pool = perm[i:i + bucket * bs]
            pool = pool[np.argsort(np.asarray(lengths)[pool], kind="stable")]
            batches += [pool[j:j + bs] for j in range(0, len(pool), bs)]
        batches = [batches[j] for j in rng.permutation(len(batches))]
        orders.append(np.concatenate(batches))
    return orders


def train(net, side, tok, d, lr, device, epochs=EPOCHS, bs=BATCH, seed=SEED, soft=False, ckpt=None,
          ckpt_minutes=10.0, bucket=False, log=print):
    """Train net on items d (dict from items/concat). Resumes from ckpt if it exists; deletes it at the end.
    Returns (minutes, steps)."""
    n = len(d["X"])
    spe = math.ceil(n / bs)
    total = epochs * spe
    warm = max(1, int(0.06 * total))
    lengths = np.array([len(x) for x in d["X"]]) if bucket else None
    orders = batch_order(n, epochs, seed, lengths, bs=bs)
    torch.manual_seed(seed)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    def lr_factor(s):  # linear warm-up to lr, then linear decay to 0 (E1)
        if s < warm:
            return (s + 1) / warm
        return max(0.0, (total - s) / max(1, total - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    step = 0
    if ckpt is not None and Path(ckpt).exists():
        st = torch.load(ckpt, map_location=device, weights_only=False)
        net.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step = int(st["step"])
        log(f"    resumed from {ckpt} at step {step}/{total}")
        del st
    y = torch.as_tensor(d["y"], dtype=torch.long)
    nopt = torch.as_tensor(d["nopt"], dtype=torch.long)
    sft = torch.as_tensor(d["soft"], dtype=torch.float32) if soft else None
    net.train()
    t0 = last = time.time()
    run_loss = []

    def save_ckpt():
        tmp = str(ckpt) + ".tmp"
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step), tmp)
        os.replace(tmp, ckpt)

    _STOP["in_train"] = True
    while step < total:
        if _STOP["flag"]:
            if ckpt is not None:
                save_ckpt()
                log(f"    stop signal: checkpoint at step {step}, exiting")
            raise SystemExit(143)
        ep, i = divmod(step, spe)
        b = orders[ep][i * bs:(i + 1) * bs]
        ids, att = models._encode(tok, [d["X"][j] for j in b], device, MAX_LEN)
        s = net.scores(ids, att)
        loss = batch_loss(side, s, y[b].to(device), nopt[b].to(device), None if sft is None else sft[b].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        run_loss.append(float(loss.detach()))
        if step % 100 == 0 or step == total:
            log(f"    step {step}/{total} loss {np.mean(run_loss):.4f} lr {sched.get_last_lr()[0]:.2e} "
                f"[{(time.time() - t0) / 60:.1f} min]")
            run_loss = []
        if ckpt is not None and step < total and time.time() - last > ckpt_minutes * 60:
            save_ckpt()
            last = time.time()
            log(f"    checkpoint at step {step}")
    _STOP["in_train"] = False
    if ckpt is not None and Path(ckpt).exists():
        Path(ckpt).unlink()
    net.eval()
    return (time.time() - t0) / 60.0, total


@torch.no_grad()
def predict(net, tok, X, device, bs=32, what="scores", max_length=MAX_LEN):
    """(n, K) scores (DM: logits; LM: log P(letter) over the vocabulary), or the head's features with what='features'.
    Items are run longest first in batches of similar length; the output is in the input order."""
    was = net.training
    net.eval()
    order = np.argsort([-len(x) for x in X], kind="stable")
    out = None
    for i in range(0, len(X), bs):
        b = order[i:i + bs]
        ids, att = models._encode(tok, [X[j] for j in b], device, max_length)
        z = net.features(ids, att) if what == "features" else net.scores(ids, att)
        z = z.float().cpu().numpy()
        if out is None:
            out = np.zeros((len(X), z.shape[1]), dtype=np.float32)
        out[b] = z
    if was:
        net.train()
    return out


def masked_probs(scores, nopt):
    return metrics.softmax(scores, nopt)


def accuracy(scores, d):
    return float((masked_probs(scores, d["nopt"]).argmax(1) == d["y"]).mean())


def lp_init(net, tok, tr, va, device, log=print, Cs=(0.01,)):
    """LP-FT: fit a logistic-regression probe on the frozen features (C on validation accuracy over the allowed
    letters) and copy it into the 5-slot head. Returns dict(C, val_acc) and the head's (W, b).

    Each feature is centred and divided by its spread, with the spread FLOORED at the median spread over features
    (fix of 2026-11-30 00:10). Plain per-feature standardisation (E1's) gave Qwen2.5's near-constant 'massive
    activation' dimension (490) raw head weights up to 295 against < 8 elsewhere; fine-tuning then moved that
    dimension slightly and the logits exploded (training loss 20 at the start of the cut-at-12 DM, which ended below
    its own probe). With the floor, a dimension with almost no spread cannot get a huge raw weight.

    The probe's regularisation is FIXED at C = 0.01 (fix of 2026-11-30 00:55; E1 chose C on validation accuracy from
    0.01-10). Whenever validation picked C >= 1 (typed_all; every cut model of Qwen2.5), the head started with large
    weights and the DM's training loss exploded in the first hundred steps (6-20 nats) and recovered only late,
    while with C = 0.01 (IMDB, BoolQ, MMLU) it fell smoothly from the probe's level; the LM never showed it."""
    from shrinklab.gpu_probe import TorchLR
    ftr = predict(net, tok, tr["X"], device, what="features").astype(np.float64)
    fva = predict(net, tok, va["X"], device, what="features").astype(np.float64)
    mu, sd = ftr.mean(0), ftr.std(0)
    sd = np.maximum(sd, max(float(np.median(sd)), 1e-8))
    xtr, xva = ((ftr - mu) / sd).astype(np.float32), ((fva - mu) / sd).astype(np.float32)
    best = None
    for C in Cs:
        clf = TorchLR(C=C, device=device if device == "cuda" else "cpu").fit(xtr, tr["y"])
        p = np.zeros((len(xva), K))
        p[:, clf.classes_.astype(int)] = clf.predict_proba(xva)
        p[np.arange(K)[None, :] >= va["nopt"][:, None]] = 0.0
        acc = float((p.argmax(1) == va["y"]).mean())
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    acc, C, clf = best
    W, b = np.zeros((K, ftr.shape[1])), np.full(K, -10.0)  # a letter never seen in training: very unlikely
    cls = clf.classes_.astype(int)
    if clf.W is None:
        b[cls[0]] = 0.0
    else:
        Wc = clf.W.double().cpu().numpy() / sd[:, None]   # act on raw features
        bc = clf.b.double().cpu().numpy() - (clf.W.double().cpu().numpy() * (mu / sd)[:, None]).sum(0)
        if Wc.shape[1] == 1:  # binary: the log-odds of classes_[1]
            W[cls[1]], b[cls[1]] = Wc[:, 0] / 2, bc[0] / 2
            W[cls[0]], b[cls[0]] = -Wc[:, 0] / 2, -bc[0] / 2
        else:
            W[cls], b[cls] = Wc.T, bc
    set_head(net, W, b)
    log(f"    probe init: C={C}, validation accuracy {acc:.3f}")
    return dict(probe_C=C, probe_val_acc=acc), (W, b)


def set_head(net, W, b):
    with torch.no_grad():
        net.head.weight.copy_(torch.as_tensor(W, dtype=net.head.weight.dtype))
        net.head.bias.copy_(torch.as_tensor(b, dtype=net.head.bias.dtype))


def save_state(net, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    torch.save(net.state_dict(), tmp)
    os.replace(tmp, path)


def free(device):
    models.free_memory(device)


class Records:
    """records.jsonl in a results folder: one line per finished step, read back to resume."""

    def __init__(self, folder):
        self.path = Path(folder) / "records.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def all(self):
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]

    def find(self, **match):
        return [r for r in self.all() if all(r.get(k) == v for k, v in match.items())]

    def add(self, row):
        row = dict(row, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(self.path, "a") as f:
            f.write(json.dumps(_jsonable(row)) + "\n")
            f.flush()
            os.fsync(f.fileno())


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def save_preds(path, d, scores, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, uids=d["uid"], labels=d["y"], n_opts=d["nopt"], tasks=d["tasks"],
                        workflow=d["workflow"], logits=scores, probs=masked_probs(scores, d["nopt"]), **extra)


def score_summary(scores, d):
    p = masked_probs(scores, d["nopt"])
    return metrics.summarize(p, d["y"])


# ---------------------------------------------------------------------------------------------------------------
# E13 item 3: input bits (E10's code length of the inputs' own text) under a model's language view

BITS_N = 200
LN2 = math.log(2.0)
_STRINGS = {}


def bits_inputs(tasks=tuple(TASKS8), n=BITS_N):
    """E10's strings (E1's prompts, long field cut with the Pythia tokenizer) for a fixed subsample of n test inputs
    per task (the same inputs for every model). {task: (uids, [(text, spans), ...])}"""
    key = (tuple(tasks), n)
    if key not in _STRINGS:
        tok = models.load_tokenizer("EleutherAI/pythia-70m")
        out = {}
        for t in tasks:
            rs = rows(t, "test")
            idx = np.sort(np.random.default_rng(1).choice(len(rs), size=min(n, len(rs)), replace=False))
            out[t] = (np.array([str(rs[i]["uid"]) for i in idx]),
                      [entropy.fields_and_spans(t, rs[i], tok, MAX_FIELD) for i in idx])
        _STRINGS[key] = out
    return _STRINGS[key]


@torch.no_grad()
def token_bits_view(model, tok, texts, device, start="eos", remap=None, out_map=None, n_unk=1,
                    max_batch_tokens=8192):
    """shrinklab.entropy.token_bits for a model whose input table may be trimmed (remap: original id -> row) and whose
    output table may be that same trimmed table (out_map; a token outside it costs -log2 P(unknown row) + log2 n_unk,
    a valid code that names the unknown token uniformly among the n_unk dropped ones)."""
    bos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else bos
    n_pre = 1 if start == "eos" else 0
    encs = []
    for t in texts:
        e = tok(t, add_special_tokens=False, return_offsets_mapping=True)
        encs.append((np.asarray(e["input_ids"], dtype=np.int64), np.asarray(e["offset_mapping"], dtype=np.int64)))
    lengths = np.array([len(e[0]) + n_pre for e in encs])
    out = [None] * len(texts)
    unk_row = None if out_map is None else int(out_map.max().item())
    for idx in entropy._batches(lengths, max_batch_tokens):
        width = int(lengths[idx].max())
        ids = torch.full((len(idx), width), pad, dtype=torch.long)
        att = torch.zeros((len(idx), width), dtype=torch.long)
        for r, i in enumerate(idx):
            seq = torch.as_tensor(np.concatenate([[bos] * n_pre, encs[i][0]]).astype(np.int64))
            ids[r, width - len(seq):] = seq
            att[r, width - len(seq):] = 1
        ids, att = ids.to(device), att.to(device)
        logits = models._forward(model, _ids(remap, ids), att).logits[:, :-1, :].float()
        tgt = ids[:, 1:]
        if out_map is not None:
            tgt = out_map[tgt]
        lse = torch.logsumexp(logits, dim=-1)
        tl = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        bits = (lse - tl) / LN2
        if out_map is not None:
            bits = bits + (tgt == unk_row).float() * math.log2(max(1, n_unk))
        bits = bits.double().cpu().numpy()
        for r, i in enumerate(idx):
            n = len(encs[i][0])
            b = bits[r, width - 1 - n:].copy() if n_pre else np.concatenate([[np.nan], bits[r, width - n:]])
            out[i] = (encs[i][0], encs[i][1], b)
        del logits, lse, tl
    return out


def measure_bits(model, tok, device, remap=None, out_map=None, n_unk=1, tasks=tuple(TASKS8), n=BITS_N,
                 max_batch_tokens=8192):
    """Code length of the inputs' own text, per task and start convention -> (rows, {(task, start): bits array})."""
    model.eval()
    res, arrs = [], {}
    for t, (uids, rend) in bits_inputs(tasks, n).items():
        main = data.TASKS[t]["truncate_field"]
        chars = np.array([entropy.field_sizes(text, spans)[0] for text, spans in rend])
        for start in ("eos", "none"):
            tb = token_bits_view(model, tok, [r[0] for r in rend], device, start, remap, out_map, n_unk,
                                 max_batch_tokens)
            tot = np.array([entropy.content_code_length(o, b, sp, main)["bits"] for (_, o, b), (_, sp) in zip(tb, rend)])
            arrs[(t, start)] = tot
            res.append(dict(task=t, start=start, n=len(tot), bits_per_input=float(tot.mean()),
                            bits_per_char=float(tot.sum() / chars.sum())))
    return res, arrs


def lm_view(name, side, variant, state_path, device):
    """A causal LM whose input bits measure how much language the trained model keeps: the trained LM itself; for a
    DM, its trained backbone with the PRETRAINED final norm and output layer re-attached (tied tables untied: the
    output keeps the pretrained table). Returns (model, tok, remap, out_map, n_unk)."""
    st = torch.load(state_path, map_location=device, weights_only=False)
    keep = None
    if variant.get("trim"):
        r = st["remap"].cpu().numpy()
        keep = np.flatnonzero(r < r.max())
    net, tok, info = build(name, side, variant, device, keep_ids=keep, attn="eager")
    net.load_state_dict(st)
    del st
    remap = net.remap if net.remap.numel() else None
    if side == "lm":
        out_map = remap if (remap is not None and info["tied"]) else None
        V = len(remap) if remap is not None else 1
        n_unk = int((remap == remap.max()).sum().item()) if out_map is not None else 1
        return net.lm.eval(), tok, remap, out_map, n_unk
    lm = load_lm(name, device, attn="eager")
    if is_tied(lm):
        V, dd = lm.get_input_embeddings().weight.shape
        out = nn.Linear(dd, V, bias=False).to(device)
        with torch.no_grad():
            out.weight.copy_(lm.get_input_embeddings().weight)
        lm.set_output_embeddings(out)
        lm.config.tie_word_embeddings = False
    cut_blocks(lm, variant.get("cut"))
    if remap is not None:
        lm.set_input_embeddings(nn.Embedding(*net.backbone.get_input_embeddings().weight.shape).to(device))
    fn = final_norm_name(net.backbone) + "."
    sd = {k: v for k, v in net.backbone.state_dict().items() if not k.startswith(fn)}
    missing, unexpected = lm.base_model.load_state_dict(sd, strict=False)
    bad = [m for m in missing if not m.startswith(fn)]
    if bad or unexpected:
        raise RuntimeError(f"lm_view: missing {bad[:5]}, unexpected {list(unexpected)[:5]}")
    del net
    return lm.eval(), tok, remap, None, 1


def bits_record(folder, tag, rows_, arrs, meta):
    folder = Path(folder) / "bits"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{tag}.json").write_text(json.dumps(_jsonable(dict(meta, rows=rows_)), indent=1))
    np.savez_compressed(folder / f"{tag}.npz", **{f"{t}__{s}": v for (t, s), v in arrs.items()})
