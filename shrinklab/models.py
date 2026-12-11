"""Model utilities for the three families of E1.

  prompt   : the general model as released, prompted; its decision = the option whose verbalizer it finds most likely
  probe    : the same frozen model + a logistic regression on one layer's last-token hidden state
  finetune : the same backbone without its language-model head + a K-way linear head, all trained on labels

Everything uses left padding, so position -1 is always the last real token of the prompt.
"""

import math
import os
import time

import numpy as np
import torch
import torch.nn as nn


def pick_device(device="auto"):
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _dtype(device, dtype="auto"):
    """Inference precision. Default fp32 everywhere: on 2026-11-21 Pythia-70M in bf16 (CPU and Apple MPS alike)
    agreed with fp32 on the answer for 1 of 16 BoolQ items (log-probabilities off by up to 6.5), and fp16 on MPS on
    9 of 16; fp32 on MPS matched the CPU to 0.003. Use a lower precision only after checking it (scripts/check_precision.py).
    On CUDA, TF32 matrix multiplies (10-bit mantissa, like fp16) stay OFF unless SHRINK_TF32=1 is set after a check."""
    if device == "cuda":
        tf32 = os.environ.get("SHRINK_TF32", "0") == "1"
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
    if dtype != "auto":
        return getattr(torch, dtype)
    return torch.float32


def free_memory(device):
    """Return cached GPU memory after a model is deleted (on an 8 GB Mac the MPS cache otherwise grows across the
    models one script runs, and the system starts swapping)."""
    import gc
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def load_tokenizer(name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token if tok.eos_token is not None else tok.unk_token
    tok.padding_side = "left"
    return tok


def _from_pretrained(cls, name, dt):
    try:
        return cls.from_pretrained(name, dtype=dt)
    except TypeError:  # older transformers versions call it torch_dtype
        return cls.from_pretrained(name, torch_dtype=dt)


def load_causal_lm(name, device, dtype="auto"):
    from transformers import AutoModelForCausalLM
    return _from_pretrained(AutoModelForCausalLM, name, _dtype(device, dtype)).to(device).eval()


def count_params(model):
    """Parameter counts measured on the loaded model (shared/tied matrices are counted once)."""
    total = sum(p.numel() for p in model.parameters())
    inp = model.get_input_embeddings().weight
    out = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    tied = out is not None and out.weight.data_ptr() == inp.data_ptr()
    unemb = 0 if (out is None or tied) else out.weight.numel()
    return dict(params_total=int(total), params_input_embedding=int(inp.numel()), params_unembedding=int(unemb),
                tied=bool(tied), d_model=int(inp.shape[1]), params_backbone=int(total - unemb))


def _forward(model, input_ids, attention_mask, **kw):
    pos = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
    try:
        return model(input_ids=input_ids, attention_mask=attention_mask, position_ids=pos, **kw)
    except TypeError:
        kw.pop("logits_to_keep", None)  # older or different model classes: compute all logits instead
        try:
            return model(input_ids=input_ids, attention_mask=attention_mask, position_ids=pos, **kw)
        except TypeError:
            return model(input_ids=input_ids, attention_mask=attention_mask, **kw)


def _encode(tok, texts, device, max_length):
    # Pad to a multiple of 64 tokens on GPUs: far fewer distinct tensor shapes, so the allocator reuses its cached
    # blocks instead of growing (on the 8 GB Mac the cache otherwise reached 5-6 GB). Attention masks make the extra
    # padding invisible to the model. The tokenizer refuses a truncation length that is not a multiple of the padding
    # multiple (5-shot prompts: 640 + 5 x 200 = 1640), so then pad normally: truncation stays exactly at max_length.
    mult = 64 if device in ("mps", "cuda") and max_length and max_length % 64 == 0 else None
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length,
              add_special_tokens=False, pad_to_multiple_of=mult)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def _maybe_trim_cache(device, i, every=25):
    """Empty the MPS cache every `every` batches inside long loops (no effect elsewhere)."""
    if device == "mps" and i > 0 and i % every == 0 and hasattr(torch, "mps"):
        torch.mps.empty_cache()


# ---------------------------------------------------------------------------------------------------------------
# Family 1: prompted general model

@torch.no_grad()
def option_scores(model, tok, prompts, verbalizers, device, batch_size=8, max_length=1024):
    """log P(verbalizer | prompt) for every prompt and option -> array (n, K).

    Single-token verbalizers (the usual case) need one forward pass per prompt. Multi-token verbalizers are scored
    option by option as the sum of their token log-probabilities.
    """
    tok.padding_side = "left"
    ver = [tok(v, add_special_tokens=False)["input_ids"] for v in verbalizers]
    out = np.zeros((len(prompts), len(ver)))
    if all(len(v) == 1 for v in ver):
        idx = torch.tensor([v[0] for v in ver], device=device)
        for i in range(0, len(prompts), batch_size):
            ids, att = _encode(tok, prompts[i:i + batch_size], device, max_length)
            # logits_to_keep=1: only the last position's scores over the vocabulary are computed (the same numbers,
            # without a batch x length x vocabulary tensor: 0.4 GB per batch at 410M)
            logits = _forward(model, ids, att, logits_to_keep=1).logits[:, -1, :].float()
            out[i:i + len(ids)] = torch.log_softmax(logits, -1)[:, idx].cpu().numpy()
            _maybe_trim_cache(device, i // batch_size)
        return out
    for k, vid in enumerate(ver):
        m = len(vid)
        for i in range(0, len(prompts), batch_size):
            seqs = [tok(p, add_special_tokens=False)["input_ids"][-(max_length - m):] + vid
                    for p in prompts[i:i + batch_size]]
            width = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(seqs), width), dtype=torch.long)
            for r, s in enumerate(seqs):
                ids[r, width - len(s):] = torch.tensor(s)
                att[r, width - len(s):] = 1
            ids, att = ids.to(device), att.to(device)
            logp = torch.log_softmax(_forward(model, ids, att).logits.float(), -1)
            target = ids[:, width - m:]
            pred = logp[:, width - m - 1:width - 1, :]  # token t is predicted at position t - 1
            out[i:i + len(seqs), k] = pred.gather(-1, target.unsqueeze(-1)).squeeze(-1).sum(-1).cpu().numpy()
    return out


# ---------------------------------------------------------------------------------------------------------------
# Family 2: frozen features for linear probes

@torch.no_grad()
def last_token_features(model, tok, texts, device, layer_fracs=(0.25, 0.5, 0.75, 1.0), batch_size=8,
                        max_length=1024):
    """Last-token hidden state at several depths -> ({layer: array (n, d)}, n_layers).
    hidden_states[0] is the embedding output; hidden_states[L] is the final layer (after the final norm in HF)."""
    tok.padding_side = "left"
    feats, layers, n_layers = None, None, None
    for i in range(0, len(texts), batch_size):
        ids, att = _encode(tok, texts[i:i + batch_size], device, max_length)
        hs = _forward(model, ids, att, output_hidden_states=True, logits_to_keep=1).hidden_states
        if feats is None:
            n_layers = len(hs) - 1
            layers = sorted({max(1, round(f * n_layers)) for f in layer_fracs})
            feats = {l: [] for l in layers}
        for l in layers:
            feats[l].append(hs[l][:, -1, :].float().cpu().numpy())
        del hs
        _maybe_trim_cache(device, i // batch_size)
    return {l: np.concatenate(v) for l, v in feats.items()}, n_layers


def fit_probe(x_tr, y_tr, x_va, y_va, Cs=(0.01, 0.1, 1.0, 10.0)):
    """Standardise, then logistic regression with C picked on validation accuracy. Returns (model, scaler, C).

    On a cluster node the CPU thread pools (OpenBLAS, OpenMP) are capped at the CPUs Slurm gave the job: left at the
    node's 128 CPUs they fought over 8-16 and this fit ran about 100x slower than on the Mac (LAB_LOG 2026-11-21)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    n_cpu = os.environ.get("SLURM_CPUS_PER_TASK")
    with threadpool_limits(limits=int(n_cpu) if n_cpu else None):
        sc = StandardScaler().fit(x_tr)
        xtr, xva = sc.transform(x_tr), sc.transform(x_va)
        best = None
        for C in Cs:
            clf = LogisticRegression(C=C, max_iter=3000).fit(xtr, y_tr)
            acc = (clf.predict(xva) == np.asarray(y_va)).mean()
            if best is None or acc > best[0]:
                best = (acc, clf, C)
    return best[1], sc, best[2]


def prefix_params(counts, layer, n_layers, k):
    """Size of a decision model that keeps the embedding + the first `layer` blocks + a K-way head.
    Blocks are identical in size, so this is exact up to the final layer norm."""
    blocks = counts["params_total"] - counts["params_input_embedding"] - counts["params_unembedding"]
    return int(counts["params_input_embedding"] + blocks * layer / n_layers + k * counts["d_model"] + k)


# ---------------------------------------------------------------------------------------------------------------
# Family 3: fine-tuned decision model

class DecisionModel(nn.Module):
    """Pretrained backbone (no language-model head) + K-way linear head on the last token's final hidden state."""

    def __init__(self, backbone, d_model, k):
        super().__init__()
        self.backbone = backbone
        # PyTorch's default init (std 1/sqrt(3d), about the 0.02 that Hugging Face classification heads use). Zero
        # init was tried on 2026-11-21 (Pythia-70M, IMDB, 2,000 labels): about 3 points lower validation accuracy at
        # both learning rates (0.817 vs 0.850 at 1e-4; 0.747 vs 0.773 at 3e-4), so it was not adopted.
        self.head = nn.Linear(d_model, k)

    def forward(self, input_ids, attention_mask):
        h = _forward(self.backbone, input_ids, attention_mask).last_hidden_state
        return self.head(h[:, -1, :].float())


def build_decision_model(name, k, device, lora_r=0, grad_ckpt=False, dtype="auto"):
    """Backbone without LM head + K-way head, in fp32 by default (also with LoRA: a bf16 base corrupts Pythia's
    features, see _dtype). Adapters and head are always fp32."""
    from transformers import AutoModel
    dt = _dtype(device, dtype)  # fp32 unless asked otherwise (bf16 bases corrupt Pythia's features; see _dtype)
    backbone = _from_pretrained(AutoModel, name, dt)
    if grad_ckpt and hasattr(backbone, "gradient_checkpointing_enable"):
        try:
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            backbone.gradient_checkpointing_enable()
    if lora_r > 0:
        from peft import LoraConfig, get_peft_model  # optional dependency: pip install peft
        if hasattr(backbone, "enable_input_require_grads"):
            backbone.enable_input_require_grads()
        backbone = get_peft_model(backbone, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                                                       target_modules="all-linear"))
    d = backbone.get_input_embeddings().weight.shape[1]
    return DecisionModel(backbone, d, k).to(device)


@torch.no_grad()
def decision_features(net, tok, texts, device, batch_size=16, max_length=512):
    """The features the decision head reads: the last token's final hidden state of the (frozen) backbone."""
    net.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        ids, att = _encode(tok, texts[i:i + batch_size], device, max_length)
        out.append(_forward(net.backbone, ids, att).last_hidden_state[:, -1, :].float().cpu().numpy())
        _maybe_trim_cache(device, i // batch_size)
    return np.concatenate(out)


def init_head_from_probe(net, clf, scaler, k):
    """LP-FT (Kumar et al., ICLR 2022): start fine-tuning from the linear probe's solution, so the model begins at
    the probe's accuracy instead of at a random head (which distorts the pretrained features in the first steps).
    clf, scaler: sklearn LogisticRegression and StandardScaler fitted on decision_features (see fit_probe)."""
    coef = clf.coef_ / scaler.scale_[None, :]          # undo the standardisation: act on raw features
    inter = clf.intercept_ - coef @ scaler.mean_
    cls = clf.classes_.astype(int)
    W = np.zeros((k, coef.shape[1]))
    b = np.full(k, -10.0)                               # a class absent from the training sample: very unlikely
    if coef.shape[0] == 1:                              # binary: sklearn gives the log-odds of classes_[1]
        W[cls[1]], b[cls[1]] = coef[0] / 2, inter[0] / 2
        W[cls[0]], b[cls[0]] = -coef[0] / 2, -inter[0] / 2
    else:
        W[cls], b[cls] = coef, inter
    with torch.no_grad():
        net.head.weight.copy_(torch.tensor(W, dtype=net.head.weight.dtype))
        net.head.bias.copy_(torch.tensor(b, dtype=net.head.bias.dtype))


@torch.no_grad()
def predict_logits(model, tok, texts, device, batch_size=16, max_length=512):
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        ids, att = _encode(tok, texts[i:i + batch_size], device, max_length)
        with _autocast(device):
            out.append(model(ids, att).float().cpu().numpy())
        _maybe_trim_cache(device, i // batch_size)
    return np.concatenate(out)


def _autocast(device):
    """No mixed precision: bf16/fp16 compute corrupts Pythia's activations (see _dtype). On CUDA, fp32 matrix
    multiplies use TF32, which keeps most of the speed."""
    return torch.autocast("cpu", enabled=False)


def train_decision_model(model, tok, texts, labels, device, lr, epochs=1, batch_size=16, max_length=512,
                         weight_decay=0.01, warmup_frac=0.06, seed=0, log_every=50, log=print, n_opts=None):
    """AdamW, linear warm-up then linear decay, cross-entropy on the labels. Returns training minutes.
    n_opts (optional): valid options per example; logits of the other options are masked out of the loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y = torch.tensor(np.asarray(labels), dtype=torch.long)
    nopt = None if n_opts is None else torch.tensor(np.asarray(n_opts), dtype=torch.long)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    steps = epochs * math.ceil(len(texts) / batch_size)
    warm = max(1, int(warmup_frac * steps))

    def lr_factor(s):  # linear warm-up to lr, then linear decay to 0
        if s < warm:
            return (s + 1) / warm
        return max(0.0, (steps - s) / max(1, steps - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda") if (device == "cuda" and not torch.cuda.is_bf16_supported()) else None
    loss_fn = nn.CrossEntropyLoss()
    t0, step = time.time(), 0
    model.train()
    for ep in range(epochs):
        order = rng.permutation(len(texts))
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            ids, att = _encode(tok, [texts[j] for j in b], device, max_length)
            with _autocast(device):
                logits = model(ids, att)
                if nopt is not None:
                    k = torch.arange(logits.shape[1], device=device)
                    logits = logits.masked_fill(k[None, :] >= nopt[b].to(device)[:, None], -1e4)
                loss = loss_fn(logits, y[b].to(device))
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            sched.step()
            step += 1
            _maybe_trim_cache(device, step, every=50)
            if log_every and step % log_every == 0:
                log(f"    step {step}/{steps}  loss {loss.item():.4f}  lr {sched.get_last_lr()[0]:.2e}")
    return (time.time() - t0) / 60.0
