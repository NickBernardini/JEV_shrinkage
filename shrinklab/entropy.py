"""E10: Shannon entropy of the inputs, measured with language models.

For every test input we measure its code length under a language model q: the sum, over its tokens, of
-log2 q(token | everything before it). Averaged over the inputs of a task this is the cross-entropy of q on the
input distribution, which can never be below the Shannon entropy H(X) of that distribution (Gibbs' inequality): it is
an UPPER bound on H(X), and the more accurate the model, the tighter the bound.

What is counted. A prompt is the task's fixed template filled with the input's fields (review, article, passage,
question, options, ...). The template is the same for every input, so it carries no information. We count:
  * every token that overlaps a field's characters, predicted from everything before it (template included);
  * for each field, the first token after it that is not already counted (its "terminator"): it tells where the
    field ends. Without it the code would not be decodable (a string and its prefixes would all get codes) and the
    bound could fail. Template tokens between fields after the terminator are known once the field has ended.
Counting a few extra template characters (inside a token that straddles a field boundary) only lengthens the code,
so the bound stays valid. A '<|endoftext|>' token is put first, as the start of a new document. Tokenising a string
in one canonical way gives it less probability than the sum over all its tokenisations, which again only lengthens
the code.
"""

import math
import string

import numpy as np
import torch

from shrinklab import data
from shrinklab.models import _dtype, _forward

LN2 = math.log(2.0)


def fields_and_spans(task, ex, trunc_tok=None, max_field_tokens=None):
    """The rendered prompt (character for character the string data.render builds) and the character span of each
    field in it. Returns (text, spans), spans = [(field_name, start, end), ...] in order; empty fields are skipped."""
    spec = data.TASKS[task]
    field = spec["truncate_field"]
    vals = dict(evidence=ex.get("evidence", ""), question=ex.get("question", ""), subject=ex.get("subject", ""))
    for i, o in enumerate(ex.get("options", [])):
        vals[f"o{i}"] = o
    vals["options_block"] = "".join(f"{L}. {o}\n" for L, o in zip("ABCDEFGH", ex.get("options", [])))
    if max_field_tokens is not None and trunc_tok is not None and vals[field]:  # same rule as data.render
        ids = trunc_tok(vals[field], add_special_tokens=False)["input_ids"]
        if len(ids) > max_field_tokens:
            vals[field] = trunc_tok.decode(ids[:max_field_tokens]).strip()
    out, spans, pos = [], [], 0
    for literal, name, fmt, conv in string.Formatter().parse(spec["template"]):
        out.append(literal)
        pos += len(literal)
        if name is None:
            continue
        v = vals[name]
        if conv:
            v = {"r": repr, "s": str, "a": ascii}[conv](v)
        v = format(v, fmt) if fmt else str(v)
        if v:
            spans.append((name, pos, pos + len(v)))
        out.append(v)
        pos += len(v)
    return "".join(out), spans


def load_lm_exact(name, device):
    """The causal LM in fp32 (TF32 off on CUDA, see models._dtype) with plain ("eager") attention. On 2026-11-28 the
    default fused attention (sdpa) changed per-token bits by up to 0.011 when a text was padded inside a batch
    (Pythia-70M, CPU), and by 0.004 bits per text even unpadded; with eager attention padded and unpadded bits were
    identical on the Mac and within 2e-4 bits on the cluster's CPUs (float32 rounding)."""
    from transformers import AutoModelForCausalLM
    dt = _dtype(device)
    try:
        m = AutoModelForCausalLM.from_pretrained(name, dtype=dt, attn_implementation="eager")
    except TypeError:  # older transformers versions call it torch_dtype
        m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt, attn_implementation="eager")
    return m.to(device).eval()


def _batches(lengths, max_batch_tokens, max_batch=64):
    """Indices grouped into batches of similar length (longest first) with at most max_batch_tokens padded tokens."""
    order = np.argsort(lengths, kind="stable")[::-1]
    batch, width = [], 0
    for i in order:
        w = max(width, lengths[i])
        if batch and (w * (len(batch) + 1) > max_batch_tokens or len(batch) >= max_batch):
            yield batch
            batch, w = [], lengths[i]
        batch.append(int(i))
        width = w
    if batch:
        yield batch


@torch.no_grad()
def token_bits(model, tok, texts, device, max_batch_tokens=8192, start="eos"):
    """-log2 q(token | start + the previous tokens) for every token of every text.

    start="eos": '<|endoftext|>' is put first, as the start of a new document, so every token has a prediction.
    start="none": nothing is put first; the first token has no prediction (bits NaN). Every prompt begins with a
    template word, which is never counted, so the counted tokens are still predicted from the template.
    Returns one (ids, offsets, bits) per text: token ids, (start, end) character offsets into the text, and bits[j]
    for token j. Left padding with position ids from the attention mask (models._forward), so a padded batch gives
    the same numbers as one text at a time (tests/test_entropy.py checks this)."""
    if start not in ("eos", "none"):
        raise ValueError(start)
    bos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else bos
    n_pre = 1 if start == "eos" else 0
    encs = []
    for t in texts:
        e = tok(t, add_special_tokens=False, return_offsets_mapping=True)
        encs.append((np.asarray(e["input_ids"], dtype=np.int64), np.asarray(e["offset_mapping"], dtype=np.int64)))
    lengths = np.array([len(e[0]) + n_pre for e in encs])
    out = [None] * len(texts)
    for idx in _batches(lengths, max_batch_tokens):
        width = int(lengths[idx].max())
        ids = torch.full((len(idx), width), pad, dtype=torch.long)
        att = torch.zeros((len(idx), width), dtype=torch.long)
        for r, i in enumerate(idx):
            seq = torch.as_tensor(np.concatenate([[bos] * n_pre, encs[i][0]]).astype(np.int64))
            ids[r, width - len(seq):] = seq
            att[r, width - len(seq):] = 1
        ids, att = ids.to(device), att.to(device)
        logits = _forward(model, ids, att).logits[:, :-1, :].float()   # position k predicts token k + 1
        tgt = ids[:, 1:]
        lse = torch.logsumexp(logits, dim=-1)
        tl = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        bits = ((lse - tl) / LN2).double().cpu().numpy()
        for r, i in enumerate(idx):
            n = len(encs[i][0])
            if n_pre:
                b = bits[r, width - 1 - n:].copy()
            else:  # the first token has no prediction
                b = np.concatenate([[np.nan], bits[r, width - n:]])
            out[i] = (encs[i][0], encs[i][1], b)
        del logits, lse, tl
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
    return out


def content_code_length(offsets, bits, spans, main_field):
    """Code length of an input's fields, from per-token bits (see the module docstring for what is counted).

    Returns dict(bits, n_tokens, main_bits, main_ends): total bits and number of counted tokens, and for the main
    (long) field the bits of its tokens and the character position, within the field, where each token ends."""
    starts, ends = offsets[:, 0], offsets[:, 1]
    counted = np.zeros(len(bits), dtype=bool)
    main = np.zeros(len(bits), dtype=bool)
    main_span = None
    for name, s, e in spans:
        inside = (ends > s) & (starts < e)
        counted |= inside
        if name == main_field:
            main |= inside
            main_span = (s, e)
    for name, s, e in spans:  # terminators, after all fields are marked
        after = np.flatnonzero(starts >= e)
        if len(after) and not counted[after[0]]:
            counted[after[0]] = True
    if not np.isfinite(bits[counted]).all():
        raise ValueError("a counted token has no prediction (a field at the very start of the text?)")
    if main_span is None:
        me = np.zeros(0, dtype=np.int64)
    else:  # where each main-field token ends, in characters from the field's start (clipped to the field)
        me = np.clip(ends[main], main_span[0], main_span[1]) - main_span[0]
    return dict(bits=float(bits[counted].sum()), n_tokens=int(counted.sum()), main_bits=bits[main].copy(),
                main_ends=me.astype(np.int64))


def field_sizes(text, spans):
    """Characters and UTF-8 bytes of the fields (what the bits are per)."""
    chars = sum(e - s for _, s, e in spans)
    nbytes = sum(len(text[s:e].encode("utf-8")) for _, s, e in spans)
    return chars, nbytes
