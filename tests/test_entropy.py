"""Tests for E10 (shrinklab/entropy.py). The span and code-length logic run anywhere; the tokenizer and model checks
need EleutherAI/pythia-70m in the Hugging Face cache and are skipped otherwise.
  python -m pytest tests/test_entropy.py -q      (or: python tests/test_entropy.py)"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shrinklab import data, entropy  # noqa: E402

EX = dict(uid="t/0", label=1, evidence="A joy to watch. The cast is great!", question="Is it good",
          subject="world history", options=["Rome", "Paris", "Berlin", "Madrid"])


def test_spans_match_render():
    for task in data.TASKS:
        ex = dict(EX, options=EX["options"] + (["Lisbon"] if task == "typed_all" else []))
        text, spans = entropy.fields_and_spans(task, ex)
        assert text == data.render(task, ex), task
        for name, s, e in spans:
            if name.startswith("o") and name[1:].isdigit():
                assert text[s:e] == ex["options"][int(name[1:])]
            elif name == "options_block":
                assert text[s:e].startswith("A. Rome\n")
            else:
                assert text[s:e] == ex[name], (task, name)


def test_code_length_counts_fields_and_terminators():
    # "Review: ab cd\nSentiment:" with tokens: "Review", ":", " ab", " cd", "\n", "Sent", "iment", ":"
    text = "Review: ab cd\nSentiment:"
    offs = np.array([[0, 6], [6, 7], [7, 10], [10, 13], [13, 14], [14, 18], [18, 23], [23, 24]])
    bits = np.arange(1.0, 9.0)
    spans = [("evidence", 8, 13)]
    r = entropy.content_code_length(offs, bits, spans, "evidence")
    # counted: " ab" (overlaps the field), " cd", and the terminator "\n" -> 3 + 4 + 5
    assert r["bits"] == 12.0 and r["n_tokens"] == 3
    assert list(r["main_bits"]) == [3.0, 4.0] and list(r["main_ends"]) == [2, 5]
    assert entropy.field_sizes(text, spans) == (5, 5)


def test_batches_cover_everything_once():
    lengths = np.array([5, 300, 20, 300, 7, 64, 1, 900])
    got = [i for b in entropy._batches(lengths, max_batch_tokens=1000) for i in b]
    assert sorted(got) == list(range(len(lengths)))
    for b in entropy._batches(lengths, max_batch_tokens=1000):
        assert len(b) == 1 or lengths[b].max() * len(b) <= 1000


def _pythia():
    try:
        from shrinklab import models
        tok = models.load_tokenizer("EleutherAI/pythia-70m")
        model = entropy.load_lm_exact("EleutherAI/pythia-70m", "cpu")
        return models, tok, model
    except Exception as exc:  # noqa: BLE001 - not cached here
        print("skipping model checks:", exc)
        return None


def test_model_bits_match_loss_and_batching():
    got = _pythia()
    if got is None:
        return
    models, tok, model = got
    import torch
    texts = ["Review: A joy to watch. The cast is great!\nSentiment (positive or negative):",
             "Article: Stocks fell on Monday as oil rose.\nTopic (World, Sports, Business or Science):",
             "Question: is the pacific ocean larger than the atlantic?\nAnswer (yes or no):",
             "x"]
    one = [entropy.token_bits(model, tok, [t], "cpu")[0] for t in texts]
    many = entropy.token_bits(model, tok, texts, "cpu", max_batch_tokens=4096)
    for (i1, o1, b1), (i2, o2, b2), t in zip(one, many, texts):
        assert (i1 == i2).all() and (o1 == o2).all()
        # padding changes nothing beyond float32 rounding (Mac: identical; cluster CPU: at most 2e-4 bits)
        assert np.max(np.abs(b1 - b2)) < 1e-3, np.max(np.abs(b1 - b2))
        ids = torch.tensor([[tok.eos_token_id] + list(i1)])
        with torch.no_grad():
            loss = model(input_ids=ids, labels=ids).loss.item()              # mean nats over tokens 1..n
        assert abs(b1.mean() * math.log(2) - loss) < 1e-4, (b1.mean() * math.log(2), loss)
        # offsets point into the text
        assert o1[:, 1].max() <= len(t)


def test_no_start_token():
    got = _pythia()
    if got is None:
        return
    models, tok, model = got
    texts = ["Review: A joy to watch. The cast is great!\nSentiment (positive or negative):",
             "Question: is the pacific ocean larger than the atlantic?\nAnswer (yes or no):"]
    one = [entropy.token_bits(model, tok, [t], "cpu", start="none")[0] for t in texts]
    many = entropy.token_bits(model, tok, texts, "cpu", start="none")
    with_eos = entropy.token_bits(model, tok, texts, "cpu")
    for (i1, o1, b1), (i2, o2, b2), (i3, o3, b3) in zip(one, many, with_eos):
        assert np.isnan(b1[0]) and np.isfinite(b1[1:]).all() and len(b1) == len(i1) == len(b3)
        assert np.nanmax(np.abs(b1 - b2)) < 1e-3
    text, spans = "Review: ab cd\nSentiment:", [("evidence", 8, 13)]
    offs = np.array([[0, 6], [6, 7], [7, 10], [10, 13], [13, 14]])
    r = entropy.content_code_length(offs, np.array([np.nan, 1.0, 2.0, 3.0, 4.0]), spans, "evidence")
    assert r["bits"] == 9.0
    try:
        entropy.content_code_length(offs, np.array([1.0, 1.0, np.nan, 3.0, 4.0]), spans, "evidence")
        raise AssertionError("a NaN in a counted token must raise")
    except ValueError:
        pass


def test_real_items_render_identically():
    got = _pythia()
    if got is None:
        return
    models, tok, _ = got
    for task in ("imdb", "boolq", "mmlu", "typed_all"):
        try:
            rows = data.load_task(task, "test", 5, 0)
        except Exception as exc:  # noqa: BLE001 - dataset not cached
            print("skipping", task, exc)
            continue
        for r in rows:
            text, spans = entropy.fields_and_spans(task, r, tok, 384)
            assert text == data.render(task, r, tok, 384)
            ids = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            assert len(ids["input_ids"]) == len(ids["offset_mapping"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
