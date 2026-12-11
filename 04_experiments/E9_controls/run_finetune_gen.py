"""E9 control 1, generative fine-tuning: does the decision model's advantage come from training on the task or from
replacing the word-output layer by a K-way layer?

The language model is kept whole (word-output layer included, so it can still write free text) and fine-tuned on
E1's training items with E1's recipe (3 epochs, AdamW, linear warm-up and decay, batch 16, gradient clipping 1.0,
fp32): it learns to write the correct answer word after the prompt (cross-entropy over the whole vocabulary on that
one token). It is evaluated exactly like prompting: the allowed answer word with the highest probability.
Learning rates: E1's decision-model grid for the size plus one value twice its largest, chosen on validation.

Example:  python 04_experiments/E9_controls/run_finetune_gen.py --task imdb --ladder pythia --results <folder>
Writes <results>/preds/finetune_gen/<task>/<model>.npz (probs; logits = log P(answer word | prompt) over the whole
vocabulary, as E1's prompted models) and appends to <results>/finetune_gen_summary.csv (selected learning rate) and
<results>/finetune_gen_lr_search_summary.csv (every learning rate tried).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E1 = ROOT / "04_experiments" / "E1_student_ladder"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(E1))
from shrinklab import data, metrics, models, params, runner  # noqa: E402
from run_finetune import lr_grid  # noqa: E402


class AnswerWordLM(nn.Module):
    """The whole causal language model; forward gives log-probabilities over the vocabulary for the next token."""

    def __init__(self, lm):
        super().__init__()
        self.lm = lm

    def forward(self, input_ids, attention_mask):
        logits = models._forward(self.lm, input_ids, attention_mask, logits_to_keep=1).logits[:, -1, :].float()
        return torch.log_softmax(logits, -1)


def answer_token_ids(tok, verbalizers):
    ids = [tok(v, add_special_tokens=False)["input_ids"] for v in verbalizers]
    if not all(len(i) == 1 for i in ids):
        raise ValueError(f"multi-token answer words {verbalizers} -> {ids}: not supported by this control")
    return [i[0] for i in ids]


@torch.no_grad()
def answer_scores(net, tok, texts, ver, device, batch_size, max_length):
    """log P(answer word | prompt) over the whole vocabulary, for every text and answer word -> (n, K)."""
    net.eval()
    idx = torch.tensor(ver, device=device)
    out = []
    for i in range(0, len(texts), batch_size):
        ids, att = models._encode(tok, texts[i:i + batch_size], device, max_length)
        out.append(net(ids, att)[:, idx].cpu().numpy())
    return np.concatenate(out)


def build(name, device, grad_ckpt):
    lm = models.load_causal_lm(name, device)
    lm.config.use_cache = False
    if grad_ckpt and hasattr(lm, "gradient_checkpointing_enable"):
        try:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            lm.gradient_checkpointing_enable()
    return AnswerWordLM(lm).to(device)


def main(argv=None):
    cfg = runner.load_config(E1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ladder", default=None, help="uses config.json finetune_models[ladder], as E1")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--n_train", type=int, default=cfg["n_train"])
    ap.add_argument("--n_val", type=int, default=cfg["n_val"])
    ap.add_argument("--n_test", type=int, default=cfg["n_test"])
    ap.add_argument("--epochs", type=int, default=cfg["finetune"]["epochs"])
    ap.add_argument("--batch_size", type=int, default=cfg["finetune"]["batch_size"])
    ap.add_argument("--lrs", nargs="*", type=float, default=None, help="override the learning-rate grid")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=cfg["seed"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--skip_done", action="store_true")
    a = ap.parse_args(argv)
    names = a.models or cfg["finetune_models"][a.ladder]
    device = models.pick_device(a.device)
    spec = data.TASKS[a.task]
    vo = runner.variable_options(a.task)
    ml = cfg["max_length"]

    for name in names:
        if a.skip_done and runner.already_done(a.results, "finetune_gen", a.task, name):
            print(f"[finetune_gen] {a.task} {name}: already done, skipped")
            continue
        tok = models.load_tokenizer(name)
        ver = answer_token_ids(tok, spec["verbalizers"])
        d = runner.prepare(a.task, tok, a.n_train, a.n_val, a.n_test, cfg["seed"], cfg["max_field_tokens"])
        targets = np.array(ver)[d["y_train"]]  # the answer word's token id is the training target
        net = build(name, device, a.grad_ckpt)
        counts = models.count_params(net.lm)
        n_size = params.PYTHIA[name][0] if name in params.PYTHIA else counts["params_total"]
        grid = a.lrs or (list(lr_grid(cfg, n_size)) + [2 * max(lr_grid(cfg, n_size))])

        def acc(scores, split):
            return float((metrics.softmax(scores, d[f"n_opts_{split}"] if vo else None).argmax(1)
                          == d[f"y_{split}"]).mean())

        val_before = acc(answer_scores(net, tok, d["X_val"], ver, device, 16, ml), "val")
        best = None
        for i, lr in enumerate(grid):
            if i > 0:
                net = build(name, device, a.grad_ckpt)
            minutes = models.train_decision_model(net, tok, d["X_train"], targets, device, lr, a.epochs,
                                                  a.batch_size, ml, seed=a.seed)
            val_scores = answer_scores(net, tok, d["X_val"], ver, device, 16, ml)
            val_acc = acc(val_scores, "val")
            runner.append_summary(a.results, "finetune_gen_lr_search",
                                  dict(task=a.task, model=name, lr=lr, val_accuracy=val_acc, minutes=minutes,
                                       seed=a.seed, val_accuracy_before=val_before))
            print(f"[finetune_gen] {a.task} {name} lr={lr:g}: val acc {val_acc:.3f} (prompted before training "
                  f"{val_before:.3f}; {minutes:.1f} min)")
            if best is None or val_acc > best["val_acc"]:
                best = dict(lr=lr, val_acc=val_acc, minutes=minutes, val_scores=val_scores,
                            test_scores=answer_scores(net, tok, d["X_test"], ver, device, 16, ml))
            del net
            models.free_memory(device)
        probs = metrics.softmax(best["test_scores"], d["n_opts_test"] if vo else None)
        runner.save_preds(a.results, "finetune_gen", a.task, name, d["uid_test"], d["y_test"], probs,
                          logits=best["test_scores"], val_logits=best["val_scores"], val_labels=d["y_val"])
        row = runner.score_row(a.task, "finetune_gen", name, probs, d["y_test"], lr=best["lr"],
                               val_accuracy=best["val_acc"], val_accuracy_before=val_before,
                               params=counts["params_total"], epochs=a.epochs, n_train=len(d["y_train"]),
                               seed=a.seed, minutes=best["minutes"], **counts)
        runner.append_summary(a.results, "finetune_gen", row)
        print(f"[finetune_gen] {a.task} {name}: selected lr={best['lr']:g}, test acc {row['accuracy']:.3f} "
              f"(the whole language model: {counts['params_total']:,} parameters)")


if __name__ == "__main__":
    main()
