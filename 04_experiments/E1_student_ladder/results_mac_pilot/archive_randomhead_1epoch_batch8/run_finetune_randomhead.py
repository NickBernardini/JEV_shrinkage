"""E1, family 3 (decision model): drop the language-model head, put a K-way linear head on the last token, and
fine-tune the whole backbone on the labels. The same number of training examples for every size; the learning rate
is picked on validation from a small size-dependent grid (config.json).

Example (Colab A100):
  python 04_experiments/E1_student_ladder/run_finetune.py --task imdb --ladder pythia
  python 04_experiments/E1_student_ladder/run_finetune.py --task boolq --models EleutherAI/pythia-1.4b --save_dir /content/ckpt
Optional: --lora_r 16 (needs `pip install peft`) for sizes that do not fit in GPU memory with full fine-tuning.
Writes results/preds/finetune/<task>/<model>.npz and appends to results/finetune_summary.csv (selected LR only;
every LR tried goes to results/finetune_lr_search.csv).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from shrinklab import data, metrics, models, params, runner  # noqa: E402


def lr_grid(cfg, n_params, lora=False):
    g = cfg["finetune"]["lora_lr_grid" if lora else "lr_grid"]
    return g["below_200M"] if n_params < 2e8 else g["below_600M"] if n_params < 6e8 else g["above_600M"]


def main(argv=None):
    cfg = runner.load_config(HERE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ladder", default=None, help="uses config.json finetune_models[ladder]")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--n_train", type=int, default=cfg["n_train"])
    ap.add_argument("--n_val", type=int, default=cfg["n_val"])
    ap.add_argument("--n_test", type=int, default=cfg["n_test"])
    ap.add_argument("--epochs", type=int, default=cfg["finetune"]["epochs"])
    ap.add_argument("--batch_size", type=int, default=cfg["finetune"]["batch_size"])
    ap.add_argument("--lrs", nargs="*", type=float, default=None, help="override the LR grid")
    ap.add_argument("--lora_r", type=int, default=0)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=cfg["seed"])
    ap.add_argument("--save_dir", default=None, help="save the selected model here (needed for E3/E4)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--dtype", default="auto", help="backbone precision; auto = bf16 with LoRA on a GPU, else fp32")
    ap.add_argument("--skip_done", action="store_true", help="skip models already in the summary (resume)")
    a = ap.parse_args(argv)
    names = a.models or cfg["finetune_models"][a.ladder]
    device = models.pick_device(a.device)
    k = data.n_classes(a.task)

    for name in names:
        if a.skip_done and runner.already_done(a.results, "finetune", a.task, name):
            print(f"[finetune] {a.task} {name}: already done, skipped")
            continue
        tok = models.load_tokenizer(name)
        d = runner.prepare(a.task, tok, a.n_train, a.n_val, a.n_test, cfg["seed"], cfg["max_field_tokens"])
        best = None
        first = models.build_decision_model(name, k, device, a.lora_r, a.grad_ckpt, a.dtype)
        n_dec = sum(p.numel() for n_, p in first.named_parameters() if "lora_" not in n_)
        grid = a.lrs or lr_grid(cfg, params.PYTHIA[name][0] if name in params.PYTHIA else n_dec, a.lora_r > 0)
        for i, lr in enumerate(grid):
            net = first if i == 0 else models.build_decision_model(name, k, device, a.lora_r, a.grad_ckpt, a.dtype)
            first = None
            vo = runner.variable_options(a.task)  # questions with different numbers of options: mask the rest
            minutes = models.train_decision_model(net, tok, d["X_train"], d["y_train"], device, lr, a.epochs,
                                                  a.batch_size, cfg["max_length"], seed=a.seed,
                                                  n_opts=d["n_opts_train"] if vo else None)
            val_logits = models.predict_logits(net, tok, d["X_val"], device, max_length=cfg["max_length"])
            val_acc = float((metrics.softmax(val_logits, d["n_opts_val"] if vo else None).argmax(1)
                             == d["y_val"]).mean())
            runner.append_summary(a.results, "finetune_lr_search",
                                  dict(task=a.task, model=name, lr=lr, val_accuracy=val_acc, minutes=minutes,
                                       lora_r=a.lora_r, seed=a.seed))
            print(f"[finetune] {a.task} {name} lr={lr:g}: val acc {val_acc:.3f} ({minutes:.1f} min)")
            if best is None or val_acc > best["val_acc"]:
                if best is not None:
                    del best["net"]
                best = dict(net=net, lr=lr, val_acc=val_acc, val_logits=val_logits, minutes=minutes)
            else:
                del net
            models.free_memory(device)
        net = best["net"]
        test_logits = models.predict_logits(net, tok, d["X_test"], device, max_length=cfg["max_length"])
        probs = metrics.softmax(test_logits, d["n_opts_test"] if runner.variable_options(a.task) else None)
        runner.save_preds(a.results, "finetune", a.task, name, d["uid_test"], d["y_test"], probs,
                          logits=test_logits, val_logits=best["val_logits"], val_labels=d["y_val"])
        row = runner.score_row(a.task, "finetune", name, probs, d["y_test"], lr=best["lr"],
                               val_accuracy=best["val_acc"], params=int(n_dec), lora_r=a.lora_r,
                               epochs=a.epochs, n_train=len(d["y_train"]), seed=a.seed, minutes=best["minutes"])
        runner.append_summary(a.results, "finetune", row)
        print(f"[finetune] {a.task} {name}: selected lr={best['lr']:g}, test acc {row['accuracy']:.3f}, "
              f"decision-model params {n_dec:,}")
        if a.save_dir:
            out = Path(a.save_dir) / a.task / runner.safe(name)
            out.mkdir(parents=True, exist_ok=True)
            net.backbone.save_pretrained(out / "backbone")
            tok.save_pretrained(out / "backbone")
            import torch
            torch.save(net.head.state_dict(), out / "head.pt")
            (out / "meta.json").write_text(json.dumps(dict(base=name, task=a.task, k=k, lr=best["lr"])))
        del net, best
        models.free_memory(device)


def load_saved(path, device):
    """Reload a model saved with --save_dir -> (DecisionModel, tokenizer)."""
    import torch
    from transformers import AutoModel
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    backbone = AutoModel.from_pretrained(path / "backbone")
    net = models.DecisionModel(backbone, backbone.get_input_embeddings().weight.shape[1], meta["k"])
    net.head.load_state_dict(torch.load(path / "head.pt", map_location="cpu"))
    return net.to(device).eval(), models.load_tokenizer(path / "backbone")


if __name__ == "__main__":
    main()
