"""E1, family 3 (decision model): drop the language-model head, put a K-way linear head on the last token, and
fine-tune the backbone on the labels (fully, or with LoRA). Recipe: LP-FT (Kumar et al., ICLR 2022): the head starts
from a linear probe fitted on the frozen features, then everything is trained for config.json's epochs (3 since
2026-11-21, chosen by cluster/ft_diag.sbatch; 1 epoch ended below its own start on noisy labels). The same number of
training examples for every size; the learning rate is picked on validation from a small size-dependent grid.

Example (Colab A100):
  python 04_experiments/E1_student_ladder/run_finetune.py --task imdb --ladder pythia
  python 04_experiments/E1_student_ladder/run_finetune.py --task boolq --models EleutherAI/pythia-1.4b --save_dir /content/ckpt
Optional: --lora_r 16 for sizes that do not fit in memory with full fine-tuning; --no_lp_init for a random head.
Writes results/preds/finetune/<task>/<model>.npz and appends to results/finetune_summary.csv (selected LR only;
every LR tried goes to results/finetune_lr_search_summary.csv, with the validation accuracy before training).
Only one model is in memory at a time: test predictions (and the saved copy) are made as soon as a learning rate
becomes the best so far.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from shrinklab import data, metrics, models, params, runner  # noqa: E402


def lr_grid(cfg, n_params, lora=False):
    g = cfg["finetune"]["lora_lr_grid" if lora else "lr_grid"]
    return g["below_200M"] if n_params < 2e8 else g["below_600M"] if n_params < 6e8 else g["above_600M"]


def save_model(net, tok, out, meta):
    import torch
    out.mkdir(parents=True, exist_ok=True)
    net.backbone.save_pretrained(out / "backbone")
    tok.save_pretrained(out / "backbone")
    torch.save(net.head.state_dict(), out / "head.pt")
    (out / "meta.json").write_text(json.dumps(meta))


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
    ap.add_argument("--grid", default=None, help="JSON file whose lr_grid / lora_lr_grid replace config.json's "
                                                  "(written by cluster/pick_recipe.py)")
    ap.add_argument("--lora_r", type=int, default=0)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--no_lp_init", action="store_true", help="random head instead of LP-FT")
    ap.add_argument("--freeze_norms", action="store_true", help="keep every layer norm's gain and bias fixed")
    ap.add_argument("--seed", type=int, default=cfg["seed"])
    ap.add_argument("--save_dir", default=None, help="save the selected model here (needed for E3/E4)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--dtype", default="auto", help="backbone precision; auto = fp32 (see models._dtype)")
    ap.add_argument("--skip_done", action="store_true", help="skip models already in the summary (resume)")
    a = ap.parse_args(argv)
    if a.grid:
        with open(a.grid) as f:
            cfg["finetune"].update({key: v for key, v in json.load(f).items() if key in ("lr_grid", "lora_lr_grid")})
    names = a.models or cfg["finetune_models"][a.ladder]
    device = models.pick_device(a.device)
    k = data.n_classes(a.task)
    vo = runner.variable_options(a.task)  # questions with different numbers of options: mask the rest
    lp = not a.no_lp_init

    for name in names:
        if a.skip_done and runner.already_done(a.results, "finetune", a.task, name):
            print(f"[finetune] {a.task} {name}: already done, skipped")
            continue
        tok = models.load_tokenizer(name)
        d = runner.prepare(a.task, tok, a.n_train, a.n_val, a.n_test, cfg["seed"], cfg["max_field_tokens"])
        build = lambda: models.build_decision_model(name, k, device, a.lora_r, a.grad_ckpt, a.dtype)  # noqa: E731
        net = build()
        n_dec = sum(p.numel() for n_, p in net.named_parameters() if "lora_" not in n_)
        grid = a.lrs or lr_grid(cfg, params.PYTHIA[name][0] if name in params.PYTHIA else n_dec, a.lora_r > 0)
        probe = None
        if lp:  # linear probe on the frozen features, once per model; every learning rate starts from it
            f_tr = models.decision_features(net, tok, d["X_train"], device, max_length=cfg["max_length"])
            f_va = models.decision_features(net, tok, d["X_val"], device, max_length=cfg["max_length"])
            probe = models.fit_probe(f_tr, d["y_train"], f_va, d["y_val"])
            del f_tr, f_va
        best = None
        for i, lr in enumerate(grid):
            if i > 0:
                net = build()
            if lp:
                models.init_head_from_probe(net, probe[0], probe[1], k)
            if a.freeze_norms:  # layer norms set the scale of every feature the head reads
                for n_, p in net.backbone.named_parameters():
                    if "layernorm" in n_ or "layer_norm" in n_ or ".norm" in n_:
                        p.requires_grad_(False)
            acc = lambda logits, split: float((metrics.softmax(logits, d[f"n_opts_{split}"] if vo else None)  # noqa
                                               .argmax(1) == d[f"y_{split}"]).mean())
            val_before = acc(models.predict_logits(net, tok, d["X_val"], device, max_length=cfg["max_length"]),
                             "val") if lp else float("nan")
            minutes = models.train_decision_model(net, tok, d["X_train"], d["y_train"], device, lr, a.epochs,
                                                  a.batch_size, cfg["max_length"], seed=a.seed,
                                                  n_opts=d["n_opts_train"] if vo else None)
            val_logits = models.predict_logits(net, tok, d["X_val"], device, max_length=cfg["max_length"])
            val_acc = acc(val_logits, "val")
            runner.append_summary(a.results, "finetune_lr_search",
                                  dict(task=a.task, model=name, lr=lr, val_accuracy=val_acc, minutes=minutes,
                                       lora_r=a.lora_r, seed=a.seed, lp_init=lp, val_accuracy_before=val_before))
            print(f"[finetune] {a.task} {name} lr={lr:g}: val acc {val_acc:.3f} (before training {val_before:.3f}; "
                  f"{minutes:.1f} min)")
            if best is None or val_acc > best["val_acc"]:
                test_logits = models.predict_logits(net, tok, d["X_test"], device, max_length=cfg["max_length"])
                best = dict(lr=lr, val_acc=val_acc, val_before=val_before, val_logits=val_logits,
                            test_logits=test_logits, minutes=minutes)
                if a.save_dir:
                    save_model(net, tok, Path(a.save_dir) / a.task / runner.safe(name),
                               dict(base=name, task=a.task, k=k, lr=lr, lp_init=lp))
            del net
            models.free_memory(device)
        probs = metrics.softmax(best["test_logits"], d["n_opts_test"] if vo else None)
        runner.save_preds(a.results, "finetune", a.task, name, d["uid_test"], d["y_test"], probs,
                          logits=best["test_logits"], val_logits=best["val_logits"], val_labels=d["y_val"])
        row = runner.score_row(a.task, "finetune", name, probs, d["y_test"], lr=best["lr"],
                               val_accuracy=best["val_acc"], val_accuracy_before=best["val_before"],
                               params=int(n_dec), lora_r=a.lora_r, lp_init=lp, epochs=a.epochs,
                               n_train=len(d["y_train"]), seed=a.seed, minutes=best["minutes"])
        runner.append_summary(a.results, "finetune", row)
        print(f"[finetune] {a.task} {name}: selected lr={best['lr']:g}, test acc {row['accuracy']:.3f}, "
              f"decision-model params {n_dec:,}")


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
