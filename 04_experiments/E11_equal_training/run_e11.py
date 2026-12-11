"""E11: architecture variants under equal training, one task. One (checkpoint, task, side) per call; resumable.

  python 04_experiments/E11_equal_training/run_e11.py --ckpt Qwen/Qwen2.5-0.5B --task typed_all --side dm --stage mvs
    mvs: learning-rate search on the FULL model (the 4-value grid of eqlib.GRID, highest validation accuracy, ties to
         the smaller rate; test scored once, for the chosen rate only), then cut after 1/2 of the blocks and after
         E7's l* (lstar_val), retrained at the chosen rate
    ext: pool_mean (DM only), trim, cut after 1/4 and 3/4 of the blocks, at the rate chosen in mvs
Every final model's input bits (E13 item 3) are measured right after it is saved.
Results: 04_experiments/E11_equal_training/results/<ckpt>/<task>/<side>/ (records.jsonl, preds/<variant>.npz, bits/)
Models:  $E11_MODELS (default ~/orcd/pool/ckpt/e11)/<ckpt>/<task>/<side>/<variant>.pt (fp32 state dicts).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eqlib as Q  # noqa: E402

E7 = Q.ROOT / "04_experiments" / "E7_decision_depth" / "results_cluster" / "parts"
STAGES = {"mvs": ["cut_half", "cut_lstar"], "ext": ["pool_mean", "trim", "cut_q1", "cut_q3"]}


def lstar(task, ckpt):
    p = E7 / f"{task}_{Q.safe(ckpt)}" / "depth_summary.json"
    return int(json.loads(p.read_text())["lstar_val"])


def spec_for(tag, L, task, ckpt, lstar_override=None):
    return {"full": {}, "cut_half": {"cut": L // 2}, "cut_q1": {"cut": L // 4}, "cut_q3": {"cut": (3 * L) // 4},
            "cut_lstar": {"cut": lstar_override if lstar_override is not None else lstar(task, ckpt)},
            "pool_mean": {"pool": "mean"}, "trim": {"trim": True}}[tag]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--side", choices=["lm", "dm"], required=True)
    ap.add_argument("--stage", choices=list(STAGES), default="mvs")
    ap.add_argument("--variants", nargs="*", default=None, help="override the stage's variant list")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--models_dir", default=str(Q.POOL))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lrs", nargs="*", type=float, default=None, help="override the grid (tests only)")
    ap.add_argument("--epochs", type=int, default=Q.EPOCHS)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--n_val", type=int, default=None)
    ap.add_argument("--n_test", type=int, default=None)
    ap.add_argument("--lstar", type=int, default=None)
    ap.add_argument("--bits_n", type=int, default=Q.BITS_N)
    ap.add_argument("--no_bits", action="store_true")
    ap.add_argument("--max_batch_tokens", type=int, default=8192)
    ap.add_argument("--grad_ckpt", action="store_true")
    a = ap.parse_args(argv)
    device = models_device(a.device)
    out = Path(a.results) / Q.safe(a.ckpt) / a.task / a.side
    mdir = Path(a.models_dir) / Q.safe(a.ckpt) / a.task / a.side
    mdir.mkdir(parents=True, exist_ok=True)
    rec = Q.Records(out)
    log = lambda *s: print(f"[E11 {Q.safe(a.ckpt)} {a.task} {a.side}]", *s, flush=True)  # noqa: E731
    tok = Q.load_tok(a.ckpt)
    tr, va, te = (Q.items(a.task, s, tok, n) for s, n in (("train", a.n_train), ("val", a.n_val), ("test", a.n_test)))
    from transformers import AutoConfig
    L = int(AutoConfig.from_pretrained(a.ckpt).num_hidden_layers)
    log(f"device {device}; {len(tr['X'])} train / {len(va['X'])} val / {len(te['X'])} test items; {L} blocks; "
        f"GPU {torch.cuda.get_device_name(0) if device == 'cuda' else '-'}")

    def run_one(tag, lr, test):
        spec = spec_for(tag, L, a.task, a.ckpt, a.lstar)
        keep = Q.keep_ids_from(tok, tr["X"]) if spec.get("trim") else None
        net, _, info = Q.build(a.ckpt, a.side, spec, device, keep_ids=keep, grad_ckpt=a.grad_ckpt)
        probe = {}
        if a.side == "dm":
            cache = out / f"probe_{tag}.npz"
            if cache.exists():
                z = np.load(cache)
                Q.set_head(net, z["W"], z["b"])
                probe = dict(probe_C=float(z["C"]), probe_val_acc=float(z["acc"]))
            else:
                probe, (W, b) = Q.lp_init(net, tok, tr, va, device, log)
                np.savez(cache, W=W, b=b, C=probe["probe_C"], acc=probe["probe_val_acc"])
        val_before = Q.accuracy(Q.predict(net, tok, va["X"], device), va)
        log(f"{tag} lr={lr:g}: size {info['size']:,}, {info['n_blocks']} blocks, validation accuracy before "
            f"training {val_before:.3f}")
        minutes, steps = Q.train(net, a.side, tok, tr, lr, device, epochs=a.epochs,
                                 ckpt=mdir / f"ckpt_{tag}_lr{lr:g}.pt", log=log)
        val_scores = Q.predict(net, tok, va["X"], device)
        val_acc = Q.accuracy(val_scores, va)
        path = mdir / (f"full_lr{lr:g}.pt" if tag == "full" else f"{tag}.pt")
        Q.save_state(net, path)
        row = dict(step="lr_run" if tag == "full" else "variant", variant=tag, lr=lr, val_acc=val_acc,
                   val_before=val_before, minutes=round(minutes, 2), steps=steps, size=info["size"],
                   n_blocks=info["n_blocks"], n_blocks_full=info["n_blocks_full"], n_kept=info["n_kept"],
                   tied=info["tied"], spec=spec, model_path=str(path), **probe)
        (out / "preds").mkdir(parents=True, exist_ok=True)
        if test:
            ts = Q.predict(net, tok, te["X"], device)
            Q.save_preds(out / "preds" / f"{tag}.npz", te, ts, val_logits=val_scores, val_labels=va["y"],
                         val_n_opts=va["nopt"])
            row.update({f"test_{k}": v for k, v in Q.score_summary(ts, te).items()})
        else:
            np.savez_compressed(out / "preds" / f"full_lr{lr:g}_val.npz", val_logits=val_scores)
        rec.add(row)
        log(f"{tag} lr={lr:g}: validation accuracy {val_acc:.3f}"
            + (f", test accuracy {row['test_accuracy']:.3f}" if test else "") + f" ({minutes:.1f} min)")
        del net
        Q.free(device)

    # 1. learning rate on the full model (validation), test scored once for the chosen rate
    grid = a.lrs or Q.grid_for(a.ckpt)
    if not rec.find(step="chosen"):
        for lr in grid:
            if not rec.find(step="lr_run", variant="full", lr=lr):
                run_one("full", lr, test=False)
        runs = [r for r in rec.find(step="lr_run", variant="full") if r["lr"] in grid]
        best = max(runs, key=lambda r: (r["val_acc"], -r["lr"]))
        lr = best["lr"]
        src = mdir / f"full_lr{lr:g}.pt"
        if not src.exists():
            src = mdir / "full.pt"
        net, _, info = Q.build(a.ckpt, a.side, {}, device)
        net.load_state_dict(torch.load(src, map_location=device, weights_only=False))
        ts = Q.predict(net, tok, te["X"], device)
        vs = np.load(out / "preds" / f"full_lr{lr:g}_val.npz")["val_logits"]
        Q.save_preds(out / "preds" / "full.npz", te, ts, val_logits=vs, val_labels=va["y"], val_n_opts=va["nopt"])
        del net
        Q.free(device)
        if src.name != "full.pt":
            os.replace(src, mdir / "full.pt")
        for r in runs:
            p = mdir / f"full_lr{r['lr']:g}.pt"
            if p.exists():
                p.unlink()  # only the chosen full model is kept
        row = {k: v for k, v in best.items() if k != "timestamp"}
        row.update(step="variant", variant="full", model_path=str(mdir / "full.pt"),
                   grid=grid, val_acc_by_lr={f"{r['lr']:g}": r["val_acc"] for r in runs},
                   **{f"test_{k}": v for k, v in Q.score_summary(ts, te).items()})
        rec.add(row)
        rec.add(dict(step="chosen", lr=lr, grid=grid))
        log(f"chosen learning rate {lr:g} (validation {best['val_acc']:.3f}); test accuracy {row['test_accuracy']:.3f}")
    lr = rec.find(step="chosen")[-1]["lr"]

    # 2. the stage's variants at the chosen rate
    tags = a.variants if a.variants is not None else STAGES[a.stage]
    done_tags = ["full"] if a.stage == "mvs" else []
    for tag in tags:
        if a.side == "lm" and tag == "pool_mean":
            continue
        spec = spec_for(tag, L, a.task, a.ckpt, a.lstar)
        if spec.get("cut") is not None and spec["cut"] >= L:
            log(f"{tag}: cut at {spec['cut']} = whole model, skipped")
            continue
        if not rec.find(step="variant", variant=tag):
            run_one(tag, lr, test=True)
        done_tags.append(tag)

    # 3. input bits of every final model of this stage (E13 item 3)
    if not a.no_bits:
        for tag in done_tags:
            if (out / "bits" / f"{tag}.json").exists():
                continue
            spec = spec_for(tag, L, a.task, a.ckpt, a.lstar)
            r = rec.find(step="variant", variant=tag)[-1]
            t0 = time.time()
            view, vtok, remap, out_map, n_unk = Q.lm_view(a.ckpt, a.side, spec, r["model_path"], device)
            res, arrs = Q.measure_bits(view, vtok, device, remap, out_map, n_unk, n=a.bits_n,
                                       max_batch_tokens=a.max_batch_tokens)
            Q.bits_record(out, tag, res, arrs, dict(ckpt=a.ckpt, task=a.task, side=a.side, variant=tag, spec=spec,
                                                   view="trained LM" if a.side == "lm" else
                                                   "DM backbone + pretrained final norm and output layer"))
            log(f"bits {tag}: " + ", ".join(f"{x['task']} {x['bits_per_char']:.3f}" for x in res if x["start"] == "eos")
                + f" bits/char ({(time.time() - t0) / 60:.1f} min)")
            del view
            Q.free(device)
    log("E11_DONE")


def models_device(d):
    from shrinklab import models
    return models.pick_device(d)


if __name__ == "__main__":
    main()
