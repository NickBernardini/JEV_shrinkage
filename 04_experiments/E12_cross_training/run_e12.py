"""E12: cross-training and held-out tasks. One LM and one DM per checkpoint trained on several tasks together, the
same mixture, steps, item order and learning-rate rule on both sides, then scored on all 8 tasks (test once).

  python 04_experiments/E12_cross_training/run_e12.py --ckpt Qwen/Qwen2.5-0.5B --side dm --run all8
Runs (--run):
  all8              all 8 tasks together (its DM is the pseudo-Jev: one forward pass answers any listed options)
  ho_<family>       every task except one family, held out with its twin (boolq: boolq + boolq_closed, which share
                    their questions; typed: typed_all + typed_noul; imdb; ag_news; anli; mmlu); scored on all 8
  ho_wf_<workflow>  all 8 tasks minus the typed-decisions training items of one workflow; scored on all 8 (the
                    analysis reads that workflow's test items)
  soft_all8         all8 with the typed-decisions items trained on the teacher's averaged probabilities (both sides)
Learning rate (rule fixed before running, LAB_LOG 2026-11-29 night): per (checkpoint, side), the median of the rates
that side chose in its single-task E11 searches on the same checkpoint (lower median for an even count); the grid's
second value if none is available. 3 epochs over the mixture (each task's items seen 3 times, as single-task).
Batches: random pools of 50 batches sorted by length (eqlib.batch_order), identical for both sides: mixing 25-token
and 600-token prompts at random would pad most batches to ~600 tokens (about 2x the compute).
Results: 04_experiments/E12_cross_training/results/<ckpt>/<run>/<side>/; model: $E11_MODELS/<ckpt>/e12_<run>/<side>/.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
E11 = HERE.parent / "E11_equal_training"
sys.path.insert(0, str(E11))
import eqlib as Q  # noqa: E402
from shrinklab import models  # noqa: E402

FAMILIES = {"imdb": ["imdb"], "ag_news": ["ag_news"], "boolq": ["boolq", "boolq_closed"], "anli": ["anli"],
            "mmlu": ["mmlu"], "typed": ["typed_all", "typed_noul"]}


def run_plan(run):
    """(training tasks, soft labels?, workflow held out or None)."""
    if run == "all8":
        return list(Q.TASKS8), False, None
    if run == "soft_all8":
        return list(Q.TASKS8), True, None
    if run.startswith("ho_wf_"):
        return list(Q.TASKS8), False, run[len("ho_wf_"):]
    if run.startswith("ho_"):
        fam = run[3:]
        return [t for t in Q.TASKS8 if t not in FAMILIES[fam]], False, None
    raise ValueError(run)


def lr_rule(ckpt, side, e11_results):
    import json
    lrs = []
    for p in sorted((Path(e11_results) / Q.safe(ckpt)).glob(f"*/{side}/records.jsonl")):
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        ch = [r for r in rows if r.get("step") == "chosen"]
        if ch:
            lrs.append((p.parts[-3], ch[-1]["lr"]))
    if not lrs:
        return Q.grid_for(ckpt)[1], lrs
    v = sorted(x for _, x in lrs)
    return v[(len(v) - 1) // 2], lrs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--side", choices=["lm", "dm"], required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--e11_results", default=str(E11 / "results"))
    ap.add_argument("--models_dir", default=str(Q.POOL))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lr", type=float, default=None, help="override the rule (tests only)")
    ap.add_argument("--min_lrs", type=int, default=3, help="single-task rates the rule needs before training starts")
    ap.add_argument("--epochs", type=int, default=Q.EPOCHS)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--n_val", type=int, default=None)
    ap.add_argument("--n_test", type=int, default=None)
    ap.add_argument("--bits_n", type=int, default=Q.BITS_N)
    ap.add_argument("--no_bits", action="store_true")
    ap.add_argument("--max_batch_tokens", type=int, default=8192)
    ap.add_argument("--grad_ckpt", action="store_true")
    a = ap.parse_args(argv)
    device = models.pick_device(a.device)
    out = Path(a.results) / Q.safe(a.ckpt) / a.run / a.side
    mdir = Path(a.models_dir) / Q.safe(a.ckpt) / f"e12_{a.run}" / a.side
    mdir.mkdir(parents=True, exist_ok=True)
    rec = Q.Records(out)
    log = lambda *s: print(f"[E12 {Q.safe(a.ckpt)} {a.run} {a.side}]", *s, flush=True)  # noqa: E731
    train_tasks, soft, wf = run_plan(a.run)
    tok = Q.load_tok(a.ckpt)
    trs, vas = [], []
    for t in train_tasks:
        tr = Q.items(t, "train", tok, a.n_train)
        va = Q.items(t, "val", tok, a.n_val)
        if wf is not None and t in ("typed_all", "typed_noul"):
            tr = Q.subset(tr, tr["workflow"] != wf)
            va = Q.subset(va, va["workflow"] != wf)
        trs.append(tr)
        vas.append(va)
    tr, va = Q.concat(trs), Q.concat(vas)
    if not rec.find(step="lr"):
        lr, basis = (a.lr, "override") if a.lr is not None else lr_rule(a.ckpt, a.side, a.e11_results)
        waited = 0
        while a.lr is None and len(basis) < a.min_lrs and waited < 30:  # safety net: the Slurm dependency should
            log(f"WAITING_FOR_LR: {len(basis)} of {a.min_lrs} single-task rates chosen so far ({basis})")
            time.sleep(60)                                               # make this unnecessary
            waited += 1
            lr, basis = lr_rule(a.ckpt, a.side, a.e11_results)
        if a.lr is None and len(basis) < a.min_lrs:
            log("WAITING_FOR_LR: giving up for now (resubmit later)")
            sys.exit(75)
        rec.add(dict(step="lr", lr=lr, basis=basis, train_tasks=train_tasks, soft=soft, workflow_out=wf,
                     n_train=len(tr["X"]), n_train_by_task={t: int((tr["tasks"] == t).sum()) for t in train_tasks}))
    lr = rec.find(step="lr")[-1]["lr"]
    log(f"training on {train_tasks} ({len(tr['X'])} items{', soft typed labels' if soft else ''}"
        f"{', workflow ' + wf + ' out' if wf else ''}), lr {lr:g}, "
        f"GPU {torch.cuda.get_device_name(0) if device == 'cuda' else '-'}")
    path = mdir / "model.pt"
    if not rec.find(step="trained"):
        net, _, info = Q.build(a.ckpt, a.side, {}, device, grad_ckpt=a.grad_ckpt)
        probe = {}
        if a.side == "dm":
            cache = out / "probe.npz"
            if cache.exists():
                z = np.load(cache)
                Q.set_head(net, z["W"], z["b"])
                probe = dict(probe_C=float(z["C"]), probe_val_acc=float(z["acc"]))
            else:
                probe, (W, b) = Q.lp_init(net, tok, tr, va, device, log)
                np.savez(cache, W=W, b=b, C=probe["probe_C"], acc=probe["probe_val_acc"])
        minutes, steps = Q.train(net, a.side, tok, tr, lr, device, epochs=a.epochs, soft=soft,
                                 ckpt=mdir / "ckpt.pt", ckpt_minutes=10.0, bucket=True, log=log)
        Q.save_state(net, path)
        rec.add(dict(step="trained", lr=lr, minutes=round(minutes, 2), steps=steps, size=info["size"],
                     tied=info["tied"], model_path=str(path), **probe))
        del net
        Q.free(device)
    net, _, info = Q.build(a.ckpt, a.side, {}, device)
    net.load_state_dict(torch.load(path, map_location=device, weights_only=False))
    for t in Q.TASKS8:
        if rec.find(step="eval", task=t):
            continue
        t0 = time.time()
        va_t = Q.items(t, "val", tok, a.n_val)
        te_t = Q.items(t, "test", tok, a.n_test)
        vs = Q.predict(net, tok, va_t["X"], device)
        ts = Q.predict(net, tok, te_t["X"], device)
        Q.save_preds(out / "preds" / f"{t}.npz", te_t, ts, val_logits=vs, val_labels=va_t["y"], val_n_opts=va_t["nopt"])
        row = dict(step="eval", task=t, trained_on=t in train_tasks, size=info["size"],
                   val_acc=Q.accuracy(vs, va_t), minutes=round((time.time() - t0) / 60, 2),
                   **{f"test_{k}": v for k, v in Q.score_summary(ts, te_t).items()})
        if wf is not None and t in ("typed_all", "typed_noul"):
            m = te_t["workflow"] == wf
            row["test_accuracy_wf_out"] = float((Q.masked_probs(ts[m], te_t["nopt"][m]).argmax(1) == te_t["y"][m]).mean())
            row["n_wf_out"] = int(m.sum())
        rec.add(row)
        log(f"{t}{'' if t in train_tasks else ' (HELD OUT)'}: test accuracy {row['test_accuracy']:.3f}")
    del net
    Q.free(device)
    if not a.no_bits and not (out / "bits" / "model.json").exists():
        view, vtok, remap, out_map, n_unk = Q.lm_view(a.ckpt, a.side, {}, path, device)
        res, arrs = Q.measure_bits(view, vtok, device, remap, out_map, n_unk, n=a.bits_n,
                                   max_batch_tokens=a.max_batch_tokens)
        Q.bits_record(out, "model", res, arrs, dict(ckpt=a.ckpt, run=a.run, side=a.side))
        log("bits: " + ", ".join(f"{x['task']} {x['bits_per_char']:.3f}" for x in res if x["start"] == "eos"))
    log("E12_DONE")


if __name__ == "__main__":
    main()
