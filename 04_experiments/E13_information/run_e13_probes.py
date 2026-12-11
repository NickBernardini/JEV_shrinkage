"""E13 items 2 and 5 (GPU, no training of the models themselves; only linear probes on their hidden states).

  layers     per-layer answer bits and MDL (E7's sweep: a probe after every block, C on validation, MDL online code)
             for the frozen base model, the full DM, the full LM and the l* cut DM and LM of one (checkpoint, task):
             where training puts the decision information. Lettered prompts; 2,000 train / 500 val / 2,000 test items
             (the test items are E1's, the train and validation items fixed-seed subsets of E1's).
  retention  for every trained model of one checkpoint (E11 single-task full models, E12 models) and the frozen
             base model: a probe for each of the 8 tasks' labels on the final hidden state (last token), in usable
             bits on 1,000 test items per task (probe C on 500 validation items, fitted on 2,000 training items).

  python 04_experiments/E13_information/run_e13_probes.py layers --ckpt Qwen/Qwen2.5-0.5B --task typed_all
  python 04_experiments/E13_information/run_e13_probes.py retention --ckpt Qwen/Qwen2.5-0.5B
Results: 04_experiments/E13_information/results/{layers,retention}/...
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "04_experiments" / "E11_equal_training"))
sys.path.insert(0, str(ROOT / "04_experiments" / "E7_decision_depth"))
sys.path.insert(0, str(ROOT))
import eqlib as Q  # noqa: E402
from shrinklab import info, layers as LY, models  # noqa: E402

E11R = Path(os.environ.get("E11_RESULTS", ROOT / "04_experiments" / "E11_equal_training" / "results"))
E12R = Path(os.environ.get("E12_RESULTS", ROOT / "04_experiments" / "E12_cross_training" / "results"))
RES = Path(os.environ.get("E13_RESULTS", HERE / "results"))


def sub(d, n, seed=0):
    if n >= len(d["X"]):
        return d
    idx = np.sort(np.random.default_rng(seed).choice(len(d["X"]), size=n, replace=False))
    m = np.zeros(len(d["X"]), bool)
    m[idx] = True
    return Q.subset(d, m)


def load_trained(ckpt, side, spec, path, device):
    st = torch.load(path, map_location=device, weights_only=False)
    keep = None
    if spec.get("trim"):
        r = st["remap"].cpu().numpy()
        keep = np.flatnonzero(r < r.max())
    net, tok, info_ = Q.build(ckpt, side, spec, device, keep_ids=keep)
    net.load_state_dict(st)
    return net.eval(), tok


def body(net, side):
    """(module that returns hidden_states, remap) for a DM, an LM or a raw pretrained causal LM."""
    if isinstance(net, Q.DM):
        return net.backbone, net.remap
    if isinstance(net, Q.LMR):
        return net.lm.base_model, net.remap
    return net.base_model, None


@torch.no_grad()
def hidden(net, tok, X, device, all_layers, bs=32):
    """Last-token hidden state after every block (n_layers+1, n, d) or after the last block only (n, d)."""
    mod, remap = body(net, None)
    order = np.argsort([-len(x) for x in X], kind="stable")
    out = None
    for i in range(0, len(X), bs):
        b = order[i:i + bs]
        ids, att = models._encode(tok, [X[j] for j in b], device, Q.MAX_LEN)
        o = models._forward(mod, Q._ids(remap, ids), att, output_hidden_states=all_layers)
        if all_layers:
            h = torch.stack([x[:, -1, :] for x in o.hidden_states]).float().cpu().numpy()
            if out is None:
                out = np.zeros((h.shape[0], len(X), h.shape[2]), dtype=np.float16)
            out[:, b] = h.astype(np.float16)
        else:
            h = o.last_hidden_state[:, -1, :].float().cpu().numpy()
            if out is None:
                out = np.zeros((len(X), h.shape[1]), dtype=np.float32)
            out[b] = h
    return out


def models_of(ckpt, task, device):
    """(tag, side, spec, path) of the trained single-task models needed for item 2."""
    out = []
    for side in ("dm", "lm"):
        for v in ("full", "cut_lstar"):
            recf = E11R / Q.safe(ckpt) / task / side / "records.jsonl"
            if not recf.exists():
                continue
            rr = [json.loads(l) for l in recf.read_text().splitlines() if l.strip()]
            rr = [r for r in rr if r.get("step") == "variant" and r.get("variant") == v]
            if rr and Path(rr[-1]["model_path"]).exists():
                out.append((f"{side}_{v}", side, rr[-1]["spec"], rr[-1]["model_path"]))
    return out


def cmd_layers(a, device):
    import run_layer_sweep as E7
    tok = Q.load_tok(a.ckpt)
    d = {"train": sub(Q.items(a.task, "train", tok), a.n_train), "val": sub(Q.items(a.task, "val", tok), a.n_val),
         "test": Q.items(a.task, "test", tok, a.n_test)}
    groups = None
    if a.task.startswith("typed_"):
        qn = {s: np.array([r.get("qname") for r in Q.rows(a.task, s)]) for s in ("train", "val", "test")}
        uid_pos = {s: {u: i for i, u in enumerate(np.array([str(r["uid"]) for r in Q.rows(a.task, s)]))}
                   for s in ("train", "val", "test")}
        groups = {s: qn[s][[uid_pos[s][u] for u in d[s]["uid"]]] for s in ("train", "val", "test")}
    from shrinklab.gpu_probe import torch_fit
    todo = [("base", None, {}, None)] + models_of(a.ckpt, a.task, device)
    for tag, side, spec, path in todo:
        out = RES / "layers" / Q.safe(a.ckpt) / a.task / tag
        if (out / "depth_summary.json").exists():
            continue
        t0 = time.time()
        if path is None:
            net = Q.load_lm(a.ckpt, device).eval()
        else:
            net, _ = load_trained(a.ckpt, side, spec, path, device)
        feats = {s: hidden(net, tok, d[s]["X"], device, True) for s in ("train", "val", "test")}
        n_layers = feats["train"].shape[0]
        del net
        Q.free(device)
        E7.sweep(feats, {s: d[s]["y"] for s in feats}, d["test"]["uid"], Q.K,
                 {s: d[s]["nopt"] for s in feats}, lambda l: l, out, fit=torch_fit, delta=0.01,
                 lc_sizes=(64, 512, 10 ** 9), lc_seeds=(0,), meta=dict(ckpt=a.ckpt, task=a.task, model=tag),
                 log=lambda *s: None, groups=groups)
        print(f"[E13 layers] {a.ckpt} {a.task} {tag}: {n_layers - 1} blocks in {(time.time() - t0) / 60:.1f} min",
              flush=True)
    print("E13_LAYERS_DONE", flush=True)


def retention_models(ckpt):
    out = [("base", None, {}, None)]
    for recf in sorted((E11R / Q.safe(ckpt)).glob("*/*/records.jsonl")):
        task, side = recf.parts[-3], recf.parts[-2]
        rr = [json.loads(l) for l in recf.read_text().splitlines() if l.strip()]
        rr = [r for r in rr if r.get("step") == "variant" and r.get("variant") == "full"]
        if rr and Path(rr[-1]["model_path"]).exists():
            out.append((f"single_{task}_{side}", side, {}, rr[-1]["model_path"]))
    for recf in sorted((E12R / Q.safe(ckpt)).glob("*/*/records.jsonl")):
        run, side = recf.parts[-3], recf.parts[-2]
        rr = [json.loads(l) for l in recf.read_text().splitlines() if l.strip()]
        rr = [r for r in rr if r.get("step") == "trained"]
        if rr and Path(rr[-1]["model_path"]).exists():
            out.append((f"e12_{run}_{side}", side, {}, rr[-1]["model_path"]))
    return out


def cmd_retention(a, device):
    from shrinklab.gpu_probe import TorchLR
    tok = Q.load_tok(a.ckpt)
    d = {t: {"train": sub(Q.items(t, "train", tok), a.n_train), "val": sub(Q.items(t, "val", tok), a.n_val),
             "test": sub(Q.items(t, "test", tok), a.n_test_ret)} for t in Q.TASKS8}
    floors = {}
    for t in Q.TASKS8:
        ytr, yte, nte = d[t]["train"]["y"], d[t]["test"]["y"], d[t]["test"]["nopt"]
        floors[t] = info.item_ce_bits(info.floor_logp(ytr, yte, Q.K, n_opts_test=nte), yte)
    for tag, side, spec, path in retention_models(a.ckpt):
        out = RES / "retention" / Q.safe(a.ckpt) / f"{tag}.json"
        if out.exists():
            continue
        t0 = time.time()
        net = Q.load_lm(a.ckpt, device).eval() if path is None else load_trained(a.ckpt, side, spec, path, device)[0]
        rows = []
        for t in Q.TASKS8:
            f = {s: hidden(net, tok, d[t][s]["X"], device, False) for s in ("train", "val", "test")}
            mu, sd = f["train"].mean(0), f["train"].std(0)
            sd[sd < 1e-8] = 1
            z = {s: ((f[s] - mu) / sd).astype(np.float32) for s in f}
            best = None
            for C in (0.01, 0.1, 1.0, 10.0):
                clf = TorchLR(C=C).fit(z["train"], d[t]["train"]["y"])
                pv = np.zeros((len(z["val"]), Q.K))
                pv[:, clf.classes_.astype(int)] = clf.predict_proba(z["val"])
                pv[np.arange(Q.K)[None, :] >= d[t]["val"]["nopt"][:, None]] = 0
                acc = float((pv.argmax(1) == d[t]["val"]["y"]).mean())
                if best is None or acc > best[0]:
                    best = (acc, C, clf)
            acc, C, clf = best
            pt = np.zeros((len(z["test"]), Q.K))
            pt[:, clf.classes_.astype(int)] = clf.predict_proba(z["test"])
            lp = info.logits_from_probs(pt)
            res, _ = info.model_information(lp, d[t]["test"]["y"], floors[t], n_opts=d[t]["test"]["nopt"],
                                            modes=("none", "temperature"))
            rows.append(dict(task=t, C=C, val_acc=acc, test_acc=res["acc_temp"], info_bits=res["info_bits_temp"],
                             h_floor=res["h_floor_bits"]))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(ckpt=a.ckpt, model=tag, rows=rows), indent=1))
        del net
        Q.free(device)
        print(f"[E13 retention] {a.ckpt} {tag}: " + ", ".join(f"{r['task']} {r['info_bits']:.2f}" for r in rows)
              + f" bits ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("E13_RETENTION_DONE", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["layers", "retention"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", default=None)
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--n_test_ret", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=None, help="tests only (layers: default all 2,000 test items)")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    device = models.pick_device(a.device)
    (cmd_layers if a.cmd == "layers" else cmd_retention)(a, device)


if __name__ == "__main__":
    main()
