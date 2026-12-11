"""References per checkpoint in the lettered format, no training (E11/E12/E13):
  * the prompted base model, zero-shot and with balanced demonstrations (E1's rule: shots // K per answer, so 3-5
    demonstrations for shots=5), on the test (and, zero-shot, validation) items of all 8 tasks;
  * the input bits of the pretrained model, whole and cut after every depth E11 uses (the "before" of E13 item 3:
    a cut pretrained model = its first l blocks + final norm + output layer, untrained).

  python 04_experiments/E11_equal_training/run_base.py --ckpt Qwen/Qwen2.5-0.5B
Results: 04_experiments/E11_equal_training/results/<ckpt>/_base/ (records.jsonl, preds/prompt[_k5]_<task>.npz, bits/)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eqlib as Q  # noqa: E402
from run_e11 import E7  # noqa: E402
from shrinklab import data, models  # noqa: E402


def demos_prefix(task, tok, shots, seed=Q.SEED):
    """E1's demonstration rule (run_prompt.py) in the lettered format: from the first shots*20 training items (fixed
    seed), shots // K per answer (at least 1), shuffled; each demonstration ends with its answer letter."""
    pool = data.load_task(task, "train", shots * 20, seed)
    rng = np.random.default_rng(seed)
    n_lab = len(data.TASKS[task]["labels"])
    per = max(1, shots // n_lab)
    demos = []
    for lab in range(n_lab):
        cand = [r for r in pool if int(r["label"]) == lab]
        if cand:
            demos += [cand[i] for i in rng.choice(len(cand), size=min(per, len(cand)), replace=False)]
    demos = demos[:shots]
    rng.shuffle(demos)
    parts = [Q.render_lettered(task, r, tok, 128) + " " + Q.LETTERS[int(r["label"])] for r in demos]
    return "\n\n".join(parts) + "\n\n", len(demos)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", nargs="*", default=Q.TASKS8)
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--n_val", type=int, default=None)
    ap.add_argument("--n_test", type=int, default=None)
    ap.add_argument("--bits_n", type=int, default=Q.BITS_N)
    ap.add_argument("--no_bits", action="store_true")
    ap.add_argument("--max_batch_tokens", type=int, default=8192)
    a = ap.parse_args(argv)
    device = models.pick_device(a.device)
    out = Path(a.results) / Q.safe(a.ckpt) / "_base"
    rec = Q.Records(out)
    log = lambda *s: print(f"[base {Q.safe(a.ckpt)}]", *s, flush=True)  # noqa: E731
    tok = Q.load_tok(a.ckpt)
    lm = Q.load_lm(a.ckpt, device)
    size = models.count_params(lm)["params_total"]
    net = Q.LMR(lm, Q.letter_ids(tok)).to(device)
    L = Q.n_blocks_of(lm)
    for task in a.tasks:
        for shots in (0, a.shots):
            tag = f"prompt_{task}" if shots == 0 else f"prompt_k{shots}_{task}"
            if rec.find(step="prompt", task=task, shots=shots):
                continue
            t0 = time.time()
            te = Q.items(task, "test", tok, a.n_test)
            extra, ml, n_demos = {}, Q.MAX_LEN, 0
            if shots:
                prefix, n_demos = demos_prefix(task, tok, shots)
                X = [prefix + x for x in te["X"]]
                ml = Q.MAX_LEN + shots * 200
            else:
                X = te["X"]
                va = Q.items(task, "val", tok, a.n_val)
                vs = Q.predict(net, tok, va["X"], device, bs=16)
                extra = dict(val_logits=vs, val_labels=va["y"], val_n_opts=va["nopt"])
            ts = Q.predict(net, tok, X, device, bs=8 if shots else 16, max_length=ml)
            Q.save_preds(out / "preds" / f"{tag}.npz", te, ts, **extra)
            row = dict(step="prompt", task=task, shots=shots, n_demos=n_demos, size=size,
                       minutes=round((time.time() - t0) / 60, 2),
                       **{f"test_{k}": v for k, v in Q.score_summary(ts, te).items()})
            rec.add(row)
            log(f"{task} shots={shots} ({n_demos} demonstrations): test accuracy {row['test_accuracy']:.3f}")
    del net, lm
    Q.free(device)
    if a.no_bits:
        log("BASE_DONE")
        return
    depths = {L, L // 4, L // 2, (3 * L) // 4}
    for p in E7.glob(f"*_{Q.safe(a.ckpt)}/depth_summary.json"):
        import json
        depths.add(int(json.loads(p.read_text())["lstar_val"]))
    for l in sorted(depths):
        tag = "base_full" if l >= L else f"base_cut{l}"
        if (out / "bits" / f"{tag}.json").exists():
            continue
        t0 = time.time()
        view = Q.load_lm(a.ckpt, device, attn="eager")
        Q.cut_blocks(view, l)
        res, arrs = Q.measure_bits(view.eval(), tok, device, n=a.bits_n, max_batch_tokens=a.max_batch_tokens)
        Q.bits_record(out, tag, res, arrs, dict(ckpt=a.ckpt, variant=tag, n_blocks=min(l, L), view="pretrained"))
        log(f"bits {tag}: " + ", ".join(f"{x['task']} {x['bits_per_char']:.3f}" for x in res if x["start"] == "eos")
            + f" bits/char ({(time.time() - t0) / 60:.1f} min)")
        del view
        Q.free(device)
    log("BASE_DONE")


if __name__ == "__main__":
    main()
