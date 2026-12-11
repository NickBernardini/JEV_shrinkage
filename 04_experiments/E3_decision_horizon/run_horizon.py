"""E3: the decision horizon. How many tokens of the input does a model need before its decision stops changing?

For n in config.json horizon_lengths, keep only the first n tokens of the task's main field (review, article,
passage, premise; the question for closed-book BoolQ and MMLU), leave everything else in place, and record
  D(n) = share of test items whose decision differs from the decision on the full input
  A(n) = accuracy with the truncated input.
Summary per (task, model): h90 = smallest n at which D(n) <= 0.10 (log-linear interpolation between grid points)
and gamma = slope of log D(n) against log n for n >= 4 (D(n) ~ n^-gamma). H3: tasks with small h90 shrink most.

Examples:
  python 04_experiments/E3_decision_horizon/run_horizon.py --task imdb --model EleutherAI/pythia-1.4b --family prompt
  python 04_experiments/E3_decision_horizon/run_horizon.py --task imdb --model /content/ckpt/imdb/EleutherAI__pythia-1.4b --family finetune
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "04_experiments" / "E1_student_ladder"))
from shrinklab import data, metrics, models, runner  # noqa: E402


def horizon_stats(lengths, D):
    lengths = np.asarray(lengths, float)
    D = np.asarray(D, float)
    h90 = float("nan")
    if D[0] <= 0.10:
        h90 = float(lengths[0])
    else:
        for j in range(1, len(D)):
            if D[j] <= 0.10:
                x0, x1 = np.log1p(lengths[j - 1]), np.log1p(lengths[j])
                h90 = float(np.expm1(x0 + (D[j - 1] - 0.10) / (D[j - 1] - D[j]) * (x1 - x0)))
                break
    m = (lengths >= 4) & (D > 0)
    gamma = float(-np.polyfit(np.log(lengths[m]), np.log(D[m]), 1)[0]) if m.sum() >= 2 else float("nan")
    return h90, gamma


def main(argv=None):
    cfg = runner.load_config(ROOT / "04_experiments" / "E1_student_ladder")
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True, help="HF id (family prompt) or a --save_dir checkpoint (finetune)")
    ap.add_argument("--family", choices=["prompt", "finetune"], required=True)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--dtype", default="auto", help="prompt family only; auto = fp32 (see scripts/check_precision.py)")
    a = ap.parse_args(argv)
    device = models.pick_device(a.device)
    spec = data.TASKS[a.task]
    rows = data.load_task(a.task, "test", a.n_test, cfg["seed"])
    # tasks whose questions have different numbers of options (typed_all): mask the options a question lacks
    nopt = (np.array([r["n_options"] for r in rows]) if runner.variable_options(a.task) else None)
    if a.family == "prompt":
        tok = models.load_tokenizer(a.model)
        lm = models.load_causal_lm(a.model, device, dtype=a.dtype)

        def decide(texts):
            return metrics.softmax(models.option_scores(lm, tok, texts, spec["verbalizers"], device, a.batch_size,
                                                        cfg["max_length"]), nopt)
    else:
        from run_finetune import load_saved
        net, tok = load_saved(a.model, device)

        def decide(texts):
            return metrics.softmax(models.predict_logits(net, tok, texts, device, max_length=cfg["max_length"]), nopt)

    y = np.array([r["label"] for r in rows])
    field = spec["truncate_field"]
    lengths_tok = [len(tok(r[field], add_special_tokens=False)["input_ids"]) for r in rows]
    full = decide([data.render(a.task, r, tok, cfg["max_field_tokens"]) for r in rows]).argmax(1)
    out = []
    for n in cfg["horizon_lengths"]:
        pred = decide([data.render(a.task, r, tok, truncate_to=n) for r in rows]).argmax(1)
        out.append(dict(n_tokens=n, disagreement=float((pred != full).mean()), accuracy=float((pred == y).mean())))
        print(f"[horizon] {a.task} n={n}: D={out[-1]['disagreement']:.3f}  A={out[-1]['accuracy']:.3f}")
    out.append(dict(n_tokens=cfg["max_field_tokens"], disagreement=0.0, accuracy=float((full == y).mean())))
    curve = pd.DataFrame(out)
    res = Path(a.results)
    res.mkdir(parents=True, exist_ok=True)
    curve.to_csv(res / f"horizon_{a.task}_{a.family}_{runner.safe(a.model)}.csv", index=False)
    h90, gamma = horizon_stats(curve.n_tokens, curve.disagreement)
    runner.append_summary(res, "horizon", dict(task=a.task, family=a.family, model=a.model, h90_tokens=h90,
                                               gamma=gamma, median_field_tokens=float(np.median(lengths_tok)),
                                               full_accuracy=float((full == y).mean()), n_test=len(rows)))
    print(f"[horizon] {a.task} {a.model}: h90 = {h90:.1f} tokens, gamma = {gamma:.2f}, "
          f"median field length {np.median(lengths_tok):.0f} tokens")


if __name__ == "__main__":
    main()
