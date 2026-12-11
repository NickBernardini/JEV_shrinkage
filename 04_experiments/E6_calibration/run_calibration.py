"""E6: honesty of probabilities along the ladder (H4), from the predictions E1 already saved. No new model runs.

For every saved prediction file: accuracy, log loss, Brier, ECE (15 bins), AUROC of confidence for correctness, and
a temperature cross-fitted on the test set (round-1 convention: fit on one half, apply to the other) with the ECE
after scaling. Then, per task and family, slopes against log10 size:
  H4 predicts that as models get smaller, ECE and the fitted temperature rise faster than the error does, while AUROC
  (ranking quality) stays nearly flat. Reported as d(metric)/d(log10 N) with paired-bootstrap 90% intervals.

Run:  python 04_experiments/E6_calibration/run_calibration.py [--tasks imdb boolq]
Writes 04_experiments/E6_calibration/results/{calibration.csv, slopes.csv, summary.md}.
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
from shrinklab import metrics  # noqa: E402
from analyze import family_points  # noqa: E402

METRICS = ["error", "ece", "ece_after_ts", "log_temperature", "auroc"]


def score_file(path, seed=0):
    z = np.load(path, allow_pickle=True)
    p, y = z["probs"], z["labels"]
    cal, t = metrics.crossfit_temperature(p, y, seed)
    s = metrics.summarize(p, y)
    return dict(error=1 - s["accuracy"], ece=s["ece"], ece_after_ts=metrics.ece(cal, y), temperature=t,
                log_temperature=float(np.log(t)), auroc=s["auroc"], log_loss=s["log_loss"], brier=s["brier"]), (p, y)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--B", type=int, default=300)
    ap.add_argument("--e1_results", default=str(ROOT / "04_experiments" / "E1_student_ladder" / "results"))
    ap.add_argument("--out", default=str(HERE / "results"), help="output folder (e.g. results_mac_pilot)")
    a = ap.parse_args(argv)
    e1 = Path(a.e1_results)
    tasks = a.tasks or sorted(set(pd.read_csv(e1 / "prompt_summary.csv").task))
    rows, slopes = [], []
    for task in tasks:
        for fam, pts in family_points(e1, task).items():
            if len(pts) < 2:  # a slope needs at least two sizes
                continue
            scored = [score_file(p) for p in pts.pred]
            x = np.log10(pts.x_total.astype(float).to_numpy())
            for m_name, (sc, _), xi in zip(pts.model, scored, x):
                rows.append(dict(task=task, family=fam, model=m_name, log10N=xi, **sc))
            # paired bootstrap of the slopes: resample items, recompute every metric for every model
            data_ = [d for _, d in scored]
            n = len(data_[0][1])
            rng = np.random.default_rng(0)
            point = {m: np.polyfit(x, [s[0][m] for s in scored], 1)[0] for m in METRICS}
            boot = {m: [] for m in METRICS}
            for _ in range(a.B):
                idx = rng.integers(0, n, n)
                vals = {m: [] for m in METRICS}
                for p, y in data_:
                    pb, yb = p[idx], y[idx]
                    cal, t = metrics.crossfit_temperature(pb, yb)
                    s = metrics.summarize(pb, yb)
                    vals["error"].append(1 - s["accuracy"])
                    vals["ece"].append(s["ece"])
                    vals["ece_after_ts"].append(metrics.ece(cal, yb))
                    vals["log_temperature"].append(np.log(t))
                    vals["auroc"].append(s["auroc"])
                for m in METRICS:
                    boot[m].append(np.polyfit(x, vals[m], 1)[0])
            for m in METRICS:
                lo, hi = np.nanpercentile(boot[m], [5, 95])
                slopes.append(dict(task=task, family=fam, metric=m, slope_per_decade=point[m], lo=lo, hi=hi))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "calibration.csv", index=False)
    sl = pd.DataFrame(slopes)
    sl.to_csv(out / "slopes.csv", index=False)
    lines = ["# E6: calibration along the ladder", "",
             "Slope = change per factor of 10 in size (negative = the metric falls as models grow).",
             "H4 expects: error slope < 0; ECE and log-temperature slopes more negative than the error slope in "
             "relative terms; AUROC slope near 0.", ""]
    for (task, fam), g in sl.groupby(["task", "family"]):
        cells = "; ".join(f"{r.metric} {r.slope_per_decade:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" for r in g.itertuples())
        lines.append(f"- {task} / {fam}: {cells}")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
