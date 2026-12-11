"""Choose the fine-tuning recipe for the E1 decision curve from cluster/ft_diag.sbatch's results.

Rule (fixed on 2026-11-21 at 21:25, before the diagnostic had finished; LAB_LOG):
  1. score of a recipe = mean validation accuracy, at its selected learning rate, over the four cells
     (Pythia-70M and Pythia-160M x typed_noul and IMDB); only recipes with all four cells compete;
  2. the highest score wins. Test accuracies are reported but never used to choose;
  3. learning-rate grid for the main runs: three values a factor 2 apart, centred on the winner's selected learning
     rate for Pythia-160M (geometric mean over the two tasks), times 768/d_model of the size class (below 200M
     parameters: x1; 200-600M, d_model 1024: x0.75; above 600M, d_model 2048: x0.375), because the largest stable
     learning rate falls roughly in proportion to width.
The linear probe stays a decision family of its own whatever wins (decision_best takes the better one per size on
validation), so this choice can only add to the decision curve.

Run from ~/JEV_shrinkage:  python cluster/pick_recipe.py
Writes results_ftdiag/ft_diag_report.md, results_ftdiag/recipe.json and results_ftdiag/ft_args.txt (the arguments
cluster/submit_ft.sh passes to run_finetune.py).
"""

import json
import math
import sys
from pathlib import Path

import pandas as pd

D = Path("04_experiments/E1_student_ladder/results_ftdiag")
VARIANTS = {  # folder: (run_finetune.py arguments, LoRA?)
    "A_random_3ep": ("--no_lp_init --epochs 3", False),
    "B_lpft_1ep": ("", False),
    "C_lpft_frozen_norms": ("--freeze_norms", False),
    "D_lpft_3ep": ("--epochs 3", False),
    "E_lpft_lora16": ("--lora_r 16", True),
}
CELLS = [(t, m) for t in ("typed_noul", "imdb") for m in ("EleutherAI/pythia-70m", "EleutherAI/pythia-160m")]
WIDTH = {"below_200M": 1.0, "below_600M": 0.75, "above_600M": 0.375}


def sig2(x):
    return float(f"{x:.2g}")


def main():
    lines = ["# Fine-tuning recipe diagnostic (cluster/ft_diag.sbatch)", "",
             "Validation / test accuracy at each recipe's selected learning rate. Probe = best layer on validation.", ""]
    pr = pd.read_csv(D / "probe" / "probe_summary.csv")
    head = "| recipe | " + " | ".join(f"{t} {m.split('-')[-1]}" for t, m in CELLS) + " | mean val | mean test |"
    lines += [head, "|" + "---|" * (len(CELLS) + 3)]
    cells = []
    for t, m in CELLS:
        s = pr[(pr.task == t) & (pr.model == m)]
        cells.append(f"{s.val_accuracy.max():.3f} / {s.loc[s.val_accuracy.idxmax(), 'accuracy']:.3f}" if len(s) else "-")
    lines.append("| linear probe (reference) | " + " | ".join(cells) + " | | |")
    scores = {}
    for v in VARIANTS:
        f = D / v / "finetune_summary.csv"
        if not f.exists():
            lines.append(f"| {v} | " + " | ".join("-" for _ in CELLS) + " | missing | |")
            continue
        s = pd.read_csv(f).drop_duplicates(["task", "model"], keep="last")
        row, vals, tests = [], [], []
        for t, m in CELLS:
            r = s[(s.task == t) & (s.model == m)]
            if len(r):
                r = r.iloc[0]
                vals.append(r.val_accuracy)
                tests.append(r.accuracy)
                before = "" if pd.isna(r.get("val_accuracy_before")) else f" (init {r.val_accuracy_before:.3f})"
                row.append(f"{r.val_accuracy:.3f} / {r.accuracy:.3f} @ {r.lr:g}{before}")
            else:
                row.append("-")
        complete = len(vals) == len(CELLS)
        if complete:
            scores[v] = sum(vals) / len(vals)
        mv = f"{sum(vals) / len(vals):.3f}" if vals else "-"
        mt = f"{sum(tests) / len(tests):.3f}" if tests else "-"
        lines.append(f"| {v} | " + " | ".join(row) + f" | {mv}{'' if complete else ' (incomplete)'} | {mt} |")
    if not scores:
        print("no complete recipe yet", file=sys.stderr)
        (D / "ft_diag_report.md").write_text("\n".join(lines) + "\n")
        return 1
    win = max(scores, key=scores.get)
    args, lora = VARIANTS[win]
    s = pd.read_csv(D / win / "finetune_summary.csv").drop_duplicates(["task", "model"], keep="last")
    lr160 = math.exp(s[s.model == "EleutherAI/pythia-160m"].lr.apply(math.log).mean())
    grid = {c: [sig2(lr160 * w / 2), sig2(lr160 * w), sig2(lr160 * w * 2)] for c, w in WIDTH.items()}
    recipe = {"variant": win, "score_mean_val": scores[win], "scores": scores, "lr_160m": lr160,
              ("lora_lr_grid" if lora else "lr_grid"): grid}
    (D / "recipe.json").write_text(json.dumps(recipe, indent=1))
    ft_args = f"{args} --grid {D / 'recipe.json'}".strip()
    (D / "ft_args.txt").write_text(ft_args + "\n")
    lines += ["", f"**Chosen: {win}** (mean validation accuracy {scores[win]:.3f}; rule in cluster/pick_recipe.py).",
              f"Learning rates for the main runs ({'LoRA' if lora else 'full fine-tuning'}): " +
              "; ".join(f"{c}: {', '.join(f'{x:g}' for x in g)}" for c, g in grid.items()),
              f"Arguments: `{ft_args}`"]
    (D / "ft_diag_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
