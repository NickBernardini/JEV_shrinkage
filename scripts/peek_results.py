"""Quick look at E1 results while jobs are still running: test accuracy per model for each part folder.

Prompt (zero- or 5-shot): accuracy. Probe: accuracy at the layer with the best validation accuracy. Fine-tuned:
accuracy at the selected learning rate. Not an analysis (no floors, fits or bootstrap): that is analyze.py's job.

  python scripts/peek_results.py 04_experiments/E1_student_ladder/results_cluster
"""
import sys
from pathlib import Path

import pandas as pd


def short(m):
    return m.split("/")[-1].replace("pythia-", "").replace("Qwen2.5-", "q")


def peek(root):
    for p in sorted((Path(root) / "parts").iterdir()):
        out = []
        f = p / "prompt_summary.csv"
        if f.exists():
            s = pd.read_csv(f).drop_duplicates(["model", "shots"], keep="last")
            for k, g in s.groupby("shots"):
                out.append(f"  prompt k={k}: " + "  ".join(f"{short(m)} {a:.3f}" for m, a in zip(g.model, g.accuracy)))
        f = p / "probe_summary.csv"
        if f.exists():
            s = pd.read_csv(f).drop_duplicates(["model", "layer"], keep="last")
            b = s.loc[s.groupby("model", sort=False)["val_accuracy"].idxmax()]
            out.append("  probe_best: " + "  ".join(f"{short(m)} {a:.3f}" for m, a in zip(b.model, b.accuracy)))
        f = p / "finetune_summary.csv"
        if f.exists():
            s = pd.read_csv(f).drop_duplicates(["model"], keep="last")
            out.append("  finetune:   " + "  ".join(f"{short(m)} {a:.3f}" for m, a in zip(s.model, s.accuracy)))
        if out:
            print(p.name)
            print("\n".join(out))


if __name__ == "__main__":
    for r in sys.argv[1:] or ["04_experiments/E1_student_ladder/results_cluster"]:
        peek(r)
