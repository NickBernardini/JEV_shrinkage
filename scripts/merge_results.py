"""Join the per-job result folders written on the cluster into one results folder that analyze.py can read.

On the cluster every job writes only to its own folder, <root>/parts/<task>_<stage> (stage = base, k5 or ft), so jobs
running at the same time never append to the same file (several nodes appending to one file on a network file
system can lose rows). This script rebuilds <root>/ from the parts:
  1. each table at a part's top level (prompt_summary.csv, probe_summary.csv, finetune_summary.csv, ...) is
     concatenated across parts into <root>/<same name>; rows that differ only in timing columns are kept once
     (the last one), which covers a model recorded twice by a requeued job;
  2. every part's preds/ tree is copied into <root>/preds/ (file names already carry family, task and model, so
     nothing collides).
Files in <root>/ that do not come from the parts (analyze.py outputs, for example) are left alone. Safe to rerun.

Run from the project root:
  python scripts/merge_results.py 04_experiments/E1_student_ladder/results_cluster
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

TIMING = ("minutes", "seconds", "time", "date")


def merge(root):
    root = Path(root)
    parts = sorted(p for p in (root / "parts").iterdir() if p.is_dir())
    tables = {}
    for p in parts:
        for f in sorted(p.glob("*.csv")):
            tables.setdefault(f.name, []).append(pd.read_csv(f).assign(_part=p.name))
        if (p / "preds").is_dir():
            shutil.copytree(p / "preds", root / "preds", dirs_exist_ok=True)
    for name, dfs in tables.items():
        df = pd.concat(dfs, ignore_index=True)
        key = [c for c in df.columns if c != "_part" and not any(t in c for t in TIMING)]
        before = len(df)
        df = df.drop_duplicates(subset=key, keep="last")
        df.to_csv(root / name, index=False)
        print(f"{name}: {len(df)} rows from {len(dfs)} parts" + (f" ({before - len(df)} repeats dropped)" if before > len(df) else ""))
    (root / "merged_from.txt").write_text("\n".join(p.name for p in parts) + "\n")


if __name__ == "__main__":
    for r in sys.argv[1:] or ["04_experiments/E1_student_ladder/results_cluster"]:
        merge(r)
