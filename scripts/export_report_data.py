"""Export the small tables the 7-page report's figures are drawn from (07_paper/report/data/).

curves.csv  : ladder, task, family, model, log10N, acc   (prompt, prompt_k5, probe_best, finetune; test accuracy)
matched.csv : ladder, task, general, model, dec_log10N, dec_acc, log10R, bound   (best decision model per size, only
              ratios above the noise; bound '=' measured, '>' lower bound, '<' upper bound)
refs.csv    : ladder, task, floor, ceiling, jev   (floor and ceiling as used by analyze.py; Jev's published accuracy)
Run from the project root after analyze.py:  python scripts/export_report_data.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / "04_experiments" / "E1_student_ladder"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(E1))
from analyze import family_points  # noqa: E402

OUT = ROOT / "07_paper" / "report" / "data"
OUT.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(E1 / "config.json"))
short = lambda m: m.split("/")[-1].replace("pythia-", "").replace("Qwen2.5-", "")  # noqa: E731
curves, matched, refs = [], [], []
for ladder, folder in (("pythia", "results_cluster"), ("qwen", "results_cluster_qwen")):
    res = E1 / folder
    law = pd.read_csv(res / "analysis" / "law_fits.csv").set_index("task")
    mr = pd.read_csv(res / "analysis" / "matched_ratios.csv")
    for task in law.index:
        fam = family_points(res, task)
        for f in ("prompt", "prompt_k5", "probe_best", "finetune"):
            if f in fam:
                for r in fam[f].itertuples():
                    curves.append((ladder, task, f, short(r.model), round(float(np.log10(r.x_total)), 3),
                                   round(float(r.acc), 4)))
        m = mr[(mr.task == task) & (mr.decision_family == "decision_best") & mr.above_noise.astype(bool)]
        for r in m.itertuples():
            matched.append((ladder, task, r.general_family, short(r.decision_model), round(r.dec_log10N, 3),
                            round(r.dec_acc, 4), round(r.log10R, 3), r.bound))
        refs.append((ladder, task, round(law.loc[task, "floor"], 4), round(law.loc[task, "ceiling"], 4),
                     cfg["jev_reference"].get(task, "")))
pd.DataFrame(curves, columns="ladder task family model log10N acc".split()).to_csv(OUT / "curves.csv", index=False)
pd.DataFrame(matched, columns="ladder task general model dec_log10N dec_acc log10R bound".split()).to_csv(
    OUT / "matched.csv", index=False)
pd.DataFrame(refs, columns="ladder task floor ceiling jev".split()).to_csv(OUT / "refs.csv", index=False)
print(len(curves), len(matched), len(refs))
