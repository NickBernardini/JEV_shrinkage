"""Copy the final outputs of E1 (cluster runs), E3, E6, E7, E8, E9 and E10 into 06_results/, under names that say where they come from.

06_results/ holds only files made by scripts; this is the script for the experiment outputs that live elsewhere.
Run after the analyses (analyze.py, run_calibration.py, merge_results.py for E3), from the project root:
  python scripts/collect_results.py
Missing sources are reported and skipped.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "04_experiments"
TAB, FIG = ROOT / "06_results" / "tables", ROOT / "06_results" / "figures"

SOURCES = []  # (source file, destination file)
for ladder, folder in (("pythia", "results_cluster"), ("qwen", "results_cluster_qwen")):
    a = EXP / "E1_student_ladder" / folder / "analysis"
    for name in ("cross_task.md", "law_fits.csv", "matched_ratios.csv", "jev_effective_size.csv",
                 "bykind_typed_all.csv"):
        SOURCES.append((a / name, TAB / f"e1_{ladder}_{name}"))
    for f in sorted(a.glob("summary_*.md")):
        SOURCES.append((f, TAB / f"e1_{ladder}_{f.name}"))
    for f in sorted(a.glob("curves_*.png")):
        SOURCES.append((f, FIG / f"e1_{ladder}_{f.name}"))
    c = EXP / "E6_calibration" / folder
    for name in ("summary.md", "slopes.csv", "calibration.csv"):
        SOURCES.append((c / name, TAB / f"e6_{ladder}_{name}"))
SOURCES.append((EXP / "E1_student_ladder" / "results_ftdiag" / "ft_diag_report.md", TAB / "e1_finetune_recipe_test.md"))
h = EXP / "E3_decision_horizon" / "results_cluster"
SOURCES.append((h / "horizon_summary.csv", TAB / "e3_horizon_summary.csv"))
for f in sorted(h.glob("horizon_*_*.csv")):
    SOURCES.append((f, TAB / "e3_curves" / f.name))
# E8 (bits), E7 (decision depth), E9 (controls), added 2026-11-24
for ladder in ("pythia", "qwen", "qwen_instruct"):
    e8 = EXP / "E8_information" / f"results_{ladder}"
    for name in ("summary.md", "info_models.csv", "info_matched.csv", "info_matched_conservative.csv",
                 "info_complement.csv", "info_passage.csv", "output_channel.csv"):
        SOURCES.append((e8 / name, TAB / f"e8_{ladder}_{name}"))
for f in sorted((EXP / "E8_information" / "figures").glob("*.pdf")):
    SOURCES.append((f, FIG / f"e8_{f.name}"))
for lad in ("pythia", "qwen25"):
    e7 = EXP / "E7_decision_depth" / "results_cluster" / f"analysis_{lad}"
    for name in ("summary.md", "depth_table.csv", "labels_to_match.csv", "depth_matched.csv"):
        SOURCES.append((e7 / name, TAB / f"e7_{lad}_{name}"))
    for f in sorted(e7.glob("fig_*.pdf")):
        SOURCES.append((f, FIG / f"e7_{f.name}"))
e9 = EXP / "E9_controls" / "analysis"
for name in ("summary.md", "gen_vs_decision.csv", "ratios_instruct.csv", "ratios_gen.csv"):
    SOURCES.append((e9 / name, TAB / f"e9_{name}"))
# E10 (Shannon information of the inputs), added 2026-11-28
e10 = EXP / "E10_input_entropy" / "results_cluster" / "analysis"
for name in ("summary.md", "e10_bits_by_model.csv", "e10_bound.csv", "e10_length_curve.csv",
             "e10_start_conventions.csv"):
    SOURCES.append((e10 / name, TAB / (name if name.startswith("e10_") else f"e10_{name}")))
for f in sorted(e10.glob("fig_*.pdf")):
    SOURCES.append((f, FIG / f.name))

if __name__ == "__main__":
    copied, missing = 0, []
    for src, dst in SOURCES:
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
        else:
            missing.append(str(src.relative_to(ROOT)))
    print(f"copied {copied} files into 06_results/")
    if missing:
        print("missing (skipped):\n  " + "\n  ".join(missing))
