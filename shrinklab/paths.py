"""Folder layout. Everything is relative to the project root, so the folder can be moved, zipped or cloned on Colab."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "03_data"
RAW = DATA / "raw"
PUBLISHED = RAW / "published"          # numbers copied from published tables (E0)
PROCESSED = DATA / "processed"
EXP = ROOT / "04_experiments"
RESULTS = ROOT / "06_results"
FIGS = RESULTS / "figures"
TABLES = RESULTS / "tables"

# Optional: the round-1 project (Jev's published answers, TF-IDF/DistilBERT baselines). Read-only.
ROUND1 = Path.home() / "Desktop" / "JEV"

for _p in (PROCESSED, FIGS, TABLES):
    _p.mkdir(parents=True, exist_ok=True)
