# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # How much smaller can a decision model be? A small runnable experiment
#
# 9.520/6.7910 project 00, group 13 (Nick Bernardini). This notebook is the course's
# "small runnable experiment on Colab". It runs in about 20 minutes on a free T4 GPU.
#
# **What it does**
# 1. **E0** (seconds, no GPU): shrink ratios from published GPT-3 (prompted) and T5 (fine-tuned) SuperGLUE tables.
# 2. **E1, small version**: on IMDB sentiment, three Pythia sizes (70M, 160M, 410M) are used three ways:
#    *prompted* (the general model, reading its answer from option likelihoods), *probed* (frozen model + logistic
#    regression on a hidden layer) and *fine-tuned* (backbone + 2-way head, trained on 2,000 labels).
# 3. It fits accuracy-vs-size curves and reports the shrink ratio
#    R(u) = (general size) / (decision size) at the same accuracy, with its decomposition into the output head,
#    task inference (prompt vs probe) and adaptation (probe vs fine-tune).
#
# Definitions and the argument: `02_framework/FRAMEWORK.md`. Every symbol: `02_framework/GLOSSARY.md`.

# %%
import os
import subprocess
import sys

REPO_URL = "https://github.com/NickBernardini/JEV_shrinkage.git"  # set this after pushing the folder to GitHub
if not os.path.exists("JEV_shrinkage") and not os.path.exists("shrinklab"):
    if "<your-account>" in REPO_URL:
        raise SystemExit("Set REPO_URL to the public repository, or upload JEV_shrinkage.zip and unzip it here.")
    subprocess.run(["git", "clone", "-q", REPO_URL], check=True)
if os.path.exists("JEV_shrinkage"):
    os.chdir("JEV_shrinkage")
sys.path.insert(0, os.getcwd())
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "datasets"], check=True)
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (this will be slow)")

# %% [markdown]
# ## 1. E0: published numbers only
# GPT-3 sizes 125M to 175B (prompted, Table H.1 of Brown et al. 2020) against T5 sizes 60M to 11B (fine-tuned,
# Table 14 of Raffel et al. 2020) on the eight SuperGLUE tasks.

# %%
subprocess.run([sys.executable, "04_experiments/E0_published_tables/run_e0.py"], check=True)
from IPython.display import Image, Markdown, display
display(Markdown(open("04_experiments/E0_published_tables/results/e0_summary.md").read()))
display(Image("04_experiments/E0_published_tables/results/e0_curves.png"))

# %% [markdown]
# ## 2. The output head alone: how much does dropping the vocabulary layer save?
# A decision model on the same backbone swaps the V x d unembedding for a K x d head.

# %%
from shrinklab import params
for r in params.pythia_head_table(k=2):
    print(f"{r['model']:<12} total {r['total']:>14,}   decision {r['decision_total']:>14,}   R_head = {r['R_head']:.3f}")

# %% [markdown]
# ## 3. E1, small version: IMDB, Pythia 70M / 160M / 410M, three families

# %%
OUT = "/content/e1_small"
SIZES = ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m", "EleutherAI/pythia-410m"]
E1 = "04_experiments/E1_student_ladder"


def run(script, *args):
    subprocess.run([sys.executable, f"{E1}/{script}", "--task", "imdb", "--results", OUT, *args], check=True)


run("run_prompt.py", "--models", *SIZES, "--n_test", "1000")
run("run_probe.py", "--models", *SIZES, "--n_train", "2000", "--n_val", "500", "--n_test", "1000")
run("run_finetune.py", "--models", *SIZES, "--n_train", "2000", "--n_val", "500", "--n_test", "1000",
    "--batch_size", "8")

# %%
subprocess.run([sys.executable, f"{E1}/analyze.py", "--tasks", "imdb", "--B", "200", "--results", OUT], check=True)
import pandas as pd
display(pd.read_csv(f"{OUT}/finetune_summary.csv")[["model", "params", "accuracy", "lr"]])
display(pd.read_csv(f"{OUT}/prompt_summary.csv")[["model", "params_total", "accuracy"]])
display(Markdown(open(f"{OUT}/analysis/cross_task.md").read()))
display(Image(f"{OUT}/analysis/curves_imdb.png"))

# %% [markdown]
# ## How to read the result
# * **Delta_total** is log10 of the shrink ratio at the half-way accuracy: 2.0 means the decision model is 100x
#   smaller. With only three sizes and one task the intervals are wide; the full study (E1) uses eight sizes and
#   six tasks.
# * **Delta_infer** (prompt vs probe on the same backbones): how much of the gap is the general model failing to
#   use, from a prompt, information it already holds.
# * **Delta_adapt** (probe vs fine-tune): what training the reader itself adds.
# * **Delta_head**: what is left, the effect of counting the vocabulary layer (small: see section 2).
