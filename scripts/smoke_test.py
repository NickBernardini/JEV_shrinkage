"""Smoke test: every code path end to end, offline, in about two minutes on a laptop CPU.

Uses three tiny RANDOM GPT-NeoX models (built from a config, nothing downloaded) with the cached
distilbert-base-uncased tokenizer, and the cached IMDB dataset. Accuracies are meaningless (about 50%); the point is
that prompt -> probe -> fine-tune -> analysis -> calibration -> horizon all run and write their files.
Also checks the maths: the curve fit recovers known parameters, the head factor matches the Pythia table, metrics
behave on known inputs.

Run from the project root:  python scripts/smoke_test.py
Needs in the Hugging Face cache: distilbert-base-uncased and stanfordnlp/imdb (both are there from round 1), and
LocalLLaMA/typed-decisions (downloaded 2026-11-21) for the typed_all path (variable option sets).
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for sub in ("E1_student_ladder", "E3_decision_horizon", "E6_calibration"):
    sys.path.insert(0, str(ROOT / "04_experiments" / sub))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shrinklab import curves, data, metrics, params  # noqa: E402


def check_maths():
    x = np.log10([7e7, 1.6e8, 4e8, 1e9, 1.4e9, 2.8e9, 6.9e9, 1.2e10])
    acc = curves.logistic_acc(x, 9.2, 1.7, 0.5, 0.95)
    f = curves.fit_logistic(x, acc, 0.5, 0.95)
    assert abs(f["m"] - 9.2) < 1e-3 and abs(f["s"] - 1.7) < 1e-3, f
    g, d = dict(m=9.5, s=1.0), dict(m=7.5, s=2.0)
    D, dl = curves.shrink_params(g, d)
    assert abs(D - 2.0) < 1e-12 and abs(dl - 0.5) < 1e-12
    assert abs(curves.log10_R(0.9, g, d) - (2 + 0.5 * np.log(9))) < 1e-9
    lx, st = curves.size_at_accuracy([8, 9, 10], [0.6, 0.55, 0.8], 0.7)  # isotonic smooths the dip
    assert st == "interpolated" and 9 < lx < 10, (lx, st)
    assert curves.size_at_accuracy([8, 9], [0.6, 0.7], 0.9)[1] == "above_range"
    r = params.pythia_head_table(k=2)
    assert abs(r[0]["R_head"] - 1.577) < 1e-3 and abs(r[-1]["R_head"] - 1.022) < 1e-3
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
    y = np.array([0, 1, 1, 1])
    assert metrics.accuracy(p, y) == 0.75 and 0 <= metrics.ece(p, y) <= 1
    t = metrics.fit_temperature(np.log(np.array([[0.99, 0.01]] * 50 + [[0.01, 0.99]] * 50)), np.array([0] * 40 + [1] * 10 + [1] * 40 + [0] * 10))
    assert t > 1.0, t  # 80%-accurate answers stated at 99% are overconfident
    print("maths checks passed")


def build_tiny_models(tmp):
    from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    paths = []
    for name, (h, layers) in dict(tiny_a=(32, 2), tiny_b=(64, 2), tiny_c=(96, 4)).items():
        cfg = GPTNeoXConfig(vocab_size=tok.vocab_size, hidden_size=h, num_hidden_layers=layers, num_attention_heads=4,
                            intermediate_size=2 * h, max_position_embeddings=1024)
        model = GPTNeoXForCausalLM(cfg)
        out = Path(tmp) / name
        model.save_pretrained(out)
        tok.save_pretrained(out)
        paths.append(str(out))
    return paths


def main():
    check_maths()
    tmp = tempfile.mkdtemp(prefix="shrink_smoke_")
    res = Path(tmp) / "results"
    try:
        paths = build_tiny_models(tmp)
        import run_prompt, run_probe, run_finetune, analyze, run_calibration, run_horizon  # noqa: E401
        common = ["--task", "imdb", "--device", "cpu", "--results", str(res)]
        run_prompt.main(common + ["--models", *paths, "--n_test", "48"])
        run_prompt.main(common + ["--models", paths[0], "--n_test", "48", "--shots", "2"])
        run_probe.main(common + ["--models", *paths, "--n_train", "64", "--n_val", "32", "--n_test", "48"])
        run_finetune.main(common + ["--models", *paths, "--n_train", "64", "--n_val", "32", "--n_test", "48",
                                    "--save_dir", str(Path(tmp) / "ckpt")])
        analyze.main(["--tasks", "imdb", "--B", "20", "--results", str(res)])
        # typed-decisions, all question types: options A-E masked per question, per-question floor, per-type table
        common_t = ["--task", "typed_all", "--device", "cpu", "--results", str(res)]
        run_prompt.main(common_t + ["--models", *paths, "--n_test", "48"])
        run_probe.main(common_t + ["--models", *paths, "--n_train", "64", "--n_val", "32", "--n_test", "48"])
        run_finetune.main(common_t + ["--models", *paths, "--n_train", "64", "--n_val", "32", "--n_test", "48"])
        analyze.main(["--tasks", "typed_all", "--B", "10", "--results", str(res)])
        z = np.load(res / "preds" / "finetune" / "typed_all" / f"{paths[0].replace('/', '__')}.npz")
        rows = data.load_task("typed_all", "test", 48)
        n_opt = np.array([r["n_options"] for r in rows])
        leak = sum(z["probs"][i, n_opt[i]:].sum() for i in range(len(rows)))
        assert leak < 1e-9, f"probability on options a question does not have: {leak}"
        assert set(pd.read_csv(res / "analysis" / "law_fits.csv").task) == {"imdb", "typed_all"}  # merge works
        run_calibration.main(["--tasks", "imdb", "--B", "5", "--e1_results", str(res)])
        hz = Path(tmp) / "horizon"
        run_horizon.main(["--task", "imdb", "--model", paths[0], "--family", "prompt", "--n_test", "24",
                          "--device", "cpu", "--results", str(hz)])
        ck = Path(tmp) / "ckpt" / "imdb" / paths[2].replace("/", "__")
        run_horizon.main(["--task", "imdb", "--model", str(ck), "--family", "finetune", "--n_test", "24",
                          "--device", "cpu", "--results", str(hz)])
        expected = [res / "prompt_summary.csv", res / "probe_summary.csv", res / "finetune_summary.csv",
                    res / "analysis" / "law_fits.csv", res / "analysis" / "cross_task.md",
                    res / "analysis" / "curves_imdb.png", hz / "horizon_summary.csv",
                    res / "analysis" / "summary_typed_all.md", res / "analysis" / "bykind_typed_all.csv"]
        missing = [str(p) for p in expected if not p.exists()]
        assert not missing, f"missing outputs: {missing}"
        print(f"\nSMOKE TEST PASSED (outputs in {tmp}, deleted now)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        cal = ROOT / "04_experiments" / "E6_calibration" / "results"
        for f in ("calibration.csv", "slopes.csv", "summary.md"):  # the smoke run must not leave fake E6 results
            (cal / f).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
