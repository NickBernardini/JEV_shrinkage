"""E1, family 1 (general model): prompt every ladder size and read the decision from option likelihoods.

Example (Colab GPU):
  python 04_experiments/E1_student_ladder/run_prompt.py --task imdb --ladder pythia
  python 04_experiments/E1_student_ladder/run_prompt.py --task boolq --models EleutherAI/pythia-70m --shots 5
Writes results/preds/prompt/<task>/<model>[_kK].npz and appends to results/prompt_summary.csv.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from shrinklab import data, metrics, models, runner  # noqa: E402


def main(argv=None):
    cfg = runner.load_config(HERE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ladder", default=None, help="name of a ladder in config.json")
    ap.add_argument("--models", nargs="*", default=None, help="explicit model ids (overrides --ladder)")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--n_test", type=int, default=cfg["n_test"])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--skip_done", action="store_true", help="skip models already in the summary (resume)")
    ap.add_argument("--dtype", default="auto", help="auto = fp32; lower only after scripts/check_precision.py")
    a = ap.parse_args(argv)
    names = a.models or cfg["ladders"][a.ladder]
    device = models.pick_device(a.device)
    spec = data.TASKS[a.task]

    for name in names:
        if a.skip_done and runner.already_done(a.results, "prompt", a.task, name, shots=a.shots):
            print(f"[prompt] {a.task} {name} shots={a.shots}: already done, skipped")
            continue
        t0 = time.time()
        tok = models.load_tokenizer(name)
        lm = models.load_causal_lm(name, device, dtype=a.dtype)
        counts = models.count_params(lm)
        d = runner.prepare(a.task, tok, a.shots * 20 if a.shots else 0, 0, a.n_test, cfg["seed"],
                           cfg["max_field_tokens"])
        prompts = d["X_test"]
        if a.shots:  # the same k demonstrations for every test item (balanced over labels when possible)
            rng = np.random.default_rng(cfg["seed"])
            pool = d["train"]
            per = max(1, a.shots // len(spec["labels"]))
            demos = []
            for lab in range(len(spec["labels"])):
                cand = [r for r in pool if r["label"] == lab]
                demos += [cand[i] for i in rng.choice(len(cand), size=min(per, len(cand)), replace=False)]
            demos = demos[: a.shots]
            rng.shuffle(demos)
            prefix = data.few_shot_prefix(a.task, demos, tok, 128)
            prompts = [prefix + p for p in prompts]
        scores = models.option_scores(lm, tok, prompts, spec["verbalizers"], device, a.batch_size,
                                      cfg["max_length"] + (a.shots * 200 if a.shots else 0))
        probs = metrics.softmax(scores, d["n_opts_test"] if runner.variable_options(a.task) else None)
        tag = name if not a.shots else f"{name}_k{a.shots}"
        runner.save_preds(a.results, "prompt", a.task, tag, d["uid_test"], d["y_test"], probs, logits=scores)
        row = runner.score_row(a.task, "prompt", name, probs, d["y_test"], shots=a.shots,
                               params=counts["params_total"], minutes=(time.time() - t0) / 60, **counts)
        runner.append_summary(a.results, "prompt", row)
        print(f"[prompt] {a.task} {name} shots={a.shots}: acc {row['accuracy']:.3f}  ({row['minutes']:.1f} min)")
        del lm
        models.free_memory(device)


if __name__ == "__main__":
    main()
