"""E10: Shannon entropy of the test inputs, as code lengths under every model of a ladder.

For each model and task: the code length in bits of each of the task's test inputs (its fields only, see
shrinklab/entropy.py), the bits of every token of the main (long) field, and summary rates (bits per input, per
character, per UTF-8 byte, per token). The average code length is an upper bound on the Shannon entropy H(X) of the
task's inputs; the most accurate model gives the tightest bound.

Same test items as E1 (config n_test, seed). The strings are the ones E1's Pythia models read (the long field cut
to max_field_tokens Pythia tokens), for every model of both ladders, so all models code exactly the same strings.

  python 04_experiments/E10_input_entropy/run_input_entropy.py --ladder pythia --results <dir> [--models ...]
Writes <dir>/entropy_summary.csv (one row per model and task) and <dir>/preds/entropy/<task>/<model>.npz.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from shrinklab import data, entropy, models, runner  # noqa: E402

E1 = ROOT / "04_experiments" / "E1_student_ladder"
TASKS = ["imdb", "ag_news", "boolq", "boolq_closed", "anli", "mmlu", "typed_noul", "typed_all"]
STRINGS_TOKENIZER = "EleutherAI/pythia-70m"   # all Pythia models share this tokenizer


def load_inputs(tasks, cfg, n_test, log=print):
    tok = models.load_tokenizer(STRINGS_TOKENIZER)
    out = {}
    for t in tasks:
        rows = data.load_task(t, "test", n_test, cfg["seed"])
        rend = [entropy.fields_and_spans(t, r, tok, cfg["max_field_tokens"]) for r in rows]
        for r, (text, _) in zip(rows[:20], rend[:20]):  # the strings are E1's prompts, character for character
            assert text == data.render(t, r, tok, cfg["max_field_tokens"]), (t, r["uid"])
        out[t] = (rows, rend)
        log(f"{t}: {len(rows)} test inputs")
    return out


def run_model(name, inputs, results, device, max_batch_tokens, skip_done, start="eos", log=print):
    todo = [t for t in inputs if not (skip_done and runner.already_done(results, "entropy", t, name))]
    if not todo:
        log(f"{name}: all tasks done")
        return
    tok = models.load_tokenizer(name)
    model = entropy.load_lm_exact(name, device)
    counts = models.count_params(model)
    first = f"document-start token {tok.eos_token!r} (id {tok.eos_token_id})" if start == "eos" else "nothing"
    log(f"{name}: {counts['params_total'] / 1e9:.3f}B parameters, before the prompt: {first}, device {device}, "
        f"dtype {next(model.parameters()).dtype}, attention {model.config._attn_implementation}")
    for t in todo:
        rows, rend = inputs[t]
        main_field = data.TASKS[t]["truncate_field"]
        t0 = time.time()
        tb = entropy.token_bits(model, tok, [r[0] for r in rend], device, max_batch_tokens=max_batch_tokens,
                                start=start)
        recs = [entropy.content_code_length(offs, bits, spans, main_field)
                for (ids, offs, bits), (text, spans) in zip(tb, rend)]
        sizes = np.array([entropy.field_sizes(text, spans) for text, spans in rend])
        tot = np.array([r["bits"] for r in recs])
        ntok = np.array([r["n_tokens"] for r in recs])
        main_bits = [r["main_bits"] for r in recs]
        ptr = np.concatenate([[0], np.cumsum([len(m) for m in main_bits])])
        path = Path(results) / "preds" / "entropy" / t / f"{runner.safe(name)}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, uids=np.array([r["uid"] for r in rows]), labels=np.array([r["label"] for r in rows]),
            bits=tot, n_tokens=ntok, n_chars=sizes[:, 0], n_bytes=sizes[:, 1],
            main_bits=np.concatenate(main_bits) if len(main_bits) else np.zeros(0),
            main_ends=np.concatenate([r["main_ends"] for r in recs]) if recs else np.zeros(0, dtype=np.int64),
            main_ptr=ptr, main_chars=np.array([next((e - s for f, s, e in spans if f == main_field), 0)
                                               for text, spans in rend]))
        minutes = (time.time() - t0) / 60
        row = dict(task=t, family="entropy", model=name, params_total=counts["params_total"],
                   log10N=float(np.log10(counts["params_total"])), n=len(rows),
                   bits_per_input=float(tot.mean()), bits_per_input_se=float(tot.std(ddof=1) / np.sqrt(len(tot))),
                   bits_per_char=float(tot.sum() / sizes[:, 0].sum()), bits_per_byte=float(tot.sum() / sizes[:, 1].sum()),
                   bits_per_token=float(tot.sum() / ntok.sum()), tokens_per_input=float(ntok.mean()),
                   chars_per_input=float(sizes[:, 0].mean()), bytes_per_input=float(sizes[:, 1].mean()),
                   strings_tokenizer=STRINGS_TOKENIZER, start=start, minutes=round(minutes, 2))
        runner.append_summary(results, "entropy", row)
        log(f"  {t}: {row['bits_per_input']:.1f} bits per input (SE {row['bits_per_input_se']:.1f}), "
            f"{row['bits_per_char']:.3f} bits/char, {row['bits_per_token']:.3f} bits/token, "
            f"{row['tokens_per_input']:.0f} tokens per input, {minutes:.1f} min")
    del model
    models.free_memory(device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ladder", choices=["pythia", "qwen25"], required=True)
    ap.add_argument("--models", nargs="*", default=None, help="a subset of the ladder (default: all of it)")
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--results", required=True)
    ap.add_argument("--n_test", type=int, default=None, help="default: E1's n_test (smaller only for tests)")
    ap.add_argument("--max_batch_tokens", type=int, default=8192)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip_done", action="store_true")
    ap.add_argument("--start", choices=["eos", "none"], default="eos",
                    help="what precedes the prompt: '<|endoftext|>' (default) or nothing (see shrinklab/entropy.py)")
    args = ap.parse_args()
    cfg = runner.load_config(E1)
    names = args.models or cfg["ladders"][args.ladder]
    device = models.pick_device(args.device)
    inputs = load_inputs(args.tasks, cfg, args.n_test or cfg["n_test"])
    for name in names:
        run_model(name, inputs, args.results, device, args.max_batch_tokens, args.skip_done, start=args.start)
    print("E10_RUN_DONE")


if __name__ == "__main__":
    main()
