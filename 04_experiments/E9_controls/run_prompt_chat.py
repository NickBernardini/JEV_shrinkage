"""E9 control 2, instruction-tuned prompting: are the ratios an artefact of prompting base models?

The instruction-tuned Qwen2.5 models (0.5B-14B, same sizes and architecture as E1's Qwen2.5 ladder) are prompted
through their chat format: each E1 prompt becomes the user's message, and the decision is read from the first token
of the assistant's reply. A chat reply starts on a new line, so each answer word is scored in its usual forms
(without and with a leading space, lower case and capitalised; single letters only in capitals), and the
probabilities of those forms are added: the most generous reading of the reply. 5-shot: the five solved examples E1
uses become five earlier user/assistant exchanges.

Example:  python 04_experiments/E9_controls/run_prompt_chat.py --task boolq --ladder qwen25_instruct --shots 5
Writes <results>/preds/prompt/<task>/<model>[_k5].npz (probs; logits = log of the summed probability of each answer
word's forms over the whole vocabulary) and appends to <results>/prompt_summary.csv, in E1's format, so E1's
analyze.py can read these curves next to E1's Qwen2.5 decision models.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E1 = ROOT / "04_experiments" / "E1_student_ladder"
sys.path.insert(0, str(ROOT))
from shrinklab import data, metrics, models, runner  # noqa: E402

LADDERS = {"qwen25_instruct": ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct",
                               "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-14B-Instruct"]}


def answer_forms(tok, verbalizers):
    """For each answer word, the token ids of its single-token forms (no shared ids between answers)."""
    forms = []
    for v in verbalizers:
        s = v.strip()
        cands = {s, " " + s} if len(s) == 1 else {s, s.lower(), s.capitalize(), " " + s, " " + s.lower(),
                                                    " " + s.capitalize()}
        ids = {tok(c, add_special_tokens=False)["input_ids"][0] for c in cands
               if len(tok(c, add_special_tokens=False)["input_ids"]) == 1}
        if not ids:
            raise ValueError(f"no single-token form of {v!r}")
        forms.append(sorted(ids))
    flat = [i for f in forms for i in f]
    if len(flat) != len(set(flat)):
        raise ValueError(f"answer words share a token: {forms}")
    return forms


def chat_text(tok, user_msgs, assistant_msgs):
    msgs = []
    for u, r in zip(user_msgs[:-1], assistant_msgs):
        msgs += [dict(role="user", content=u), dict(role="assistant", content=r)]
    msgs.append(dict(role="user", content=user_msgs[-1]))
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def form_scores(model, tok, texts, forms, device, batch_size, max_length):
    """log of the summed probability of each answer word's forms as the reply's first token -> (n, K)."""
    tok.padding_side = "left"
    out = np.zeros((len(texts), len(forms)))
    for i in range(0, len(texts), batch_size):
        ids, att = models._encode(tok, texts[i:i + batch_size], device, max_length)
        logp = torch.log_softmax(models._forward(model, ids, att, logits_to_keep=1).logits[:, -1, :].float(), -1)
        for k, f in enumerate(forms):
            out[i:i + len(ids), k] = torch.logsumexp(logp[:, f], -1).cpu().numpy()
        models._maybe_trim_cache(device, i // batch_size)
    return out


def main(argv=None):
    cfg = runner.load_config(E1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ladder", default="qwen25_instruct")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--n_test", type=int, default=cfg["n_test"])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--skip_done", action="store_true")
    a = ap.parse_args(argv)
    names = a.models or LADDERS[a.ladder]
    device = models.pick_device(a.device)
    spec = data.TASKS[a.task]
    vo = runner.variable_options(a.task)

    for name in names:
        if a.skip_done and runner.already_done(a.results, "prompt", a.task, name, shots=a.shots):
            print(f"[chat] {a.task} {name} shots={a.shots}: already done, skipped")
            continue
        t0 = time.time()
        tok = models.load_tokenizer(name)
        forms = answer_forms(tok, spec["verbalizers"])
        lm = models.load_causal_lm(name, device)
        counts = models.count_params(lm)
        d = runner.prepare(a.task, tok, a.shots * 20 if a.shots else 0, 0, a.n_test, cfg["seed"],
                           cfg["max_field_tokens"])
        demo_q, demo_a = [], []
        if a.shots:  # the same demonstrations as E1's run_prompt.py (same seed, same balanced draw)
            rng = np.random.default_rng(cfg["seed"])
            pool = d["train"]
            per = max(1, a.shots // len(spec["labels"]))
            demos = []
            for lab in range(len(spec["labels"])):
                cand = [r for r in pool if r["label"] == lab]
                demos += [cand[i] for i in rng.choice(len(cand), size=min(per, len(cand)), replace=False)]
            demos = demos[: a.shots]
            rng.shuffle(demos)
            demo_q = [data.render(a.task, ex, tok, 128) for ex in demos]
            demo_a = [spec["verbalizers"][ex["label"]].strip() for ex in demos]
        texts = [chat_text(tok, demo_q + [p], demo_a) for p in d["X_test"]]
        max_len = cfg["max_length"] + 128 + (a.shots * 260 if a.shots else 0)
        lengths = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts[:200]]
        if max(lengths) > max_len:
            raise ValueError(f"chat prompts up to {max(lengths)} tokens exceed max_length {max_len}")
        scores = form_scores(lm, tok, texts, forms, device, a.batch_size, max_len)
        probs = metrics.softmax(scores, d["n_opts_test"] if vo else None)
        tag = name if not a.shots else f"{name}_k{a.shots}"
        runner.save_preds(a.results, "prompt", a.task, tag, d["uid_test"], d["y_test"], probs, logits=scores)
        row = runner.score_row(a.task, "prompt", name, probs, d["y_test"], shots=a.shots,
                               params=counts["params_total"], minutes=(time.time() - t0) / 60, chat=True, **counts)
        runner.append_summary(a.results, "prompt", row)
        print(f"[chat] {a.task} {name} shots={a.shots}: acc {row['accuracy']:.3f}  ({row['minutes']:.1f} min); "
              f"answer mass {np.exp(scores).sum(1).mean():.2f}")
        del lm
        models.free_memory(device)


if __name__ == "__main__":
    main()
