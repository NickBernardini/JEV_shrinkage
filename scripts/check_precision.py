"""Check whether a lower precision gives the same answers as fp32 before using it (it often does not for Pythia).

Scores n test prompts of a task with the prompted model (option log-probabilities) in fp32 (reference) and in each
requested precision, and reports the largest log-probability difference and how many answers agree.

Run:  python scripts/check_precision.py --model EleutherAI/pythia-410m --dtypes float16 bfloat16 --n 32
      (--ref_device cpu for a reference independent of the GPU; needs RAM for the fp32 model)
Finding on 2026-11-21 (Pythia-70M, BoolQ, 16 items): fp32 on MPS = CPU (0.003); fp16 9/16 answers agree; bf16 1/16.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shrinklab import data, models  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", default="boolq")
    ap.add_argument("--dtypes", nargs="+", default=["float16", "bfloat16"])
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ref_device", default=None, help="device of the fp32 reference (default: same as --device)")
    a = ap.parse_args()
    dev = models.pick_device(a.device)
    tok = models.load_tokenizer(a.model)
    rows = data.load_task(a.task, "test", n=a.n)
    prompts = [data.render(a.task, r, tok, 384) for r in rows]
    ver = data.TASKS[a.task]["verbalizers"]

    def scores(device, dtype):
        lm = models.load_causal_lm(a.model, device, dtype=dtype)
        t = time.time()
        s = models.option_scores(lm, tok, prompts, ver, device, 8, 640)
        del lm
        models.free_memory(device)
        return s, time.time() - t

    ref, t_ref = scores(a.ref_device or dev, "float32")
    print(f"{a.model} on {a.task}, {a.n} items. reference fp32 on {a.ref_device or dev}: {t_ref:.1f}s")
    for dt in a.dtypes:
        s, t = scores(dev, dt)
        agree = int((s.argmax(1) == ref.argmax(1)).sum())
        print(f"  {dt:9s} on {dev}: max |log p diff| = {np.abs(s - ref).max():.3f}, answers agree {agree}/{a.n}, "
              f"{t:.1f}s -> {'OK' if agree == a.n and np.abs(s - ref).max() < 0.1 else 'NOT SAFE'}")


if __name__ == "__main__":
    main()
