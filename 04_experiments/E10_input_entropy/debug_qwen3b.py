"""Debug E10 (GPU job): Qwen2.5-3B gives far more bits than Qwen2.5-1.5B on ANLI. Recompute 40 ANLI items one at a
time (no padding) with eager and sdpa attention, compare with the batched E10 numbers, and print tokens for one item.
  sbatch --export=ALL cluster/e10_debug.sbatch"""
import math, sys
import numpy as np, torch
sys.path.insert(0, "/home/nickb9/JEV_shrinkage")
from shrinklab import data, entropy, models
from transformers import AutoModelForCausalLM
dev = "cuda" if torch.cuda.is_available() else "cpu"
models._dtype(dev)
ptok = models.load_tokenizer("EleutherAI/pythia-70m")
rows = data.load_task("anli", "test", 2000, 0)
rend = [entropy.fields_and_spans("anli", r, ptok, 384) for r in rows]
E10 = "/home/nickb9/JEV_shrinkage/04_experiments/E10_input_entropy/results_cluster/parts/qwen25_small/preds/entropy/anli"
pick = list(range(0, 2000, 50))  # 40 items
i344 = [k for k, r in enumerate(rows) if r["uid"] == "test_r2/344"][0]
for name in ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B"):
    tok = models.load_tokenizer(name)
    z = np.load(f"{E10}/{name.replace('/', '__')}.npz")
    for impl in ("eager", "sdpa"):
        m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation=impl).to(dev).eval()
        tot_single = []
        for k in pick + [i344]:
            ids, offs, bits = entropy.token_bits(m, tok, [rend[k][0]], dev)[0]
            r = entropy.content_code_length(offs, bits, rend[k][1], "evidence")
            tot_single.append(r["bits"])
        tot_single = np.array(tot_single)
        batched = z["bits"][pick + [i344]]
        print(f"{name} {impl}: 40 items one at a time: mean {tot_single[:-1].mean():.1f} bits; E10 batched mean "
              f"{batched[:-1].mean():.1f}; max |diff| {np.abs(tot_single - batched).max():.2f}; "
              f"item 344: single {tot_single[-1]:.1f}, batched {batched[-1]:.1f}", flush=True)
        ids, offs, bits = entropy.token_bits(m, tok, [rend[i344][0]], dev)[0]
        t = torch.tensor([[tok.eos_token_id] + list(ids)], device=dev)
        with torch.no_grad():
            loss = m(input_ids=t, labels=t).loss.item() / math.log(2)
        toks = tok.convert_ids_to_tokens(ids[:24])
        print(f"   HF loss {loss:.3f} bits/token vs ours {bits.mean():.3f}; first tokens:",
              " ".join(f"{a}:{b:.1f}" for a, b in zip(toks, bits[:24])), flush=True)
        del m
        torch.cuda.empty_cache()
print("DEBUG_DONE")
