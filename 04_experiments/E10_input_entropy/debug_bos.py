"""E10 debug (GPU): does the document-start token matter? Code length of 200 ANLI and 200 IMDB test inputs with
'<|endoftext|>' first (as in E10) and with nothing first (the template's first word starts the text; it is not
counted, so the content is still coded from the template). One text at a time, no padding."""
import sys
import numpy as np, torch
sys.path.insert(0, "/home/nickb9/JEV_shrinkage")
from shrinklab import data, entropy, models
dev = "cuda"
models._dtype(dev)
ptok = models.load_tokenizer("EleutherAI/pythia-70m")
LN2 = np.log(2.0)

@torch.no_grad()
def bits_one(m, tok, text, bos):
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = list(e["input_ids"]), np.array(e["offset_mapping"])
    seq = ([tok.eos_token_id] if bos else []) + ids
    t = torch.tensor([seq], device=dev)
    lg = m(input_ids=t).logits[0, :-1].float()
    lp = (torch.logsumexp(lg, -1) - lg.gather(-1, t[0, 1:, None])[:, 0]) / LN2
    b = lp.double().cpu().numpy()
    if not bos:
        b = np.concatenate([[np.nan], b])   # the first token has no prediction (a template word, never counted)
    return offs, b

for task in ("boolq_closed", "anli", "imdb"):
    rows = data.load_task(task, "test", 2000, 0)[::10]
    rend = [entropy.fields_and_spans(task, r, ptok, 384) for r in rows]
    main = data.TASKS[task]["truncate_field"]
    for name in ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-14B",
                 "EleutherAI/pythia-1.4b", "EleutherAI/pythia-12b"):
        tok = models.load_tokenizer(name)
        m = entropy.load_lm_exact(name, dev)
        res = {}
        for bos in (True, False):
            tot = []
            for text, spans in rend:
                offs, b = bits_one(m, tok, text, bos)
                r = entropy.content_code_length(offs, b, spans, main)
                assert np.isfinite(r["bits"]), "a counted token had no prediction"
                tot.append(r["bits"])
            res[bos] = np.array(tot)
        d = res[False] - res[True]
        print(f"{task} {name}: with <|endoftext|> {res[True].mean():.1f} bits/input, without {res[False].mean():.1f} "
              f"(mean diff {d.mean():+.1f}, median {np.median(d):+.1f}, min {d.min():+.1f}, max {d.max():+.1f})", flush=True)
        del m
        torch.cuda.empty_cache()
print("DEBUG_DONE")
