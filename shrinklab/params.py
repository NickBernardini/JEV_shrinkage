"""Model ladders and the output-head factor R_head.

Pythia counts are copied from the EleutherAI model card (checked 2026-11-21): all eight sizes saw the same
299.9B tokens of the Pile in the same order. Pythia's input and output embeddings are separate matrices of equal
size, so unembedding = (total - non_embedding) / 2. Other families are counted at runtime
(shrinklab.models.count_params), never typed in by hand.
"""

PYTHIA = {  # HF id: (total params, non-embedding params, d_model, layers)
    "EleutherAI/pythia-70m": (70_426_624, 18_915_328, 512, 6),
    "EleutherAI/pythia-160m": (162_322_944, 85_056_000, 768, 12),
    "EleutherAI/pythia-410m": (405_334_016, 302_311_424, 1024, 24),
    "EleutherAI/pythia-1b": (1_011_781_632, 805_736_448, 2048, 16),
    "EleutherAI/pythia-1.4b": (1_414_647_808, 1_208_602_624, 2048, 24),
    "EleutherAI/pythia-2.8b": (2_775_208_960, 2_517_652_480, 2560, 32),
    "EleutherAI/pythia-6.9b": (6_857_302_016, 6_444_163_072, 4096, 32),
    "EleutherAI/pythia-12b": (11_846_072_320, 11_327_027_200, 5120, 36),
}

# A second, stronger ladder for knowledge tasks where Pythia stays at chance. Sizes are read at runtime.
QWEN25_BASE = ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-14B"]


def pythia_unembedding(name: str) -> int:
    total, nonemb, _, _ = PYTHIA[name]
    return (total - nonemb) // 2


def head_factor(total: int, unembedding: int, d_model: int, k: int, tied: bool = False) -> float:
    """R_head = N_general / N_decision for the SAME backbone.

    A decision model replaces the V x d output layer (the unembedding) by a K-way linear head (K x d + K biases).
    With tied embeddings the output matrix IS the input embedding, which a reader still needs, so nothing is freed.
    """
    if tied:
        return 1.0
    return total / (total - unembedding + k * d_model + k)


def pythia_head_table(k: int = 2) -> list:
    rows = []
    for name, (total, nonemb, d, layers) in PYTHIA.items():
        u = pythia_unembedding(name)
        dec = total - u + k * d + k
        rows.append(dict(model=name.split("/")[-1], total=total, non_embedding=nonemb, d_model=d, layers=layers,
                         unembedding=u, decision_total=dec, R_head=total / dec))
    return rows


if __name__ == "__main__":
    print(f"{'model':<12}{'total':>15}{'unembedding':>14}{'decision':>15}{'R_head':>8}")
    for r in pythia_head_table(k=2):
        print(f"{r['model']:<12}{r['total']:>15,}{r['unembedding']:>14,}{r['decision_total']:>15,}{r['R_head']:>8.3f}")
