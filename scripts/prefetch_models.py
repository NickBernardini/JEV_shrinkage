"""Download model weights into the Hugging Face cache before long runs (so a run never stalls on the network).

Run:  python scripts/prefetch_models.py [model ids...]     (default: Pythia 70M-2.8B, Qwen2.5 0.5B and 1.5B)
Only config, tokenizer and weight files are fetched (safetensors when the repo has them).
"""

import sys
import time

from huggingface_hub import list_repo_files, snapshot_download

DEFAULT = ["EleutherAI/pythia-70m", "EleutherAI/pythia-160m", "EleutherAI/pythia-410m", "EleutherAI/pythia-1b",
           "EleutherAI/pythia-1.4b", "EleutherAI/pythia-2.8b", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"]


def main(names):
    for name in names:
        t0 = time.time()
        files = list_repo_files(name)
        weights = ["*.safetensors"] if any(f.endswith(".safetensors") for f in files) else ["*.bin"]
        path = snapshot_download(name, allow_patterns=["*.json", "*.txt", "tokenizer*", "*.model", *weights])
        print(f"{name}: ready in {time.time() - t0:.0f} s -> {path}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT)
