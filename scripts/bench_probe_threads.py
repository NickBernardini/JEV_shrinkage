"""Time the probe's logistic-regression fit (models.fit_probe) on synthetic features, to check the CPU thread setup.

Why: on the cluster the fit took about 1.5 min per layer for Pythia-70M on typed_noul (1,494 x 512 features), against
under a second on the Mac. Run it with different thread settings, e.g.
  OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python scripts/bench_probe_threads.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402,F401  (imported like in the real scripts: torch's own thread pool is part of the test)

from shrinklab import models  # noqa: E402

rng = np.random.default_rng(0)
n, d = 1494, 512
w = rng.normal(size=d)
x = rng.normal(size=(n + 306, d)).astype(np.float32)
y = (x @ w + rng.normal(scale=8.0, size=len(x)) > 0).astype(int)
t0 = time.time()
clf, sc, C = models.fit_probe(x[:n], y[:n], x[n:], y[n:])
print(f"threads OMP={os.environ.get('OMP_NUM_THREADS')} OPENBLAS={os.environ.get('OPENBLAS_NUM_THREADS')} "
      f"torch={torch.get_num_threads()} cpus={os.cpu_count()}: fit_probe {time.time() - t0:.1f} s (C={C})")
