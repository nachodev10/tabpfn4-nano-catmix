"""The one change: a 'CatMix' prior.

The stock nanoTabPFN prior dump has only smooth numeric columns. Real travel tables
(airline, airport, room type, market segment, country...) are full of CATEGORY CODES:
integers with no order. We take the same dump, the same tables, the same labels, and
turn some feature columns into unordered category codes on the fly.
"""
import numpy as np
import torch
from nano_train import PriorDumpDataLoader


def catmix(x, rng, p_cat=0.5, kmin=2, kmax=15, shuffle_codes=True):
    """x: (B, R, F) float array. Each column of each table becomes categorical with prob p_cat.
    Quantile-bin the column into k levels, then give the levels a random (unordered) integer code."""
    x = x.copy()
    B, R, F = x.shape
    for b in range(B):
        for f in range(F):
            if rng.random() < p_cat:
                k = int(rng.integers(kmin, kmax + 1))
                col = x[b, :, f]
                edges = np.quantile(col, np.linspace(0, 1, k + 1)[1:-1])
                level = np.searchsorted(edges, col)          # 0..k-1 by value
                perm = rng.permutation(k) if shuffle_codes else np.arange(k)   # ablation: keep order
                x[b, :, f] = perm[level].astype(np.float32)
    return x


class CatMixLoader(PriorDumpDataLoader):
    def __init__(self, *a, p_cat=0.5, seed=0, shuffle_codes=True, **k):
        super().__init__(*a, **k)
        self.p_cat, self.rng, self.shuffle = p_cat, np.random.default_rng(seed), shuffle_codes

    def __iter__(self):
        for batch in super().__iter__():
            x = catmix(batch["x"].cpu().numpy(), self.rng, self.p_cat, shuffle_codes=self.shuffle)
            batch["x"] = torch.from_numpy(x).to(batch["x"].device)
            yield batch
