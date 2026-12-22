import numpy as np
N_TRAIN, N_TEST, SEEDS = 100, 400, 10
def split(y, seed):
    """Same stratified-ish split for every model: 100 train rows, up to 400 test rows."""
    rng = np.random.default_rng(1000 + seed)
    while True:
        idx = rng.permutation(len(y))
        tr, te = idx[:N_TRAIN], idx[N_TRAIN:N_TRAIN + N_TEST]
        if 0 < y[tr].sum() < N_TRAIN and 0 < y[te].sum() < len(te): return tr, te
