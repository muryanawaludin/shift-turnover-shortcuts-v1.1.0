import pandas as pd, numpy as np
def make_folds(firm, k=5, seed=0):
    """Firm-grouped folds: firms in random order, each assigned to the currently lightest fold (balanced, seed-dependent)."""
    sz=firm.value_counts(); rng=np.random.RandomState(seed); firms=list(sz.index); rng.shuffle(firms)
    load=np.zeros(k); a={}
    for f in firms:
        j=int(np.argmin(load)); a[f]=j; load[j]+=sz[f]
    return firm.map(a).astype(int).values
