# The set-up shared by all run_... scripts: the bootstraps, the LSH settings and the signature matrices.

import numpy as np

from representations import represent_title_shingles
from lsh import minhash, bands_for_thresholds

# These bootstraps and LSH settings are used by all run_... scripts, so every method uses the same ones.
# 20 bootstraps. Note that this is less than the 100 used in the MSMP+ paper (for computational efficiency).
N_BOOTSTRAPS = 20
# Signature length n = 720: it has many divisors, so many thresholds t can be approximated with b x r = n.
N_HASHES = 720
# As in the MSMP+ paper, we vary the LSH threshold t from 0 to 0.95 in steps of 0.05.
THRESHOLD_GRID = [i / 20 for i in range(20)]
LSH_SETTINGS = bands_for_thresholds(N_HASHES, THRESHOLD_GRID)
K_VALUES = [2, 3, 4, 5]
MAX_FRAC_VALUES = [0.5, 0.2, 0.1]


# This function defines the train/test split for every bootstrap.
def bootstrap_split(n_products, seed):
    # Draw n_products times with replacement.
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, n_products, size=n_products)

    train = sorted(set(drawn.tolist()))
    train_set = set(train)
    test = [i for i in range(n_products) if i not in train_set]
    return train, test


# This function computes the signature matrix M for each combination of k and max_frac in the grid.
def all_signatures(products, seed):
    signatures = {}
    for k in K_VALUES:
        for max_frac in MAX_FRAC_VALUES:
            sets = represent_title_shingles(products, k, max_frac)
            signatures[(k, max_frac)] = (sets, minhash(sets, n=N_HASHES, seed=seed))
    return signatures
