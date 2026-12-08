# Part 1 turns each set into a short MinHash signature, so that similar sets get similar signatures.
# Part 2 finds candidate pairs by banding the signature matrix and hashing each band to a bucket.

from collections import defaultdict
from itertools import combinations

import numpy as np

# Part 1: MinHash ___________________________________________________________________________________________________

# Note: instead of real random permutations of the rows, we use hash functions h_i(r) = (a_i * r + b_i) mod p. The
# result is the signature matrix M: row i holds h_i's minhash for every column, column c is the signature of set c.

# I choose p = 2^31 - 1 as it is prime and larger than the number of rows (and a common choice for MinHash problems).
DEFAULT_PRIME = 2**31 - 1


# This function gives each distinct element (shingle or model word) a row number 0,...,R-1, in a random order.
def number_rows(sets, seed=0):
    # We first sort the elements (alphabetically) so that the shuffle is reproducible. 
    universal = sorted(set().union(*sets))
    order = np.random.default_rng(seed).permutation(len(universal))
    return {element: int(r) for element, r in zip(universal, order)}


# This function draws n random hash functions h_i(r) = (a_i * r + b_i) mod p, with 1 <= a_i < p and 0 <= b_i < p.
def random_hash_params(n, p=DEFAULT_PRIME, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, p, size=n, dtype=np.int64)
    b = rng.integers(0, p, size=n, dtype=np.int64)
    return a, b, p


# This function computes the signature matrix M with the one-pass algorithm.
def minhash_signatures(column_rows, n_rows, a, b, p):
    # column_rows gives, for each product, the shingles it has
    n_hashes, n_cols = len(a), len(column_rows)

    # Step 1: the input tells us per product what shingles it has, but we want to know for each shingle, which 
    # products it has.
    cols_of_row = [[] for _ in range(n_rows)]
    for c, rows in enumerate(column_rows):
        for r in rows:
            cols_of_row[r].append(c)

    # Step 2: initialize every M(i, c) = p (which is larger than any hash value).
    M = np.full((n_hashes, n_cols), p, dtype=np.int64)

    # Step 3: compute h_i(r) for all i, and for every column with a 1 in row r set  M(i, c) := min(M(i, c), h_i(r)).
    for r in range(n_rows):
        # Derive the list of products that have this shingle
        cols = cols_of_row[r]
        if not cols:
            continue
        # Compute the hash values of this shingle for all hash functions
        h = (a * r + b) % p
        M[:, cols] = np.minimum(M[:, cols], h[:, None])
    return M

# This function puts the 3 previous functions together to compute the signature matrix M for a list of products.
def minhash(sets, n=120, seed=0, p=DEFAULT_PRIME):
    # MinHash is undefined for empty sets.
    if any(len(set) == 0 for set in sets):
        raise ValueError("MinHash is undefined for empty sets.")

    # Step 1: number the rows and write each set as the list of its row numbers.
    row_of = number_rows(sets, seed=seed)
    column_rows = [[row_of[element] for element in set] for set in sets]

    # Step 2: draw the hash functions and compute the signatures.
    a, b, p = random_hash_params(n, p=p, seed=seed)
    return minhash_signatures(column_rows, len(row_of), a, b, p)


# Part 2: LSH. Split the signature matrix M into b bands of r rows and hash each band _______________________________

# This function returns the set of candidate pairs (i, j) with i < j (i.e., columns that hash to the same bucket for 
# at least one band).
def candidate_pairs(M, b, r):

    n_rows, n_cols = M.shape

    # The b bands of r rows must cover the whole signature: b x r = n (slide 68).
    if b * r != n_rows:
        raise ValueError(f"b * r must equal the signature length n = {n_rows}")

    candidates = set()
    for band in range(b):
        # Step 1: take the r rows of M that belong to this band.
        start = band * r
        band_rows = M[start:(start + r), :]

        # Step 2: hash the part of each column in this band to a bucket.
        # The band values themselves are the bucket key, so "same bucket" means "identical in this band".
        buckets = defaultdict(list)
        for c in range(n_cols):
            key = tuple(band_rows[:, c])
            buckets[key].append(c)

        # Step 3: every two columns in the same bucket form a candidate pair.
        for cols in buckets.values():
            for i, j in combinations(cols, 2):
                candidates.add((i, j))
    return candidates


# This function returns all (b, r) with b x r = n.
def band_options(n):
    return [(n // r, r) for r in range(1, n + 1) if n % r == 0]


# This function returns the similarity where the S-curve rises steeply (i.e., t = (1/b)^(1/r)).
def threshold(b, r):
    return (1 / b) ** (1 / r)


# For every target threshold t, this function returns the (b, r) with b x r = n whose threshold is closest to t.
def bands_for_thresholds(n, targets):
    # Note: if a setting is chosen for two targets, it is only kept once.
    chosen = []
    for t in targets:
        best = None
        for b, r in band_options(n):
            if best is None or abs(threshold(b, r) - t) < abs(threshold(best[0], best[1]) - t):
                best = (b, r)
        if best not in chosen:
            chosen.append(best)
    return chosen
