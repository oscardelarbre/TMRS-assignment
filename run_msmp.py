# This is the code for MSMP and MSMP+.
# Note: everything is the same as in run_shingles_msm.py, except for the representation used for LSH.

import csv
from pathlib import Path

from preprocessing import load_data, true_duplicate_pairs
from lsh import minhash
from metrics import evaluate
from msm import load_components, dissimilarities, pairs_in_sample, duplicates_at
from representations import represent_msmp, represent_msmp_plus, represent_msmp_plus_values
from run_msm_all_pairs import GAMMAS, EPSILONS
from experiment import bootstrap_split, N_BOOTSTRAPS, N_HASHES, LSH_SETTINGS
from run_shingles_msm import read_msm_params, run_lsh_msm

RESULTS_DIR = Path(__file__).parent / "results"


BASELINES = [
    ("MSMP", represent_msmp, "results_MSMP.csv"),
    ("MSMP+", represent_msmp_plus, "results_MSMP_plus.csv"),
    ("MSMP+ (values)", represent_msmp_plus_values, "results_MSMP_plus_values.csv"),
]


# Run LSH on the given representation, ad then MSM on every bootstrap. Return one row of results per bootstrap and 
# LSH setting. Only epsilon is tuned, because the representation has no parameters.    
def evaluate_baseline(represent, products, pairs, components, msm_params):
    rows = []
    for bs in range(N_BOOTSTRAPS):
        # Step 1: split the products (the same splits as run_shingles_msm.py) and compute the MSM dissimilarities.
        train_idx, test_idx = bootstrap_split(len(products), seed=bs)
        train = [products[i] for i in train_idx]
        test = [products[i] for i in test_idx]
        train_true, test_true = true_duplicate_pairs(train), true_duplicate_pairs(test)
        train_inside = pairs_in_sample(pairs, [p["id"] for p in train])
        test_inside = pairs_in_sample(pairs, [p["id"] for p in test])
        alpha, beta, gamma, mu = msm_params[bs]
        dissim = dissimilarities(components, alpha, beta, gamma, mu)

        # Step 2: the signature matrices of both samples, computed once and used for every (b, r).
        train_M = minhash(represent(train), n=N_HASHES, seed=bs)
        test_M = minhash(represent(test), n=N_HASHES, seed=bs)

        for b, r in LSH_SETTINGS:
            # Step 3: choose epsilon on the training sample.
            candidates, merges = run_lsh_msm(len(train), train_M, train_inside, dissim, b, r, max(EPSILONS))
            best = None
            for eps in EPSILONS:
                f1 = evaluate(candidates, duplicates_at(merges, eps), train_true, len(train))["F1"]
                if best is None or f1 > best[0]:
                    best = (f1, eps)
            train_f1, eps = best

            # Step 4: run LSH + MSM once on the test sample with this epsilon.
            candidates, merges = run_lsh_msm(len(test), test_M, test_inside, dissim, b, r, eps)
            m = evaluate(candidates, duplicates_at(merges, eps), test_true, len(test))
            rows.append({"bootstrap": bs + 1, "b": b, "r": r, "epsilon": eps,
                         "alpha": alpha, "beta": beta, "gamma": gamma, "mu": mu, "train_F1": train_f1, **m})
        print(f"  bootstrap {bs + 1} done", flush=True)
    return rows


def main():
    products = load_data()
    pairs, components = load_components(products, GAMMAS)
    msm_params = read_msm_params()

    for name, represent, file_name in BASELINES:
        print(f"{name}:")
        rows = evaluate_baseline(represent, products, pairs, components, msm_params)

        # Save all results to a csv file.
        with open(RESULTS_DIR / file_name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        # Print the average over the bootstraps for every (b, r).
        print(f"\n{name}, average over {N_BOOTSTRAPS} bootstraps (saved to {file_name}):")
        print(f"{'b':>4} {'r':>4} {'frac_comp':>10} {'PQ':>7} {'PC':>6} {'F1*':>6} {'F1':>6}")
        for b, r in LSH_SETTINGS:
            group = [row for row in rows if row["b"] == b and row["r"] == r]
            avg = {}
            for key in ["frac_comparisons", "PQ", "PC", "F1*", "F1"]:
                avg[key] = sum(row[key] for row in group) / len(group)
            print(f"{b:>4} {r:>4} {avg['frac_comparisons']:>10.4f} {avg['PQ']:>7.4f} {avg['PC']:>6.3f} "
                  f"{avg['F1*']:>6.3f} {avg['F1']:>6.3f}")
        print()


if __name__ == "__main__":
    main()
