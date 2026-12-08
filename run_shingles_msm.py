# My method: LSH on the title shingles, then MSM on the candidate pairs only, for every (b, r) and every bootstrap.

import csv
from pathlib import Path

from preprocessing import load_data, true_duplicate_pairs
from lsh import candidate_pairs
from metrics import evaluate
from msm import load_components, dissimilarities, pairs_in_sample, edges, cluster_merges, duplicates_at
from run_msm_all_pairs import GAMMAS, EPSILONS
from experiment import bootstrap_split, all_signatures, N_BOOTSTRAPS, LSH_SETTINGS, K_VALUES, MAX_FRAC_VALUES

RESULTS_DIR = Path(__file__).parent / "results"
MSM_PARAMS_FILE = RESULTS_DIR / "results_MSM_all_pairs.csv"
OUT_FILE = RESULTS_DIR / "results_shingles_MSM.csv"


# This function returns, for each bootstrap, the parameters (alpha, beta, gamma, mu) selected by run_msm_all_pairs.py.
def read_msm_params():
    with open(MSM_PARAMS_FILE, newline="") as f:
        rows = list(csv.DictReader(f))
    return [(float(r["alpha"]), float(r["beta"]), float(r["gamma"]), float(r["mu"])) for r in rows]


# This function runs LSH on the signature matrix M and then MSM on the LSH candidates only.
def run_lsh_msm(n_products, M, inside, dissim, b, r, max_eps):
    candidates = candidate_pairs(M, b, r)

    # Pairs that are not candidates get dissimilarity infinity, i.e. are left out (as in MSMP).
    candidate_edges = [e for e in edges(inside, dissim) if (e[1], e[2]) in candidates]
    merges = cluster_merges(n_products, candidate_edges, max_eps)
    return candidates, merges


def main():
    products = load_data()
    pairs, components = load_components(products, GAMMAS)
    msm_params = read_msm_params()
    rows = []

    for bs in range(N_BOOTSTRAPS):
        # Step 1: split the products (the same splits as all run_... scripts) and compute the MSM dissimilarities.
        train_idx, test_idx = bootstrap_split(len(products), seed=bs)
        train = [products[i] for i in train_idx]
        test = [products[i] for i in test_idx]
        train_true, test_true = true_duplicate_pairs(train), true_duplicate_pairs(test)
        train_inside = pairs_in_sample(pairs, [p["id"] for p in train])
        test_inside = pairs_in_sample(pairs, [p["id"] for p in test])
        alpha, beta, gamma, mu = msm_params[bs]
        dissim = dissimilarities(components, alpha, beta, gamma, mu)
        print(f"Bootstrap {bs + 1}: alpha={alpha} beta={beta} gamma={gamma} mu={mu}")

        # The signature matrices of both samples, computed once and used for every (b, r).
        train_signatures = all_signatures(train, seed=bs)
        test_signatures = all_signatures(test, seed=bs)

        for b, r in LSH_SETTINGS:
            # Step 2: choose k, max_frac and epsilon on the training sample.
            best = None
            for k in K_VALUES:
                for max_frac in MAX_FRAC_VALUES:
                    M = train_signatures[(k, max_frac)][1]
                    candidates, merges = run_lsh_msm(len(train), M, train_inside, dissim, b, r, max(EPSILONS))
                    for eps in EPSILONS:
                        f1 = evaluate(candidates, duplicates_at(merges, eps), train_true, len(train))["F1"]
                        if best is None or f1 > best[0]:
                            best = (f1, k, max_frac, eps)
            train_f1, k, max_frac, eps = best

            # Step 3: run LSH + MSM once on the test sample with these settings.
            M = test_signatures[(k, max_frac)][1]
            candidates, merges = run_lsh_msm(len(test), M, test_inside, dissim, b, r, eps)
            m = evaluate(candidates, duplicates_at(merges, eps), test_true, len(test))
            rows.append({"bootstrap": bs + 1, "b": b, "r": r, "k": k, "max_frac": max_frac, "epsilon": eps,
                         "alpha": alpha, "beta": beta, "gamma": gamma, "mu": mu, "train_F1": train_f1, **m})
            print(f"  b={b:>3} r={r:>3}  k={k} max_frac={max_frac} eps={eps}  "
                  f"frac_comp={m['frac_comparisons']:.4f}  PC={m['PC']:.3f}  F1={m['F1']:.3f}")

    # Step 4: save all results to a csv file.
    with open(OUT_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved to {OUT_FILE.name}")

    # Step 5: print the average over the bootstraps for every (b, r).
    print(f"\nAverage over {N_BOOTSTRAPS} bootstraps:")
    print(f"{'b':>4} {'r':>4} {'frac_comp':>10} {'PQ':>7} {'PC':>6} {'F1*':>6} {'F1':>6}")
    for b, r in LSH_SETTINGS:
        group = [row for row in rows if row["b"] == b and row["r"] == r]
        avg = {}
        for key in ["frac_comparisons", "PQ", "PC", "F1*", "F1"]:
            avg[key] = sum(row[key] for row in group) / len(group)
        print(f"{b:>4} {r:>4} {avg['frac_comparisons']:>10.4f} {avg['PQ']:>7.4f} {avg['PC']:>6.3f} "
              f"{avg['F1*']:>6.3f} {avg['F1']:>6.3f}")


if __name__ == "__main__":
    main()
