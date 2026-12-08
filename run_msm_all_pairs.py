# Replication of the MSM experiment: MSM on all pairs (no LSH), the same 20 bootstraps as the other methods, a grid 
# search over the parameters on every training sample, and the results on the test sample.

import csv
import itertools
from pathlib import Path

import numpy as np

from preprocessing import load_data, true_duplicate_pairs
from experiment import bootstrap_split, N_BOOTSTRAPS
from msm import load_components, dissimilarities, pairs_in_sample, edges, cluster_merges, duplicates_at

# Settings. The MSM paper searches all parameters from 0 to 1 in steps of 0.1. To keep the running time reasonable,
# we only search alpha, beta and gamma around the values the paper selected, namely, alpha 0.6-0.7, beta always 0 
# (we also try beta 0.2 as it was selected for HSM), gamma 0.6-0.9; Sect. 4.4). mu and epsilon get the full range, 
# because the selected values of the paper vary widely.
ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
BETAS = [0.0, 0.2]
GAMMAS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
MUS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
EPSILONS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
OUT_FILE = Path(__file__).parent / "results" / "results_MSM_all_pairs.csv"


# This function returns precision, recall and F1 of the predicted duplicate pairs.
def precision_recall_f1(predicted, true_pairs):
    tp = len(predicted & true_pairs)
    precision = tp / len(predicted) if len(predicted) > 0 else 0.0
    recall = tp / len(true_pairs) if len(true_pairs) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def main():
    products = load_data()
    pairs, components = load_components(products, GAMMAS)

    # Step 1: make the bootstrap samples.
    samples = []
    for bs in range(N_BOOTSTRAPS):
        train_idx, test_idx = bootstrap_split(len(products), seed=bs)
        train = [products[i] for i in train_idx]
        test = [products[i] for i in test_idx]
        samples.append({
            "train_n": len(train), "train_true": true_duplicate_pairs(train),
            "train_inside": pairs_in_sample(pairs, [p["id"] for p in train]),
            "test_n": len(test), "test_true": true_duplicate_pairs(test),
            "test_inside": pairs_in_sample(pairs, [p["id"] for p in test]),
        })

    # Step 2: grid search on the training samples.
    best = [None] * N_BOOTSTRAPS
    grid = list(itertools.product(ALPHAS, BETAS, GAMMAS, MUS))
    for count, (alpha, beta, gamma, mu) in enumerate(grid):
        dissim = dissimilarities(components, alpha, beta, gamma, mu)
        for bs, s in enumerate(samples):
            merges = cluster_merges(s["train_n"], edges(s["train_inside"], dissim), max(EPSILONS))
            for eps in EPSILONS:
                f1 = precision_recall_f1(duplicates_at(merges, eps), s["train_true"])[2]
                if best[bs] is None or f1 > best[bs][0]:
                    best[bs] = (f1, alpha, beta, gamma, mu, eps)
        if (count + 1) % 50 == 0:
            print(f"  {count + 1} of {len(grid)} parameter sets done")

    # Step 3: run MSM once on every test sample with the best parameters of its training sample.
    rows = []
    for bs, s in enumerate(samples):
        train_f1, alpha, beta, gamma, mu, eps = best[bs]
        dissim = dissimilarities(components, alpha, beta, gamma, mu)
        merges = cluster_merges(s["test_n"], edges(s["test_inside"], dissim), eps)
        precision, recall, f1 = precision_recall_f1(duplicates_at(merges, eps), s["test_true"])
        rows.append({"bootstrap": bs + 1, "alpha": alpha, "beta": beta, "gamma": gamma, "mu": mu,
                     "epsilon": eps, "train_F1": train_f1, "precision": precision, "recall": recall, "F1": f1})

    # Step 4: save the results and print them.
    with open(OUT_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nMSM, average over {N_BOOTSTRAPS} test samples (paper: F1 0.475, precision 0.445, recall 0.512):")
    for key in ["F1", "precision", "recall"]:
        print(f"  {key:<10} {np.mean([row[key] for row in rows]):.3f}")
    print("\nBest parameters over the training samples (paper, Table 3: alpha 0.602, beta 0.000, "
          "gamma 0.756, epsilon 0.522, mu 0.650):")
    for key in ["alpha", "beta", "gamma", "epsilon", "mu"]:
        values = [row[key] for row in rows]
        print(f"  {key:<8} mean {np.mean(values):.3f}  sd {np.std(values):.3f}")
    print(f"\nResults saved to {OUT_FILE.name}")


if __name__ == "__main__":
    main()
