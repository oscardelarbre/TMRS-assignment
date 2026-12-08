# Diagnostics of the data, the representations, MSM and the comparison of the methods.
# Part 1 looks at the data (attributes per shop, duplicates that can never be found, the model IDs), Part 2 at how
# similar true duplicates are in each LSH representation, Part 3 at MSM (TMWM conflicts and the selected parameters),
# Part 4 at the selected shingle settings, and Part 5 tests the differences between the methods over the bootstraps.
# Run from the project root (after run_msm_all_pairs.py, run_shingles_msm.py and run_msmp.py):
#     python3 analysis/diagnostics.py

import csv
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

# Make the project folder importable.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from preprocessing import load_data, true_duplicate_pairs  # noqa: E402
from representations import represent_msmp, represent_msmp_plus, represent_msmp_plus_values, jaccard  # noqa: E402
from msm import load_components, get_brand  # noqa: E402
from run_msm_all_pairs import GAMMAS  # noqa: E402
from auc_comparison import area  # noqa: E402

RESULTS_DIR = ROOT / "results"
OUT_FILE = RESULTS_DIR / "diagnostics.txt"
# The range of the fraction of comparisons over which the methods are compared (as in auc_comparison.py).
START, END = 0.0005, 0.1
# The LSH methods to compare with ours (results file, name).
OURS = "results_shingles_MSM.csv"
OTHERS = [("results_MSMP.csv", "MSMP"), ("results_MSMP_plus.csv", "MSMP+"),
          ("results_MSMP_plus_values.csv", "MSMP+ (values)")]


def read_rows(file_name):
    with open(RESULTS_DIR / file_name, newline="") as f:
        return list(csv.DictReader(f))


# This function writes a model ID in one way: lower case, only letters and digits (e.g. LC-70LE550U -> lc70le550u).
def normalize_id(model_id):
    return re.sub(r"[^a-z0-9]", "", model_id.lower())


# Part 1: the data ___________________________________________________________________________________________________

def data_diagnostics(products, true_pairs):
    lines = ["Part 1: the data"]

    # Step 1: how many attributes each shop lists per product.
    shops = sorted({p["shop"] for p in products})
    for shop in shops:
        counts = [len(p["features"]) for p in products if p["shop"] == shop]
        lines.append(f"  {shop:<14} {len(counts):4d} products, {np.mean(counts):5.1f} attributes per product")

    # Step 2: true duplicates that MSM can never find (same shop, or brands that are known and different).
    brands = [get_brand(p) for p in products]
    same_shop = sum(products[i]["shop"] == products[j]["shop"] for i, j in true_pairs)
    diff_brand = sum(brands[i] is not None and brands[j] is not None and brands[i] != brands[j]
                     for i, j in true_pairs)
    lines.append(f"  true duplicate pairs: {len(true_pairs)}, of which from the same shop: {same_shop}, "
                 f"with conflicting brands: {diff_brand}")
    lines.append(f"  products with a detected brand: {sum(b is not None for b in brands)} of {len(products)}")

    # Step 3: model IDs that the gold standard writes in more than one way (e.g. LC70LE550U and LC-70LE550U).
    spellings = {}
    for p in products:
        spellings.setdefault(normalize_id(p["model_id"]), set()).add(p["model_id"])
    split_ids = [s for s in spellings.values() if len(s) > 1]
    missed = 0
    for i in range(len(products)):
        for j in range(i + 1, len(products)):
            a, b = products[i], products[j]
            if a["model_id"] != b["model_id"] and a["shop"] != b["shop"] \
                    and normalize_id(a["model_id"]) == normalize_id(b["model_id"]):
                missed += 1
    lines.append(f"  model IDs written in more than one way: {len(split_ids)} (e.g. {sorted(split_ids[0])}), "
                 f"giving {missed} cross-shop pairs of the same TV that count as non-duplicates")
    return lines


# Part 2: the LSH representations ____________________________________________________________________________________

def representation_diagnostics(products, true_pairs):
    lines = ["Part 2: Jaccard similarity of true duplicates in each model-word representation"]
    representations = [("MSMP", represent_msmp), ("MSMP+", represent_msmp_plus),
                       ("MSMP+ (values)", represent_msmp_plus_values)]
    for name, represent in representations:
        sets = represent(products)
        sims = [jaccard(sets[i], sets[j]) for i, j in true_pairs]
        sizes = [len(s) for s in sets]
        lines.append(f"  {name:<15} median Jaccard {np.median(sims):.2f}, average set size {np.mean(sizes):5.1f}")
    return lines


# Part 3: MSM __________________________________________________________________________________________________________

def msm_diagnostics(products, true_pairs):
    lines = ["Part 3: MSM"]

    # Step 1: TMWM conflicts on true duplicates (two title model words with the same letters but different numbers,
    # e.g. 120hz vs 240hz), which make TMWM ignore the title. Only the stored pairs (different shops) are compared.
    pairs, components = load_components(products, GAMMAS)
    dup = [(i, j) in true_pairs for i, j in pairs]
    conflicts = [c["title"][1] for c, d in zip(components, dup) if d]
    lines.append(f"  TMWM conflicts on true duplicates: {sum(conflicts)} of {len(conflicts)} "
                 f"({np.mean(conflicts):.0%})")

    # Step 2: the MSM parameters selected on the training samples (MSM on all pairs).
    rows = read_rows("results_MSM_all_pairs.csv")
    for key in ["alpha", "beta", "gamma", "mu", "epsilon"]:
        values = [float(r[key]) for r in rows]
        lines.append(f"  selected {key:<8} mean {np.mean(values):.3f}  sd {np.std(values):.3f}")
    gamma_one = sum(float(r["gamma"]) == 1.0 for r in rows)
    lines.append(f"  gamma = 1 (no key matching) in {gamma_one} of {len(rows)} bootstraps")
    lines.append(f"  test F1 of MSM on all pairs: mean {np.mean([float(r['F1']) for r in rows]):.3f}, "
                 f"precision {np.mean([float(r['precision']) for r in rows]):.3f}, "
                 f"recall {np.mean([float(r['recall']) for r in rows]):.3f}")
    return lines


# Part 4: the selected shingle settings _____________________________________________________________________________

def shingle_diagnostics():
    lines = ["Part 4: shingle length k and fraction f selected on the training samples (up to 10% of comparisons)"]
    rows = [r for r in read_rows(OURS) if float(r["frac_comparisons"]) <= END]
    for key in ["k", "max_frac"]:
        counts = Counter(r[key] for r in rows)
        shares = ", ".join(f"{value}: {n / len(rows):.0%}" for value, n in counts.most_common())
        lines.append(f"  {key:<9} {shares}")
    return lines


# Part 5: comparison of the methods over the bootstraps _____________________________________________________________

# This function returns, for one results file and measure, the AUC up to END of every bootstrap (average height).
def auc_per_bootstrap(file_name, measure):
    curves = {}
    for r in read_rows(file_name):
        curves.setdefault(int(r["bootstrap"]), []).append((float(r["frac_comparisons"]), float(r[measure])))
    return np.array([area(sorted(curves[bs]), START, END) for bs in sorted(curves)])


def significance_tests():
    lines = [f"Part 5: AUC per bootstrap up to {END:.0%} of comparisons, ours vs. the other methods",
             "  (bootstraps in which ours is higher, and the p-value of a one-sided Wilcoxon signed-rank test)"]

    # Step 1: ours vs. every other LSH method, for every measure.
    for file_name, name in OTHERS:
        cells = []
        for measure in ["PQ", "PC", "F1*", "F1"]:
            ours, other = auc_per_bootstrap(OURS, measure), auc_per_bootstrap(file_name, measure)
            p = wilcoxon(ours, other, alternative="greater").pvalue
            cells.append(f"{measure} {sum(ours > other)}/{len(ours)} (p={p:.3f})")
        lines.append(f"  vs. {name:<15} " + "   ".join(cells))

    # Step 2: the F1 AUC of every LSH method vs. the F1 of MSM on all pairs (two-sided: is there any difference?).
    msm_f1 = np.array([float(r["F1"]) for r in read_rows("results_MSM_all_pairs.csv")])
    lines.append("  F1 AUC vs. the F1 of MSM on all pairs (two-sided Wilcoxon signed-rank test)")
    for file_name, name in [(OURS, "Ours")] + OTHERS:
        auc = auc_per_bootstrap(file_name, "F1")
        p = wilcoxon(auc, msm_f1).pvalue
        lines.append(f"    {name:<15} mean {auc.mean():.3f} vs. {msm_f1.mean():.3f}, "
                     f"higher in {sum(auc > msm_f1)}/{len(auc)}, p={p:.3f}")
    return lines


def main():
    products = load_data()
    true_pairs = true_duplicate_pairs(products)

    lines = []
    for part in [data_diagnostics(products, true_pairs), representation_diagnostics(products, true_pairs),
                 msm_diagnostics(products, true_pairs), shingle_diagnostics(), significance_tests()]:
        lines += part + [""]

    # Print the report and save it.
    text = "\n".join(lines)
    print(text)
    with open(OUT_FILE, "w") as f:
        f.write(text)
    print(f"Saved to results/{OUT_FILE.name}")


if __name__ == "__main__":
    main()
