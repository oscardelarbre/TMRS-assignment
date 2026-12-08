# Scalable Product Duplicate Detection Using Title Shingles and LSH

Code for the paper *Scalable Product Duplicate Detection Using Title Shingles and LSH*.

Comparing all pairs of products with the Multi-component Similarity Method (MSM) is expensive. Earlier methods
(MSMP and MSMP+) therefore use locality-sensitive hashing (LSH) on model words to select candidate pairs, and only
compare those with MSM. This project replaces the model words by **character shingles of cleaned product titles**,
keeps MSM unchanged, and compares all methods under the same bootstraps, signature length and LSH settings.

## Method in short

1. **Title cleaning** (`preprocessing.py`): lower case, remove shop names and terms such as "refurbished", write units
   in one way (`55"`, `55-inch` → `55inch`), remove the screen diagonal some shops add, join hyphenated words.
2. **Representation** (`representations.py`): the set of k-shingles of the cleaned title, without the shingles that
   appear in more than a fraction f of the products. The model-word representations of MSMP and MSMP+ (and the
   "values" variant of MSMP+) are in the same file.
3. **MinHash and LSH** (`lsh.py`): signatures of n = 720 hash functions, split into b bands of r rows. The 15 (b, r)
   settings follow from the thresholds t = 0, 0.05, ..., 0.95.
4. **MSM** (`msm.py`): the similarity of van Bezu et al. (2015) and the adapted single-linkage clustering, applied
   to the candidate pairs only.

## Repository layout

```
├── data/TVs-all-merged.json      1,624 TVs from four Web shops (Amazon, Best Buy, Newegg, TheNerds)
├── preprocessing.py              loading the data, the true duplicates (same model ID), title cleaning
├── representations.py            title shingles, and the model words of MSMP and MSMP+
├── lsh.py                        MinHash and LSH
├── msm.py                        MSM (similarity and clustering)
├── metrics.py                    PQ, PC, F1* and F1
├── experiment.py                 shared set-up: bootstraps, LSH settings, shingle grid
├── run_msm_all_pairs.py          MSM on all pairs (and tuning of the MSM parameters)
├── run_shingles_msm.py           our method: LSH on title shingles + MSM
├── run_msmp.py                   MSMP, MSMP+ and the values variant of MSMP+
├── analysis/
│   ├── auc_comparison.py         area under the curves (Table 1)
│   ├── plot_results.py           the figures of the paper
│   ├── diagnostics.py            significance tests and data diagnostics
│   └── figures/                  the generated figures
└── results/                      the generated results
```

## Installation

Python 3.9 or newer.

```
pip install -r requirements.txt
```

## Reproducing the results

Run the scripts from the project root, in this order (each step uses the results of the previous ones):

```
python3 run_msm_all_pairs.py
python3 run_shingles_msm.py
python3 run_msmp.py
python3 analysis/auc_comparison.py
python3 analysis/plot_results.py
python3 analysis/diagnostics.py
```

- `run_msm_all_pairs.py` tunes the MSM parameters on the training sample of every bootstrap. These parameters are
  then reused by `run_shingles_msm.py` and `run_msmp.py`, so that the methods differ only in their candidate pairs.
- The first run computes the MSM similarity parts for all product pairs once and stores them in
  `results/msm_components.pkl` (about 25 MB, not included in the repository). Later runs load this file. The first
  run and the grid search of `run_msm_all_pairs.py` take the longest.
- All randomness is fixed: bootstrap `i` uses seed `i`, for both the train/test split and MinHash, so every script
  uses the same samples and the results are reproducible.

## Where the numbers in the paper come from

| Paper | File |
|---|---|
| Fig. 1 (PC and F1 up to 10%) | `analysis/figures/main_pc_f1.png` |
| Fig. 2 (PQ and F1* up to 10%) | `analysis/figures/appendix_pq_f1star.png` |
| Fig. 3 (all measures, full range) | `analysis/figures/appendix_values.png` |
| Table 1, AUC columns and the % differences | `results/auc_comparison.txt` |
| Table 1, highest F1 | `results/results_*.csv` (also printed by the `run_` scripts) |
| Table 3 and the p-values in Sect. 4.2 | `results/diagnostics.txt` (Part 5) |
| Data and failure analysis (attributes per shop, unreachable pairs, model IDs, Jaccard similarities, TMWM conflicts, selected k and f) | `results/diagnostics.txt` (Parts 1 to 4) |

The result files contain one row per bootstrap (and per LSH setting), with the selected parameters and the
measures on the test sample:

- `results/results_MSM_all_pairs.csv`: MSM on all pairs
- `results/results_shingles_MSM.csv`: our method
- `results/results_MSMP.csv`, `results/results_MSMP_plus.csv`, `results/results_MSMP_plus_values.csv`: the baselines

## References

- R. van Bezu et al. Multi-component similarity method for web product duplicate detection. SAC 2015.
- I. van Dam et al. Duplicate detection in web shops using LSH to reduce the number of computations. SAC 2016.
- A. Hartveld et al. An LSH-based model-words-driven product duplicate detection method. CAiSE 2018.
