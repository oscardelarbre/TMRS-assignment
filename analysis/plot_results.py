# Plot PQ, PC, F1* and F1 against the fraction of comparisons, averaged over the bootstraps.
# Reads the csv files made by the run_... scripts; every method that has a results file gets its own line.
# Makes the two figures of the paper: all four measures up to 10% of comparisons (main text), and over the full
# range (appendix).
# Run from the project root: python3 analysis/plot_results.py

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "analysis" / "figures"
# Methods to plot (results file results_<name>.csv, label in the legend).
METHODS = [("shingles_MSM", "Ours: title shingles + MSM"), ("MSMP", "MSMP"), ("MSMP_plus", "MSMP+"),
           ("MSMP_plus_values", "MSMP+ (values)")]

# The measures to show, one plot each.
MEASURES = [("PQ", "Pair quality"), ("PC", "Pair completeness"), ("F1*", "F1*-measure"), ("F1", "F1-measure")]

# The figures to make: (file name, largest fraction of comparisons on the x-axis).
FIGURES = [("main_results.png", 0.1), ("appendix_full_range.png", 1.0)]


def read_averages(path):
    # Read one results file and return a list of dictionaries, one per (b, r),
    # with every measure averaged over the bootstraps, sorted by fraction of comparisons.

    # Step 1: read all rows of the csv file.
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    # Step 2: group the rows by (b, r).
    groups = {}
    for row in rows:
        key = (row["b"], row["r"])
        if key not in groups:
            groups[key] = []
        groups[key].append(row)

    # Step 3: average every measure within each group.
    averages = []
    for group in groups.values():
        avg = {}
        for column in ["frac_comparisons", "PQ", "PC", "F1*", "F1"]:
            values = [float(row[column]) for row in group]
            avg[column] = sum(values) / len(values)
        averages.append(avg)

    # Step 4: sort by fraction of comparisons, so the lines are drawn from left to right.
    averages.sort(key=lambda avg: avg["frac_comparisons"])
    return averages


def make_figure(file_name, x_max):
    # Draw the four plots, with the fraction of comparisons from 0 to x_max, and save the figure.
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    axes = axes.flatten()

    for name, label in METHODS:
        path = RESULTS_DIR / f"results_{name}.csv"
        if not path.exists():
            continue
        averages = read_averages(path)
        x = [avg["frac_comparisons"] for avg in averages]

        # One line per representation in each of the four plots.
        for ax, (column, title) in zip(axes, MEASURES):
            y = [avg[column] for avg in averages]
            ax.plot(x, y, marker="o", markersize=3, label=label)

    # Reference line in the F1 plot: MSM on all pairs (run_msm_all_pairs.py, the same bootstraps as the LSH runs).
    msm_file = RESULTS_DIR / "results_MSM_all_pairs.csv"
    if msm_file.exists():
        with open(msm_file, newline="") as f:
            msm_rows = list(csv.DictReader(f))
        msm_f1 = sum(float(row["F1"]) for row in msm_rows) / len(msm_rows)
        axes[3].axhline(msm_f1, color="grey", linestyle="--", label="MSM, all pairs")
        axes[3].legend()

    for ax, (column, title) in zip(axes, MEASURES):
        ax.set_title(title)
        ax.set_xlabel("Fraction of comparisons")
        ax.set_xlim(0, x_max)
        ax.set_ylim(0, 1.05 if column == "PC" else None)
        ax.grid(True, alpha=0.3)
    axes[0].legend()
    fig.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / file_name, dpi=150)
    plt.close(fig)
    print(f"Figure saved to analysis/figures/{file_name}")


def main():
    for file_name, x_max in FIGURES:
        make_figure(file_name, x_max)


if __name__ == "__main__":
    main()
