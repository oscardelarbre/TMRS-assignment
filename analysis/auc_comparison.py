# Compare our method (LSH on our title shingles + MSM) with the state of the art (MSMP and MSMP+) by the area under
# the curves of PC, PQ, F1* and F1 against the fraction of comparisons, as in the MSMP+ paper (Sect. 4.3-4.4).
# All methods use the same bootstraps, MinHash, LSH settings and MSM; only the LSH representation differs.
# Run from the project root (after run_msm_all_pairs.py, run_shingles_msm.py and run_msmp.py):
#     python3 analysis/auc_comparison.py

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_FILE = RESULTS_DIR / "auc_comparison.txt"

# The methods to compare (results file, name); the first one is ours.
METHODS = [
    ("results_shingles_MSM.csv", "Ours"),
    ("results_MSMP.csv", "MSMP"),
    ("results_MSMP_plus.csv", "MSMP+"),
    ("results_MSMP_plus_values.csv", "MSMP+ (values)"),
]
MEASURES = ["PC", "PQ", "F1*", "F1"]
RANGE_ENDS = [0.1]     # the areas go from the smallest fraction all methods reach to these values


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def average_curve(rows, measure):
    # Return the points (fraction of comparisons, measure) averaged over the bootstraps, one per (b, r),
    # sorted from small to large fraction.
    groups = {}
    for row in rows:
        key = (row["b"], row["r"])
        if key not in groups:
            groups[key] = []
        groups[key].append(row)
    points = []
    for group in groups.values():
        x = np.mean([float(row["frac_comparisons"]) for row in group])
        y = np.mean([float(row[measure]) for row in group])
        points.append((x, y))
    points.sort()
    return points


def area(points, start, end):
    # Area under the curve between start and end (trapezoid rule on a fine grid, with linear interpolation),
    # divided by the width of the range, so it is the average height of the curve on that range.
    xs = [x for x, _ in points]
    ys = [y for _, y in points]
    grid = np.linspace(start, end, 2001)
    heights = np.interp(grid, xs, ys)
    total = 0.0
    for i in range(len(grid) - 1):
        total += (heights[i] + heights[i + 1]) / 2 * (grid[i + 1] - grid[i])
    return total / (end - start)


def main():
    # Step 1: the end point at fraction 1, which is MSM on all pairs, the same for all methods.
    all_pairs = read_rows(RESULTS_DIR / "results_MSM_all_pairs.csv")
    end_f1 = np.mean([float(row["F1"]) for row in all_pairs])

    # Step 2: the curves of all methods that have a results file, with the end point added.
    curves = {}
    for file_name, name in METHODS:
        if not (RESULTS_DIR / file_name).exists():
            continue
        rows = read_rows(RESULTS_DIR / file_name)
        curves[name] = {}
        for measure in MEASURES:
            points = average_curve(rows, measure)
            if measure == "PC":
                points.append((1.0, 1.0))          # comparing all pairs finds every duplicate
            elif measure == "F1":
                points.append((1.0, end_f1))
            curves[name][measure] = points

    # Step 3: the areas. They start at the smallest fraction that all methods reach, so the curves are compared
    # on the same range. PQ and F1* have no end point, so their range stops where the shortest curve stops.
    names = list(curves.keys())
    ours = names[0]
    start = max(curves[name]["PC"][0][0] for name in names)
    lines = [f"Areas under the curves (average height), from fraction of comparisons {start:.4f}.",
             f"The percentage is how much larger the area of {ours} is than that of the other method.", ""]
    for range_end in RANGE_ENDS:
        lines.append(f"Fraction of comparisons up to {range_end}:")
        lines.append(f"  {'measure':<8}" + "".join(f"{name:>16}" for name in names))
        for measure in MEASURES:
            end = range_end
            if measure in ["PQ", "F1*"]:
                end = min(range_end, min(curves[name][measure][-1][0] for name in names))
            areas = [area(curves[name][measure], start, end) for name in names]
            line = f"  {measure:<8}{areas[0]:>16.4f}"
            for a in areas[1:]:
                line += f"{a:>9.4f} ({100 * (areas[0] - a) / a:+5.0f}%)"
            lines.append(line)
        lines.append("")

    # Step 4: print the table and save it.
    text = "\n".join(lines)
    print(text)
    with open(OUT_FILE, "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
