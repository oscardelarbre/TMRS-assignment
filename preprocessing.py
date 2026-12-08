# This file deals with data preprocessing, that is: loading the dataset, deriving the true duplicate pairs, and
# cleaning the product titles.

import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

# Part 1: load the dataset and derive the true duplicate pairs ______________________________________________________

DEFAULT_PATH = Path(__file__).parent / "data" / "TVs-all-merged.json"


# This function loads the dataset and returns a list of dictionaries, with one dictionary per product.
def load_data(path=DEFAULT_PATH):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    # Separate the listings (currently grouped by model ID) into a list of dictionaries (one per product).
    products = []
    for model_id, listings in raw.items():
        for listing in listings:
            products.append({
                "id": len(products),
                "shop": listing["shop"],
                "title": listing["title"],
                "features": listing.get("featuresMap", {}),
                # Note that model_id will only be used for evaluation.
                "model_id": model_id,
            })
    return products


# This function returns the set of (i, j) index pairs with i < j that share the same model ID.
def true_duplicate_pairs(products):
    # First, group products by model_id.
    by_modelID = defaultdict(list)
    for i, product in enumerate(products):
        by_modelID[product["model_id"]].append(i)

    # Now, for each model_id, generate all pairs of duplicate indices (i, j) with i < j.
    pairs = set()
    for indexes in by_modelID.values():
        pairs.update(combinations(sorted(indexes), 2))
    return pairs


# This function prints a summary of the dataset.
def describe(products):
    n = len(products)
    dup_pairs = true_duplicate_pairs(products)
    total_pairs = int(n * (n - 1) / 2)

    cluster_sizes = Counter(Counter(p["model_id"] for p in products).values())
    shops = Counter(p["shop"] for p in products)
    same_shop_dups = sum(
        products[i]["shop"] == products[j]["shop"] for i, j in dup_pairs
    )

    print(f"Products:                {n}")
    print(f"Unique models:           {len(set(p['model_id'] for p in products))}")
    print(f"Products per shop:       {dict(shops)}")
    print("Models by #listings:     "
          + ", ".join(f"{k}x: {v}" for k, v in sorted(cluster_sizes.items())))
    print(f"Total possible pairs:    {total_pairs:,}")
    print(f"True duplicate pairs:    {len(dup_pairs)}")
    print(f"  of which same shop:    {same_shop_dups}")
    print(f"Duplicate pair fraction: {len(dup_pairs) / total_pairs:.6f}")


# Part 2: clean product titles, so that the same information is written the same way across shops ___________________

# This function returns the title in a standard lowercase form.
def clean_title(title):
    # Step 1: lowercase, standardise quote characters, drop broken symbols such as ™.
    t = title.lower()
    t = t.replace("”", '"').replace("“", '"').replace("″", '"')
    t = t.encode("ascii", "ignore").decode()

    # Step 2: remove shop names, "refurbished" and "open box" (as they say nothing about the product itself).
    SHOP_NOISE_RE = re.compile(r"\b(?:newegg\.com|best\s*buy|thenerds\.net|amazon\.com|refurbished|open\s*box)\b:?")
    t = SHOP_NOISE_RE.sub(" ", t)

    # Step 3: write units in one way (55" / 55-inch / 55 inches -> 55inch, and 120 Hz / 120hertz -> 120hz).
    INCH_RE = re.compile(r'(\d)\s*(?:"|-?\s*inch(?:es)?\b|in\.)')
    t = INCH_RE.sub(r"\1inch", t)
    HZ_RE = re.compile(r"(\d)\s*-?\s*(?:hz|hertz)\b")
    t = HZ_RE.sub(r"\1hz", t)

    # Step 4: remove diagonal measurements (e.g. "(54.6inch diag.)"), which every shop writes differently.
    DIAG_RE = re.compile(r"\(?\s*[\d.]+inch\s*diag(?:onal)?\.?\s*\)?")
    t = DIAG_RE.sub(" ", t)

    # Step 5: join words split by a hyphen or slash (e.g. lc-70le650u -> lc70le650u, led-lcd -> ledlcd).
    INNER_SEP_RE = re.compile(r"(?<=[a-z0-9])[-/](?=[a-z0-9])")
    t = INNER_SEP_RE.sub("", t)

    # Step 6: remove remaining punctuation and tidy up spaces.
    PUNCT_RE = re.compile(r"[^a-z0-9. ]")
    t = PUNCT_RE.sub(" ", t)
    NON_DECIMAL_DOT_RE = re.compile(r"(?<!\d)\.|\.(?!\d)")
    t = NON_DECIMAL_DOT_RE.sub(" ", t)
    SPACES_RE = re.compile(r"\s+")
    return SPACES_RE.sub(" ", t).strip()


if __name__ == "__main__":
    describe(load_data())
