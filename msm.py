# Multi-component Similarity Method (MSM) as described in Algorithm 1 of van Bezu et al. (2015).
# Part 1 has the string similarities, Part 2 the model words, Parts 3 and 4 the similarity of the titles and of
# the attributes, Part 5 computes these for all pairs once, and Part 6 clusters the products into duplicates.

import math
import pickle
import re
from collections import Counter
from pathlib import Path
import numpy as np

from preprocessing import clean_title

# Fixed values inside TMWM that the MSM paper does not report; we use 0.5 for all three.
TITLE_COSINE_WEIGHT = 0.5      # weight of the cosine similarity vs the average Levenshtein similarity
TITLE_MODELWORD_WEIGHT = 0.5   # weight of the model-word similarity in the final title similarity
APPROX_THRESHOLD = 0.5         # two strings are "approximately the same" if their Levenshtein distance is below 0.5
Q = 3                          # q-grams of 3 characters

CACHE_FILE = Path(__file__).parent / "results" / "msm_components.pkl"

# Model words: words with both numeric and non-numeric characters (regex of the MSMP paper, lowercase).
TITLE_MW_RE = re.compile(r"[a-z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-z0-9]*")
# Model words in attribute values: a (decimal) number, optionally followed by letters (MSMP+ definition).
VALUE_MW_RE = re.compile(r"^\d+(\.\d+)?[a-z]+$|^\d+(\.\d+)?$")

# Caches for string similarities, so every pair of strings is only compared once.
_qgram_cache = {}
_lv_cache = {}


# Part 1: string similarities (q-grams and Levenshtein) _____________________________________________________________

# This function pre-processes text as described in section 3.2: lowercase and remove commas, slashes and white space.
def normalize(text):
    return re.sub(r"[,/\s]", "", text.lower())


# Return the q-grams of the text (with how often each occurs), with q-1 dummy characters at the start and end (to 
# ensure we also account for the first and last letters).
def qgrams(text):
    padded = "#" * (Q - 1) + text + "#" * (Q - 1)
    return Counter(padded[i:i + Q] for i in range(len(padded) - Q + 1))


# Calculates the similarity of two sets of q-grams as described in Sect. 3.2: (n1 + n2 - qGramDistance) / (n1 + n2).
def qgram_sim(s1, s2):
    if (s1, s2) in _qgram_cache:
        return _qgram_cache[(s1, s2)]
    g1, g2 = qgrams(s1), qgrams(s2)
    n1, n2 = sum(g1.values()), sum(g2.values())

    # qGramDistance (i.e., the number of q-gram occurrences that the two strings do not have in common).
    distance = 0
    for gram in set(g1) | set(g2):
        distance += abs(g1[gram] - g2[gram])

    sim = (n1 + n2 - distance) / (n1 + n2)
    _qgram_cache[(s1, s2)] = sim
    return sim


# Here we compute the Levenshtein similarity (i.e., the minimum number of insertions, deletions and substitutions 
# that turn a into b).
def levenshtein(a, b):
    previous = list(range(len(b) + 1))
    # Go through each letter of a
    for i in range(1, len(a) + 1):
        current = [i]
        # For each letter of b, check if it is equal to that of a
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


# This function computes the normalized Levenshtein similarity: 1 - distance / length of the longest string.
def lv_sim(a, b):
    if (a, b) in _lv_cache:
        return _lv_cache[(a, b)]
    longest = max(len(a), len(b))
    sim = 1.0 if longest == 0 else 1 - levenshtein(a, b) / longest
    _lv_cache[(a, b)] = sim
    return sim


# This function computes the average Levenshtein similarity over a list of word pairs (weighted by word length).
def avg_lv_sim(pairs):
    total, weight = 0.0, 0
    for x, y in pairs:
        total += lv_sim(x, y) * (len(x) + len(y))
        weight += len(x) + len(y)
    if weight == 0:
        return 0.0
    return total / weight


# Part 2: model words, and preparing each product ___________________________________________________________________

# Split a model word into its non-numeric part and its numeric part, e.g. "55inch" -> ("inch", "55").
def split_model_word(mw):
    non_numeric = re.sub(r"[0-9.]", "", mw)
    numeric = re.sub(r"[^0-9.]", "", mw)
    return non_numeric, numeric


# Return the model words of one attribute value, with units removed from numbers ("27in" -> "27").
def value_model_words(value):
    words = set()
    for token in re.sub(r"[,/()]", " ", value.lower()).split():
        if TITLE_MW_RE.fullmatch(token):
            words.add(token)
        if VALUE_MW_RE.match(token):
            words.add(re.sub(r"[a-z]", "", token))
    return words


# Prepare the parts of one product that MSM compares, so they are computed only once.
def prepare(product):
    kvp = []
    for key, value in product["features"].items():
        kvp.append({"key": normalize(key), "value": normalize(value), "mw": value_model_words(value)})
    words = set(clean_title(product["title"]).split())
    model_words = [w for w in words if TITLE_MW_RE.fullmatch(w)]
    return {"kvp": kvp, "title_words": words, "title_mw": model_words}


# Part 3: title similarity (TMWM) ___________________________________________________________________________________

# TMWM is split in two for speed: title_parts does the slow work that does not depend on alpha and beta (once per
# pair, then stored), and tmwm_sim applies alpha and beta (cheap, redone for every parameter set in the grid search).

def title_parts(p1, p2):
    # Step 1: cosine similarity of the title words.
    words1, words2 = p1["title_words"], p2["title_words"]
    cosine = len(words1 & words2) / math.sqrt(len(words1) * len(words2))

    # Step 2: a conflict means two model words with approximately the same non-numeric part but a different numeric
    # part (e.g. "55inch" vs "65inch"): then the products are different.
    conflict = False
    matching = []
    for x in p1["title_mw"]:
        for y in p2["title_mw"]:
            non_num_x, num_x = split_model_word(x)
            non_num_y, num_y = split_model_word(y)
            if 1 - lv_sim(non_num_x, non_num_y) < APPROX_THRESHOLD:
                if num_x != num_y:
                    conflict = True
                else:
                    matching.append((x, y))

    # Step 3: initial similarity: weighted average of the cosine and the average Levenshtein similarity.
    all_pairs = [(x, y) for x in words1 for y in words2]
    sim = TITLE_COSINE_WEIGHT * cosine + (1 - TITLE_COSINE_WEIGHT) * avg_lv_sim(all_pairs)

    # Step 4: if some model words match (same non-numeric and same numeric part), also use their similarity.
    if len(matching) > 0:
        sim = TITLE_MODELWORD_WEIGHT * avg_lv_sim(matching) + (1 - TITLE_MODELWORD_WEIGHT) * sim
    return cosine, conflict, sim


def tmwm_sim(title, alpha, beta):
    cosine, conflict, sim = title
    if cosine > alpha:
        return 1.0
    if conflict:
        return -1
    if sim > beta:
        return sim
    return -1


# Part 4: attribute similarity and total similarity (hSim) __________________________________________________________
 
# This function compares the atttributes of two products
def kvp_parts(p1, p2, gammas):
    # Step 1: compare p1's and p2's keys and store the key pairs that score above the smallest gamma in the grid
    smallest_gamma = min(gammas)
    possible = []
    for a, kvp1 in enumerate(p1["kvp"]):
        for b, kvp2 in enumerate(p2["kvp"]):
            key_sim = qgram_sim(kvp1["key"], kvp2["key"])
            if key_sim > smallest_gamma:
                possible.append((a, b, key_sim, qgram_sim(kvp1["value"], kvp2["value"])))

    parts = {}
    for gamma in gammas:
        # Step 2: For each gamma, find which key pairs match
        sim, m, w = 0.0, 0, 0.0
        matched1, matched2 = set(), set()
        for a, b, key_sim, value_sim in possible:
            if key_sim > gamma:
                sim += key_sim * value_sim
                m += 1
                w += key_sim
                matched1.add(a)
                matched2.add(b)
        # Compute the average similarity of the matching key-value pairs (i.e., for the attributes that describe the
        # same thing, how similar are their values?)
        avg_sim = sim / w if w > 0 else 0.0

        # Step 3: Look at the attributes that matched nothing
        mw1, mw2 = set(), set()
        for a, kvp1 in enumerate(p1["kvp"]):
            if a not in matched1:
                mw1 |= kvp1["mw"]
        for b, kvp2 in enumerate(p2["kvp"]):
            if b not in matched2:
                mw2 |= kvp2["mw"]
        # Compute the fraction of these model words that both products share: common words divided by all words.
        mw_perc = len(mw1 & mw2) / len(mw1 | mw2) if len(mw1 | mw2) > 0 else 0.0

        parts[gamma] = (avg_sim, m, mw_perc)
    return parts


# This function combines the results of kvp_parts in one number, the total similarity hSim.
# Note: we keep this step separate from kvp_parts as this avoids recomputing kvp_parts for every set of 
# hyperparameter values.
def h_sim(parts, alpha, beta, gamma, mu):
    # Step 1: Look up the attribute results for this gamma, and get the title similarity for this alpha and beta.
    avg_sim, m, mw_perc = parts["kvp"][gamma]
    title_sim = tmwm_sim(parts["title"], alpha, beta)

    # Step 2: The share of attributes that matched, out of the attributes of the product with the fewest.
    min_features = parts["min_features"]
    key_share = min(m / min_features, 1.0) if min_features > 0 else 0.0

    # Step 3: if the title cannot be used, only use the attributes.
    if title_sim == -1:
        theta1 = key_share
        theta2 = 1 - theta1
        return theta1 * avg_sim + theta2 * mw_perc

    # Step 4: otherwise the title gets weight mu, and the other 1 - mu is split between the attributes as in Step 3.
    theta1 = (1 - mu) * key_share
    theta2 = 1 - mu - theta1
    return theta1 * avg_sim + theta2 * mw_perc + mu * title_sim


# Part 5: compute the parts of the similarity for all pairs once, and store them in a file __________________________

# This function returns the brand of a product in lowercase, or None if we cannot find it.
def get_brand(product):
    # Step 1: use the brand from the features, if the shop gives one (only keep the first word).
    for key in ["Brand", "Brand Name", "Brand Name:"]:
        if key in product["features"]:
            return product["features"][key].lower().split()[0]

    # Step 2: otherwise use the first word of the cleaned title, if it contains only letters, as titles usually start
    # with the brand. This skips words that contain numbers or special characters.
    words = clean_title(product["title"]).split()
    if len(words) > 0 and words[0].isalpha():
        return words[0]
    return None


# This function computes, for every pair that could be a duplicate (different shops, same brand), the parts of hSim
# that do not depend on alpha, beta and mu.
def compute_components(products, gammas):
    prepared = [prepare(p) for p in products]
    brands = [get_brand(p) for p in products]

    pairs, components = [], []
    for i in range(len(products)):
        for j in range(i + 1, len(products)):
            if products[i]["shop"] == products[j]["shop"]:
                continue
            if brands[i] is not None and brands[j] is not None and brands[i] != brands[j]:
                continue
            pairs.append((products[i]["id"], products[j]["id"]))
            components.append({
                "title": title_parts(prepared[i], prepared[j]),
                "kvp": kvp_parts(prepared[i], prepared[j], gammas),
                "min_features": min(len(prepared[i]["kvp"]), len(prepared[j]["kvp"])),
            })
    return pairs, components


# This function decides whether compute_components should run or whether we can load the results from a file.
def load_components(products, gammas):
    # "v2" is the code version (it ensures that the old saved results are not reused).
    settings = ("v2", tuple(gammas), TITLE_COSINE_WEIGHT, TITLE_MODELWORD_WEIGHT, APPROX_THRESHOLD, Q)
    if CACHE_FILE.exists():
        with open(CACHE_FILE, "rb") as f:
            saved = pickle.load(f)
        if saved["settings"] == settings:
            return saved["pairs"], saved["components"]

    pairs, components = compute_components(products, gammas)
    CACHE_FILE.parent.mkdir(exist_ok=True)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump({"settings": settings, "pairs": pairs, "components": components}, f)
    return pairs, components


# Return the dissimilarity 1 - hSim (line 43) of every stored pair, as a numpy array.
def dissimilarities(components, alpha, beta, gamma, mu):
    return np.array([1 - h_sim(parts, alpha, beta, gamma, mu) for parts in components])


# Part 6: adapted single-linkage clustering _________________________________________________________________________

# This function finds which of the stored pairs belong to one particular bootstrap sample
def pairs_in_sample(pairs, sample_ids):
    # First, create a dictionary from product id to its position in the sample
    local = {pid: i for i, pid in enumerate(sample_ids)}

    # Then, for every stored pair, check if both products are in the sample and store their positions in the sample.
    inside = []
    for k, (id1, id2) in enumerate(pairs):
        if id1 in local and id2 in local:
            i, j = local[id1], local[id2]
            inside.append((k, min(i, j), max(i, j)))
    return inside


# Return the pairs of a sample with their dissimilarity.
def edges(inside, dissim):
    return [(dissim[k], i, j) for k, i, j in inside]


# This function decides which products end up in the same group (cluster), and are therefore considered duplicates.
def cluster_merges(n, edges, max_eps):
    # Step 1: start with every product in its own cluster.
    finite = set((i, j) for _, i, j in edges)
    cluster_of = list(range(n))
    members = {i: [i] for i in range(n)}

    # Step 2: go through the pairs from small to large distance (the first pair between two clusters is their
    # smallest distance).
    merges = []
    for d, i, j in sorted(edges):
        if d > max_eps:
            break
        A, B = cluster_of[i], cluster_of[j]
        if A == B:
            continue

        # Step 3: two clusters may only merge if no pair between them has distance infinity.
        allowed = True
        for a in members[A]:
            for b in members[B]:
                if (min(a, b), max(a, b)) not in finite:
                    allowed = False
                    break
            if not allowed:
                break
        if not allowed:
            continue

        # Step 4: merge B into A, and store the new duplicate pairs with the distance of the merge.
        new_pairs =[(min(a, b), max(a, b)) for a in members[A] for b in members[B]]
        merges.append((d, new_pairs))
        for b in members[B]:
            cluster_of[b] = A
        members[A] = members[A] + members[B]
        del members[B]
    return merges


# Return the predicted duplicates for one epsilon (i.e., all pairs of the merges with a distance of at most epsilon).
def duplicates_at(merges, eps):
    predicted = set()
    for distance, new_pairs in merges:
        if distance <= eps:
            predicted.update(new_pairs)
    return predicted
