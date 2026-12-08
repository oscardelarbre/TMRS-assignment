# Representations: turn each product into a set of elements (strings), which MinHash can then compare. 
# Part 1 is my representation, and part 2 the model-word representations used in MSMP and MSMP+.

import re
from collections import Counter
from preprocessing import clean_title

# Part 1: My chosen product representation (title shingles) _________________________________________________________

# This function returns the set of k-shingles of a text, i.e. all substrings of length k.
def shingles(text, k):
    # A text of k characters or fewer becomes a single shingle: the text itself.
    if len(text) <= k:
        return {text}
    return {text[i:i+k] for i in range(len(text) - k + 1)}


# This function removes elements that appear in more than a fraction max_frac of the sets.
def remove_common_shingles(sets, max_frac):
    # max_frac of 1.0 (or None) means no filtering.
    if max_frac is None or max_frac >= 1.0:
        return sets

    # Count in how many sets each element appears.
    freq = Counter(element for set in sets for element in set)
    limit = max_frac * len(sets)

    # Keep only the rare enough elements. If nothing is left, keep the original set, because MinHash cannot handle 
    # empty sets.
    filtered = []
    for set in sets:
        kept = {element for element in set if freq[element] <= limit}
        filtered.append(kept if kept else set)
    return filtered


# This function returns the set of k-shingles of the cleaned title, with common shingles removed.
def represent_title_shingles(products, k, max_frac):
    # k and max_frac are chosen per bootstrap on the training sample.
    sets = [shingles(clean_title(p["title"]), k) for p in products]
    return remove_common_shingles(sets, max_frac)

# This function returns the Jaccard similarity of two sets.
def jaccard(a, b):
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


# Part 2: MSMP and MSMP+ (model words) ______________________________________________________________________________

# Note: Our implementation of these representations differs slightly from that of the paper of MSMP and MSMP+.
# Specifically, while they set the signature length n to 50% of the number of model words, we use the same n = 720 
# for all methods. This way only the representation differs between the methods, and all methods get the same (b, r) 
# settings (b * r = n must hold, and 720 has many divisors). The difference is small: 50% of the model words would 
# give n of about 600 on this data, and n only affects the accuracy of MinHash.


# Model words in the title: words with both numeric and non-numeric characters.
TITLE_MW_RE = re.compile(r"[a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*")
# Model words in the values: a decimal number, optionally followed by letters.
VALUE_MW_RE = re.compile(r"^[0-9]+(\.[0-9]+)?[a-z]+$|^[0-9]+(\.[0-9]+)?$")

# Data cleaning of MSMP+: write the units inch and hz in one way.
INCH_RE = re.compile(r'([0-9])\s*[-]?\s*(?:"|inches|inch|in\.)')
HZ_RE = re.compile(r"([0-9])\s*[-]?\s*(?:hertz|hz)")


# This function returns the cleaned text, with the units written in one way.
def clean(text):
    text = text.lower()
    text = INCH_RE.sub(r"\1inch", text)
    text = HZ_RE.sub(r"\1hz", text)
    return text


# This function returns the model words in a title.
def title_model_words(text):
    return {w for w in text.split() if TITLE_MW_RE.fullmatch(w)}


# This function returns the model words in a value.
def value_model_words(value):
    words = set()
    for token in value.split():
        if VALUE_MW_RE.match(token):
            words.add(re.sub(r"[a-z]", "", token))
    return words


# This function gives every empty set a unique element (as MinHash cannot handle empty sets).
def non_empty(sets, products):
    for i, product in enumerate(products):
        if len(sets[i]) == 0:
            sets[i] = {f"empty:{product['id']}"}
    return sets


# This function defines the MSMP representation (i.e., the model words in the title of each product). 
# Note: MSMP uses no data cleaning, so we use the raw titles.
def represent_msmp(products):
    sets = [title_model_words(p["title"]) for p in products]
    return non_empty(sets, products)


# This function defines the MSMP+ representation 
def represent_msmp_plus(products, include_numbers=True):
    # MSMP+ (Algorithm 1 of the paper): the title model words in the title, the title model words (of any product)
    # that appear in the values, and the decimal numbers in the values. With include_numbers=False we leave out the
    # decimal numbers, which is the "Values" variant of the paper (Sect. 4.3). On our data the numbers make LSH
    # clearly worse (the shops list very different attributes), while the paper reports "only a slight change".

    # Step 1: clean the titles and values, and collect all title model words (MW_title in the paper).
    titles = [clean(p["title"]) for p in products]
    values = [[clean(v) for v in p["features"].values()] for p in products]
    all_title_mw = set()
    for title in titles:
        all_title_mw |= title_model_words(title)

    # Step 2: build the set of each product.
    sets = []
    for i in range(len(products)):
        elements = set(title_model_words(titles[i]))
        for value in values[i]:
            elements |= title_model_words(value) & all_title_mw
            if include_numbers:
                elements |= value_model_words(value)
        sets.append(elements)
    return non_empty(sets, products)


# The "Values" variant of MSMP+ (i.e., MSMP+ without the decimal numbers from the values).
def represent_msmp_plus_values(products):
    return represent_msmp_plus(products, include_numbers=False)
