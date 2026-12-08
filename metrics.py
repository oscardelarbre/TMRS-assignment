# Evaluation measures for the LSH step (PQ, PC, F1*) and for the final duplicates (F1).

# This function defines pair quality (i.e., the fraction of candidate pairs that are true duplicates).
def pair_quality(candidates, true_pairs):
    if len(candidates) == 0:
        return 0.0
    found = len(candidates & true_pairs)
    return found / len(candidates)


# This function defines pair completeness (i.e., the fraction of true duplicates that are among the candidate pairs).
def pair_completeness(candidates, true_pairs):
    # PC: the fraction of all true duplicates that are among the candidate pairs.
    if len(true_pairs) == 0:
        return 0.0
    found = len(candidates & true_pairs)
    return found / len(true_pairs)


# This function returns the harmonic mean of two numbers (used to calculate the F1* and F1 scores).
def harmonic_mean(x, y):
    # Return the harmonic mean 2xy / (x + y), which is 0 if both are 0.
    if x + y == 0:
        return 0.0
    return 2 * x * y / (x + y)


# This function returns the fraction of candidate pairs divided by the number of all possible pairs.
def fraction_of_comparisons(candidates, n_products):
    total_pairs = int(n_products * (n_products - 1) / 2)
    return len(candidates) / total_pairs


# This function returns the F1 score of the final duplicates (the harmonic mean of precision and recall).
def f1_score(predicted, true_pairs):
    tp = len(predicted & true_pairs)
    fp = len(predicted) - tp
    fn = len(true_pairs) - tp

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    return harmonic_mean(precision, recall)


# This function returns all measures in one dictionary.
def evaluate(candidates, predicted, true_pairs, n_products):
    # Return all measures in one dictionary.
    # candidates: the pairs from LSH. predicted: the pairs we finally call duplicates.
    pq = pair_quality(candidates, true_pairs)
    pc = pair_completeness(candidates, true_pairs)
    return {
        "PQ": pq,
        "PC": pc,
        "F1*": harmonic_mean(pq, pc),
        "F1": f1_score(predicted, true_pairs),
        "frac_comparisons": fraction_of_comparisons(candidates, n_products),
    }
