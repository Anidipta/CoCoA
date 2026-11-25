from math import log, sqrt
from itertools import combinations

import numpy as np


def pair_coverage(p, q, covariance):
    return 1 - (1 - p) * (1 - q) - covariance


def majority_three(p, covariance, third_moment):
    a, b, c = p
    ab, ac, bc = covariance
    return a*b + a*c + b*c - 2*a*b*c + (1-2*c)*ab + (1-2*b)*ac + (1-2*a)*bc - 2*third_moment


def second_order_coverage(accuracy, covariance, team):
    # Expand the probability that every agent fails and keep terms through pair covariance.
    q = 1 - accuracy
    failure = np.prod(q[list(team)])
    for a, b in combinations(team, 2):
        failure += covariance[a, b] * np.prod([q[i] for i in team if i not in (a, b)])
    lower = max(0.0, 1 - accuracy[list(team)].sum())
    upper = q[list(team)].min()
    return float(1 - np.clip(failure, lower, upper))


def covariance_and_se(x, y):
    products = (x - x.mean()) * (y - y.mean())
    return float(products.mean()), float(products.std(ddof=1) / sqrt(len(x))) if len(x) > 1 else None


def optimism_bound(candidates, sample_size, delta=.05):
    return min(1.0, sqrt(log(candidates / delta) / (2 * sample_size)))


def grouped_interval(differences, groups, repeats, rng, weights=None):
    # Resample source questions jointly across their translations.
    _, index = np.unique(groups, return_inverse=True)
    weights = np.ones(len(index)) if weights is None else np.asarray(weights)
    totals = np.bincount(index, weights=differences * weights)
    counts = np.bincount(index, weights=weights)
    if not len(totals) or repeats < 1:
        raise ValueError("Grouped bootstrap requires observations and at least one replicate")
    block_size = max(1, (1 << 18) // len(totals))
    samples = np.empty(repeats)
    for start in range(0, repeats, block_size):
        stop = min(start + block_size, repeats)
        draws = rng.integers(len(totals), size=(stop - start, len(totals)))
        samples[start:stop] = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(samples, [.025, .975]).tolist()


def holm(p_values):
    p = np.asarray(p_values)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted.tolist()


def paired_permutation(differences, groups, weights, repeats, rng):
    _, index = np.unique(groups, return_inverse=True)
    totals = np.bincount(index, weights=differences * weights)
    totals = totals[totals != 0]
    if not len(totals):
        return 1.0
    observed = abs(totals.sum())
    extreme = 0
    for _ in range(repeats):
        swapped = totals @ rng.choice([-1, 1], size=len(totals))
        extreme += abs(swapped) >= observed - 1e-12
    return (extreme + 1) / (repeats + 1)


def mutual_information(answers, labels):
    answer_patterns, x = np.unique(answers, axis=0, return_inverse=True)
    classes, y = np.unique(labels, return_inverse=True)
    x, y = x.ravel(), y.ravel()
    # Include empty cells when the last answer pattern omits label classes.
    joint = np.bincount(x * len(classes) + y, minlength=len(answer_patterns) * len(classes))
    joint = joint.reshape(len(answer_patterns), len(classes)) / len(y)
    independent = joint.sum(axis=0) * joint.sum(axis=1, keepdims=True)
    mask = joint > 0
    return float(np.sum(joint[mask] * np.log(joint[mask] / independent[mask])))


def focal_diversity(correct, team):
    # Compute the focal failure statistic separately for each failing member.
    failures = 1 - correct[:, team]
    values = []
    for i in range(len(team)):
        counts = failures[failures[:, i] == 1].sum(axis=1)
        if len(team) > 1 and len(counts):
            values.append(1 - (counts * (counts - 1)).sum() / ((len(team) - 1) * counts.sum()))
    return float(np.mean(values)) if values else 0.0
