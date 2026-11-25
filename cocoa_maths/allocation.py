import numpy as np


def pareto_options(options):
    # Sort by cost and keep each strict improvement in value.
    ordered = sorted(options, key=lambda entry: (entry[0], -entry[1]))
    best = -np.inf
    frontier = []
    for entry in ordered:
        if entry[1] > best:
            frontier.append(entry)
            best = entry[1]
    return frontier


def price_upper_bound(fronts, weights, budget, price):
    if price < 0:
        raise ValueError("The price must be nonnegative")
    return price * budget + sum(w * max(value - price * cost for cost, value, _ in front)
                                for w, front in zip(weights, fronts))
