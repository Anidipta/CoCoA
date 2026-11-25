from itertools import combinations

import numpy as np

from cocoa.core import channels, corr_matrix
from cocoa.tool_b import solve_dp
from cocoa.tool_d import order_by_marginal
from cocoa_maths.allocation import pareto_options
from cocoa_maths.statistics import focal_diversity, mutual_information


def team_options(n, maximum):
    return [team for size in range(1, min(n, maximum) + 1)
            for team in combinations(range(n), size)]


def voters(answers, confidence=None):
    valid = answers >= 0
    agree = (answers[:, :, None] == answers[:, None, :]) & valid[:, None, :]
    weights = np.ones_like(answers) if confidence is None else confidence
    scores = (agree * weights[:, None, :]).sum(axis=2)
    scores[~valid] = -1
    return scores.argmax(axis=1), scores


def evaluate(parts, rows, option, costs, utility=None):
    ans, conf, z = parts
    team, rule, gate = option
    metric = z if utility is None else utility
    if rule == "self_consistency":
        i, = team
        a, p, correct = ans[rows, i, :gate], conf[rows, i, :gate], metric[rows, i, :gate]
        prices = np.repeat(costs[i], gate)
    else:
        a, p, correct = ans[rows][:, team, 0], conf[rows][:, team, 0], metric[rows][:, team, 0]
        prices = costs[list(team)]
    outcome = np.zeros(len(rows), dtype=bool if utility is None else float)
    used = np.zeros(len(rows))
    active = np.arange(len(rows))
    if rule == "coverage":
        score = correct.any(axis=1) if utility is None else correct.max(axis=1)
        return score, np.full(len(rows), prices.sum())
    for step in range(1, a.shape[1] + 1):
        if rule not in {"cascade", "cascade_last", "adaptive"} and step < a.shape[1]:
            continue
        weights = p[active, :step] if rule in {"weighted", "adaptive"} else None
        chosen, scores = voters(a[active, :step], weights)
        if rule == "cascade_last":
            chosen = np.full(len(active), step - 1)
            stop = np.ones(len(active), dtype=bool) if step == a.shape[1] else (
                (a[active, step-1] >= 0) & (p[active, step-1] >= gate))
        elif step == a.shape[1]:
            stop = np.ones(len(active), dtype=bool)
        elif rule == "cascade":
            chosen = np.full(len(active), step - 1)
            stop = (a[active, step-1] >= 0) & (p[active, step-1] >= gate)
        else:
            # Require two matching outputs before stopping a confidence-weighted vote.
            selected = a[active, chosen]
            support = a[active, :step] == selected[:, None]
            stop = (selected >= 0) & (support.sum(axis=1) >= 2) & (scores.max(axis=1) >= gate * p[active, :step].sum(axis=1))
        done = active[stop]
        outcome[done] = correct[done, chosen[stop]]
        used[done] = prices[:step].sum()
        active = active[~stop]
        if not len(active):
            break
    return outcome, used


def prefix_order(n, maximum, score):
    current = ()
    prefixes = []
    for _ in range(min(n, maximum)):
        winner = max((i for i in range(n) if i not in current), key=lambda i: score(current + (i,)))
        current += (winner,)
        prefixes.append(current)
    return prefixes


def generate_options(parts, cal, costs, maximum, threshold, rng, labels):
    ans, _, z = parts
    sample = z[cal, :, 0]
    accuracy = sample.mean(axis=0)
    order = tuple(np.argsort(-accuracy, kind="stable"))
    n = len(order)
    teams = team_options(n, maximum)
    default = [(t, "plurality", None) for t in teams]
    exact = [(t, "weighted", None) for t in teams]
    correlation = corr_matrix(sample)
    channel = [candidate for candidate in exact if len(candidate[0]) == 1
               or channels(correlation, candidate[0]) >= threshold]
    adaptive = [(tuple(order_by_marginal(sample, costs, t)), "adaptive", tau)
                for t, _, _ in channel for tau in (.6, .75, .9)]
    prefix = [order[:k] for k in range(1, min(n, maximum) + 1)]
    random_order = tuple(rng.permutation(n))
    random = {tuple(sorted(random_order[:k])) for k in range(1, min(n, maximum) + 1)}
    random.update((i,) for i in range(n) if costs[i] == costs.min())
    forward = prefix_order(n, maximum, lambda t: evaluate(parts, cal, (t, "plurality", None), costs)[0].mean())
    focal = [max((t for t in teams if len(t) == size),
                 key=lambda t: (focal_diversity(sample, t), accuracy[list(t)].mean()))
             for size in range(1, min(n, maximum) + 1)]
    cheapest = min(range(n), key=lambda i: (costs[i], -accuracy[i]))
    mapping = dict(cocoa=channel, no_channels=exact, no_confidence=[(t, "plurality", None) for t, _, _ in channel],
                   exact_plurality=default, top_k=[(t, "plurality", None) for t in prefix],
                   random_subset=[(t, "plurality", None) for t in sorted(random)],
                   best_single=[((order[0],), "plurality", None)],
                   static_routing=[((i,), "plurality", None) for i in range(n)],
                   forward_selection=[(t, "plurality", None) for t in forward],
                   focal_diversity_pruning=[(t, "plurality", None) for t in focal],
                   independent_coverage=[(t, "plurality", None) for t in teams],
                   oracle_coverage=[(t, "coverage", None) for t in teams],
                   second_order_coverage=[(t, "coverage", None) for t in teams], cocoa_adaptive=adaptive,
                   confidence_cascade=[(t, "cascade", tau) for t in prefix for tau in (.5, .65, .8, .95)],
                   self_consistency=[((order[0],), "self_consistency", k)
                                     for k in range(1, min(maximum, ans.shape[2]) + 1)])
    if np.all(labels[cal] >= 0):
        mi = prefix_order(n, maximum, lambda t: mutual_information(ans[cal][:, t, 0], labels[cal]))
        mapping["greedy_mi_multiclass"] = [(t, "plurality", None) for t in mi]
    for method in ("top_k", "forward_selection", "focal_diversity_pruning", "confidence_cascade"):
        mapping[method].append(((cheapest,), "plurality", None))
    return mapping


def allocate(fronts, budget):
    if any(not front for front in fronts):
        return None
    fronts = [pareto_options(front) for front in fronts]
    weights = np.full(len(fronts), 1 / len(fronts))
    min_cost = sum(min(entry[0] for entry in front) for front in fronts) / len(fronts)
    if min_cost > budget + 1e-10:
        return None
    # Integer static call units use an exact grid while adaptive empirical costs round up.
    static = all(float(x[0]).is_integer() for front in fronts for x in front)
    delta = 1 / len(fronts) if static else 1 / (100 * len(fronts))
    points = [[(cost, score) for cost, score, _ in front] for front in fronts]
    try:
        result = solve_dp(points, weights, budget, delta)
    except ValueError:
        return None
    return [front[i][2] for front, i in zip(fronts, result["selection"])]
