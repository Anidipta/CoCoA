"""Tool B: multiple-choice knapsack across clusters.
fronts[c] = list of (cost, value) points (Tool A or Tool C output); weights[c] = w_c (sum to 1).
Maximise sum_c w_c v_c s.t. sum_c w_c cost_c <= budget, one point per cluster."""
import numpy as np


def _arr(front):
    return (np.array([getattr(p, "cost", None) if hasattr(p, "cost") else p[0] for p in front], float),
            np.array([getattr(p, "value", None) if hasattr(p, "value") else p[1] for p in front], float))


def solve_dp(fronts, weights, budget, delta=None):
    """Exact on an integer grid of step delta (costs are rounded UP -> never exceeds budget).
    Exact w.r.t. the true problem when every w_c*cost is a multiple of delta."""
    C = len(fronts)
    A = [_arr(f) for f in fronts]
    if delta is None:
        delta = budget / 4000.0
    G = int(np.floor(budget / delta + 1e-9))
    units = [np.ceil(weights[c] * A[c][0] / delta - 1e-9).astype(int) for c in range(C)]
    dp = np.zeros(G + 1)
    choice = np.full((C, G + 1), -1, dtype=np.int32)
    for c in range(C):
        new = np.full(G + 1, -np.inf)
        for j, u in enumerate(units[c]):
            if u > G:
                continue
            cand = dp[: G + 1 - u] + weights[c] * A[c][1][j]
            seg = new[u:]
            better = cand > seg + 1e-15
            seg[better] = cand[better]
            choice[c, u:][better] = j
        dp = new
    if not np.isfinite(dp[G]):
        raise ValueError("budget infeasible: cheapest subsets exceed budget")
    sel, b = [None] * C, G
    for c in range(C - 1, -1, -1):
        j = int(choice[c, b]); sel[c] = j; b -= units[c][j]
    cost = sum(weights[c] * A[c][0][sel[c]] for c in range(C))
    return dict(selection=sel, value=float(dp[G]), cost=float(cost), delta=delta,
                max_rounding_slack=C * delta)


def solve_lagrangian(fronts, weights, budget, iters=80):
    """Price lambda: each cluster maximises w(v - lambda*cost). Bisect lambda to meet the budget.
    Returns a feasible solution plus a valid DUAL UPPER BOUND on the optimum (certificate)."""
    C = len(fronts)
    A = [_arr(f) for f in fronts]

    def pick(lam):
        sel, cost, val, dual = [], 0.0, 0.0, lam * budget
        for c in range(C):
            net = A[c][1] - lam * A[c][0]
            j = int(np.lexsort((A[c][0], -net))[0])  # max net, ties -> cheapest
            sel.append(j); cost += weights[c] * A[c][0][j]; val += weights[c] * A[c][1][j]
            dual += weights[c] * net[j]
        return sel, cost, val, dual

    sel, cost, val, dual = pick(0.0)
    if cost <= budget + 1e-12:
        return dict(selection=sel, value=val, cost=cost, lam=0.0, upper_bound=val, gap=0.0)
    lo, hi = 0.0, 1.0
    while pick(hi)[1] > budget + 1e-12:
        hi *= 2
        if hi > 1e9:
            raise ValueError("budget infeasible")
    ub = np.inf
    for _ in range(iters):
        mid = (lo + hi) / 2
        s, c_, v_, d_ = pick(mid); ub = min(ub, d_)
        if c_ > budget + 1e-12: lo = mid
        else: hi = mid
    s, c_, v_, d_ = pick(hi); ub = min(ub, d_)
    return dict(selection=s, value=v_, cost=c_, lam=hi, upper_bound=ub, gap=ub - v_)
