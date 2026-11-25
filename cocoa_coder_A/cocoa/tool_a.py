"""Tool A: exact enumeration of all 2^N - 1 subsets on the stored bit patterns,
with a lazily-checked channel constraint, returning the cost-value frontier."""
from dataclasses import dataclass
import numpy as np
from .core import pack_patterns, popcount, rule_correct, channels, mask_to_idx


@dataclass
class Point:
    cost: float
    value: float
    mask: int

    @property
    def subset(self):
        return mask_to_idx(self.mask)


def enumerate_subsets(Z, costs, rule="oracle", budget_elems=1 << 23):
    """Return value[mask], cost[mask], size[mask] arrays of length 2^N.
    Tasks are collapsed to unique bit patterns (with counts) so work is 2^N x #unique-patterns."""
    Z = np.asarray(Z)
    T, N = Z.shape
    if N > 24:
        raise ValueError("Tool A is for N <= ~22; use Tool C")
    pats, counts = np.unique(pack_patterns(Z), return_counts=True)
    w = counts / T
    M = 1 << N
    cost = np.zeros(M)
    size = np.zeros(M, dtype=np.int64)
    for i in range(N):
        cost[1 << i: 2 << i] = cost[: 1 << i] + costs[i]
        size[1 << i: 2 << i] = size[: 1 << i] + 1
    value = np.zeros(M)
    chunk = max(1, budget_elems // len(pats))
    for s in range(1, M, chunk):
        masks = np.arange(s, min(s + chunk, M), dtype=np.int64)
        k = popcount(masks[:, None] & pats[None, :])
        ok = rule_correct(k, size[masks][:, None], rule)
        value[masks] = ok @ w
    return value, cost, size


def frontier(value, cost, size, C=None, K_req=1.0, n_max=None, tol=1e-12):
    """Non-dominated (cost asc, value strictly increasing) subsets meeting
    K^dagger(S) >= K_req and |S| <= n_max. K^dagger is evaluated lazily: only for subsets
    that would otherwise enter the frontier."""
    M = len(value)
    ok = size > 0
    if n_max is not None:
        ok &= size <= n_max
    idx = np.nonzero(ok)[0]
    order = idx[np.lexsort((-value[idx], cost[idx]))]
    if K_req <= 1.0 + 1e-12 or C is None:
        pts, best = [], -np.inf
        for m in order.tolist():
            if value[m] > best + tol:
                pts.append(Point(float(cost[m]), float(value[m]), m)); best = value[m]
        return pts
    # constrained: infeasible points must not raise 'best', so check lazily in cost order
    pts, best = [], -np.inf
    vl, cl = value, cost
    for m in order.tolist():
        if vl[m] > best + tol and channels(C, mask_to_idx(m)) >= K_req - 1e-9:
            pts.append(Point(float(cl[m]), float(vl[m]), m)); best = vl[m]
    return pts


def solve_cluster(Z, costs, rule="oracle", C=None, K_req=1.0, n_max=None):
    value, cost, size = enumerate_subsets(Z, costs, rule)
    return frontier(value, cost, size, C=C, K_req=K_req, n_max=n_max)


def best_net(Z, costs, lam, rule="oracle", C=None, K_req=1.0, n_max=None):
    """argmax_S R(S) - lam*cost(S) (the single-cluster Lagrangian problem)."""
    pts = solve_cluster(Z, costs, rule, C, K_req, n_max)  # optimum lies on the frontier
    return max(pts, key=lambda p: p.value - lam * p.cost)
