"""Tool C: lazy cost-benefit greedy + swaps, with a data-dependent optimality certificate.
KEY POINT: on the stored data, f(S) = mean_t[ max_{i in S} Z_ti ] ("oracle" rule) is a coverage
function, hence EXACTLY monotone submodular -- no conditional-independence model needed.
The certificate and the greedy guarantee apply to the oracle rule ONLY. For vote rules use
hill_climb (heuristic, no certificate) and measure its gap against Tool A at N <= 20."""
import heapq
import numpy as np


def f_oracle(Zb, S):
    return float(Zb[:, list(S)].any(1).mean()) if len(S) else 0.0


def greedy_budgeted(Z, costs, budget, n_max=None, swaps=True, max_rounds=50):
    Zb = np.asarray(Z).astype(bool)
    T, N = Zb.shape
    costs = np.asarray(costs, float)
    covered = np.zeros(T, bool)
    S, spent, version = [], 0.0, 0
    heap = [(-Zb[:, i].mean() / costs[i], i, 0) for i in range(N)]
    heapq.heapify(heap)
    while heap and (n_max is None or len(S) < n_max):
        negr, i, ver = heapq.heappop(heap)
        if i in S or spent + costs[i] > budget + 1e-12:
            continue
        if ver != version:
            g = (Zb[:, i] & ~covered).mean()
            heapq.heappush(heap, (-g / costs[i], i, version)); continue
        if -negr <= 0:
            break
        S.append(i); spent += costs[i]; covered |= Zb[:, i]; version += 1
    # knapsack fix: compare with best feasible singleton
    singles = [i for i in range(N) if costs[i] <= budget + 1e-12]
    if singles:
        b = max(singles, key=lambda i: Zb[:, i].mean())
        if Zb[:, b].mean() > f_oracle(Zb, S) + 1e-12:
            S, spent = [b], costs[b]
    if swaps:
        cur = f_oracle(Zb, S)
        for _ in range(max_rounds):
            best, move = cur, None
            for a in S:
                for b in range(N):
                    if b in S:
                        continue
                    c2 = spent - costs[a] + costs[b]
                    if c2 > budget + 1e-12:
                        continue
                    v = f_oracle(Zb, [x for x in S if x != a] + [b])
                    if v > best + 1e-12:
                        best, move = v, (a, b, c2)
            if move is None:
                break
            a, b, c2 = move
            S = [x for x in S if x != a] + [b]; spent = c2; cur = best
    return sorted(S)


def certificate(Z, costs, S, budget, n_max=None):
    """Upper bound on OPT(budget, n_max) given current S:  OPT <= f(S) + max sum of marginal gains of
    a set T' outside S with cost <= budget, |T'| <= n_max  (submodularity), relaxed to fractional knapsack."""
    Zb = np.asarray(Z).astype(bool)
    costs = np.asarray(costs, float)
    covered = Zb[:, list(S)].any(1)
    f = covered.mean()
    gains = (Zb & ~covered[:, None]).mean(0)
    gains[list(S)] = 0.0
    items = np.nonzero(gains > 0)[0]
    order = items[np.argsort(-gains[items] / costs[items])]
    cap, frac = budget, 0.0
    for i in order:
        if costs[i] <= cap:
            frac += gains[i]; cap -= costs[i]
        else:
            frac += gains[i] * cap / costs[i]; break
    ub = f + frac
    if n_max is not None:
        ub = min(ub, f + np.sort(gains)[::-1][:n_max].sum())
    ub = min(ub, 1.0)
    return dict(value=float(f), upper_bound=float(ub), gap_rel=float((ub - f) / ub) if ub > 0 else 0.0)


def greedy_frontier(Z, costs, budgets, n_max=None):
    """Cost-value frontier for Tool B at large N: one greedy+swap run per budget level."""
    pts = {}
    for B in budgets:
        S = greedy_budgeted(Z, costs, B, n_max)
        if S:
            cert = certificate(Z, costs, S, B, n_max)
            pts[tuple(S)] = (float(np.sum(np.asarray(costs)[S])), cert["value"], cert["upper_bound"], S)
    L = sorted(pts.values(), key=lambda t: (t[0], -t[1]))
    out, best = [], -1
    for c, v, ub, S in L:
        if v > best + 1e-12:
            out.append(dict(cost=c, value=v, upper_bound=ub, subset=S)); best = v
    return out


def hill_climb(value_fn, costs, budget, N, n_max=None, starts=5, seed=0, max_iter=200):
    """Generic heuristic (any rule, e.g. majority): add / add-pair / drop / swap, first improvement,
    from several starts. NO certificate."""
    rng = np.random.default_rng(seed)
    costs = np.asarray(costs, float)
    best_S, best_v = None, -1
    first = np.argsort(-np.array([value_fn([i]) for i in range(N)]))
    for s in range(starts):
        S = [int(first[s % N])] if s < 2 else [int(rng.integers(N))]
        cur = value_fn(S)
        for _ in range(max_iter):
            spent = costs[S].sum(); improved = False
            outs = [i for i in range(N) if i not in S]; rng.shuffle(outs)
            moves = []
            if n_max is None or len(S) < n_max:
                moves += [S + [i] for i in outs if spent + costs[i] <= budget + 1e-12]
            if n_max is None or len(S) + 2 <= n_max:
                moves += [S + [outs[a], outs[b]] for a in range(min(len(outs), 25))
                          for b in range(a + 1, min(len(outs), 25))
                          if spent + costs[outs[a]] + costs[outs[b]] <= budget + 1e-12]
            moves += [[x for x in S if x != a] for a in S if len(S) > 1]
            moves += [[x for x in S if x != a] + [i] for a in S for i in outs
                      if spent - costs[a] + costs[i] <= budget + 1e-12]
            for M in moves:
                v = value_fn(M)
                if v > cur + 1e-12:
                    S, cur, improved = M, v, True; break
            if not improved:
                break
        if cur > best_v:
            best_S, best_v = sorted(S), cur
    return best_S, best_v
