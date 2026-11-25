import itertools, numpy as np, pytest
from cocoa.core import *
from cocoa.tool_a import enumerate_subsets, frontier, solve_cluster
from cocoa.tool_b import solve_dp, solve_lagrangian
from cocoa.tool_c import greedy_budgeted, certificate, f_oracle, hill_climb
from cocoa.synth import gen_copula, make_world


def joint_from_example(T=4_000_000, seed=0):
    """Sample correctness matching the 5.5 teaching numbers (p=.8,.7,.6; r12=.08, r13=0, r23=-.02) via
    exact joint pmf found by solving a small LP-free construction: use maxent via iterative scaling."""
    p = np.array([.8, .7, .6]); R = np.array([[0, .08, 0], [.08, 0, -.02], [0, -.02, 0]])
    states = np.array(list(itertools.product([0, 1], repeat=3)))
    # target moments: E[Zi]=p_i, E[ZiZj]=p_ip_j+r_ij ; solve by iterative proportional fitting on log-linear model
    feats = [states[:, i] for i in range(3)] + [states[:, i] * states[:, j] for i, j in [(0, 1), (0, 2), (1, 2)]]
    tgt = np.array([*p, p[0]*p[1]+R[0,1], p[0]*p[2]+R[0,2], p[1]*p[2]+R[1,2]])
    th = np.zeros(6)
    for _ in range(20000):
        pm = np.exp(np.array(feats).T @ th); pm /= pm.sum()
        th += 0.5 * (tgt - np.array(feats) @ pm)
    return states, pm, p, R


def test_example_5_5_table():
    p = np.array([.8, .7, .6]); q = 1 - p
    R = np.array([[0, .08, 0], [.08, 0, -.02], [0, -.02, 0]])
    costs = np.array([1, 1, .6]); lam = .05
    # covariance PD check (paper claims it) on the correlation matrix of success indicators
    cov = R + np.diag(p * q)
    assert np.linalg.eigvalsh(cov).min() > 0
    exp = {(0,): (.800, 1.00, .750), (0, 1): (.860, 1.81, .760), (0, 2): (.920, 2.00, .840),
           (1, 2): (.900, 1.99, .820), (0, 1, 2): (.948, None, .818)}
    sd = np.sqrt(np.diag(cov)); C = cov / np.outer(sd, sd)
    for S, (rel, K, net) in exp.items():
        r = 1 - pfail_second_order(q, R, S)
        cst = costs[list(S)].sum()
        assert abs(r - rel) < 6e-4
        assert abs(r - lam * cst - net) < 1e-3
        if K: assert abs(channels(C, S) - K) < 6e-3


def test_pair_formula_independent_equals_product():
    rng = np.random.default_rng(1)
    p = rng.uniform(.4, .9, 6); q = 1 - p; R = np.zeros((6, 6))
    for S in itertools.combinations(range(6), 2):
        assert abs(pfail_second_order(q, R, S) - q[list(S)].prod()) < 1e-12


def test_pair_identity_P1_exact_on_data():
    rng = np.random.default_rng(2); Z, _ = gen_copula(20000, [.7, .6], [0, 0], .2, .3, rng)
    p, q, R = stats_from_Z(Z)
    assert abs(pfail_second_order(q, R, [0, 1]) - ((1 - Z[:, 0]) * (1 - Z[:, 1])).mean()) < 1e-12


def test_P2_majority_of_3_identity_exact():
    states, pm, p, _ = joint_from_example()
    pi = (states * pm[:, None]).sum(0)
    Zc = states - pi
    r = lambda i, j: (Zc[:, i] * Zc[:, j] * pm).sum()
    kappa = (Zc[:, 0] * Zc[:, 1] * Zc[:, 2] * pm).sum()
    lhs = pm[states.sum(1) >= 2].sum()
    rhs = (pi[0]*pi[1] + pi[0]*pi[2] + pi[1]*pi[2] - 2*pi.prod()
           + (1-2*pi[2])*r(0,1) + (1-2*pi[1])*r(0,2) + (1-2*pi[0])*r(1,2) - 2*kappa)
    assert abs(lhs - rhs) < 1e-12
    # the paper's numeric check: 3 agents at .7, r=.05, kappa=0
    assert abs(3*.49 - 2*.343 + 3*(1-1.4)*.05 - .724) < 1e-9 and abs(3*.49 - 2*.343 - .784) < 1e-9


def test_tool_a_matches_brute_force_both_rules():
    rng = np.random.default_rng(3); Z, _ = gen_copula(300, rng.uniform(.5, .9, 7), np.arange(7) % 3, .2, .2, rng)
    costs = rng.uniform(.3, 1.5, 7)
    for rule in ("oracle", "majority"):
        v, c, s = enumerate_subsets(Z, costs, rule)
        for m in range(1, 128):
            S = mask_to_idx(m)
            assert abs(v[m] - measured_reliability(Z, S, rule)) < 1e-12
            assert abs(c[m] - costs[S].sum()) < 1e-12


def test_frontier_is_nondominated_and_channel_constraint_enforced():
    rng = np.random.default_rng(4); Z, _ = gen_copula(500, rng.uniform(.5, .9, 8), np.arange(8) % 2, .2, .3, rng)
    costs = rng.uniform(.3, 1.5, 8); C = corr_matrix(Z)
    v, c, s = enumerate_subsets(Z, costs, "oracle")
    pts = frontier(v, c, s, C=C, K_req=1.5)
    assert all(channels(C, p.subset) >= 1.5 - 1e-9 for p in pts)
    assert all(pts[i+1].cost >= pts[i].cost and pts[i+1].value > pts[i].value for i in range(len(pts)-1))
    # optimal among feasible: brute-force check for each frontier point
    feas = [(c[m], v[m]) for m in range(1, 256) if channels(C, mask_to_idx(m)) >= 1.5 - 1e-9]
    for p in pts:
        assert not any(cc <= p.cost + 1e-12 and vv > p.value + 1e-12 for cc, vv in feas)


def _brute_mckp(fronts, w, B):
    best = -1
    for combo in itertools.product(*[range(len(f)) for f in fronts]):
        cost = sum(w[c] * fronts[c][j][0] for c, j in enumerate(combo))
        if cost <= B + 1e-12:
            best = max(best, sum(w[c] * fronts[c][j][1] for c, j in enumerate(combo)))
    return best


def test_tool_b_budget_never_exceeded_and_exact_on_grid():
    rng = np.random.default_rng(5)
    for trial in range(20):
        C = 4; w = np.array([.4, .3, .2, .1])
        fronts = []
        for c in range(C):
            k = rng.integers(2, 6)
            cost = np.sort(rng.integers(1, 12, k)) * 0.5; val = np.sort(rng.uniform(.5, 1, k))
            fronts.append([(float(a), float(b)) for a, b in zip(cost, val)])
        B = float(rng.uniform(1.5, 5))
        # w*cost are multiples of .05 -> delta=.05 gives an exact grid
        try:
            r = solve_dp(fronts, w, B, delta=0.05)
        except ValueError:
            assert _brute_mckp(fronts, w, B) < 0; continue
        assert r["cost"] <= B + 1e-9
        assert abs(r["value"] - _brute_mckp(fronts, w, B)) < 1e-9
        lg = solve_lagrangian(fronts, w, B)
        assert lg["cost"] <= B + 1e-9 and lg["upper_bound"] >= r["value"] - 1e-9 and lg["value"] <= r["value"] + 1e-9


def test_tool_c_within_certificate_of_tool_a_and_guarantee():
    for seed in range(6):
        rng = np.random.default_rng(seed); N = 12
        Z, _ = gen_copula(800, rng.uniform(.4, .85, N), np.arange(N) % 3, .15, .25, rng)
        costs = np.ones(N); n = 4
        v, c, s = enumerate_subsets(Z, costs, "oracle")
        opt = v[s == n].max() if True else 0
        opt = v[(s <= n)].max()
        S = greedy_budgeted(Z, costs, budget=n, n_max=n)
        cert = certificate(Z, costs, S, budget=n, n_max=n)
        f = f_oracle(Z.astype(bool), S)
        assert f <= opt + 1e-12 <= cert["upper_bound"] + 1e-9      # certificate is valid
        assert f >= (1 - 1/np.e) * opt - 1e-12                       # classic guarantee on the data


def test_tool_c_knapsack_certificate_valid_with_costs():
    for seed in range(6):
        rng = np.random.default_rng(10 + seed); N = 12
        Z, _ = gen_copula(600, rng.uniform(.4, .85, N), np.arange(N) % 3, .15, .25, rng)
        costs = rng.uniform(.3, 1.5, N); B = 2.0
        v, c, s = enumerate_subsets(Z, costs, "oracle"); opt = v[c <= B + 1e-12].max()
        S = greedy_budgeted(Z, costs, B)
        assert costs[S].sum() <= B + 1e-9
        cert = certificate(Z, costs, S, B)
        assert cert["value"] <= opt + 1e-12 <= cert["upper_bound"] + 1e-9


def test_hill_climb_reasonable_vs_exact_majority():
    rng = np.random.default_rng(7); N = 12
    Z, _ = gen_copula(1500, rng.uniform(.5, .9, N), np.arange(N) % 3, .15, .25, rng); costs = np.ones(N)
    v, c, s = enumerate_subsets(Z, costs, "majority"); opt = v[s <= 5].max()
    S, val = hill_climb(lambda S: measured_reliability(Z, S, "majority"), costs, 5, N, n_max=5, starts=6)
    assert val >= opt - 0.01
