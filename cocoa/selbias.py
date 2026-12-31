"""Selection-bias study (Section 6.4, H2, P7). Compare ways of choosing among 2^N subsets:
  raw      : exhaustive search on the raw calibration bit patterns
  secord   : exhaustive search on the Section-5.2 second-order model (oracle rule only)
  copula   : fit Gaussian copula (N marginals + N(N-1)/2 correlations), simulate M tasks, exhaust on those
  stable   : bootstrap stability selection (modal subset across resamples of the raw search)
Regret = (best true value of any subset) - (true value of the chosen subset), true = large test sample."""
import numpy as np
from scipy.stats import norm, multivariate_normal
from .core import pack_patterns, stats_from_Z, pfail_second_order, mask_to_idx
from .tool_a import enumerate_subsets
from scipy.optimize import brentq


def fit_copula_corr(Z):
    """Pairwise tetrachoric fit: latent rho_ij s.t. P(both correct) matches. Returns PSD-fixed corr matrix and thresholds."""
    Z = np.asarray(Z, float); T, N = Z.shape
    p = np.clip(Z.mean(0), 1e-3, 1 - 1e-3); thr = norm.ppf(p)
    P = np.eye(N)
    for i in range(N):
        for j in range(i + 1, N):
            pij = np.clip((Z[:, i] * Z[:, j]).mean(), 1e-6, min(p[i], p[j]) - 1e-6)
            f = lambda r: multivariate_normal.cdf([thr[i], thr[j]], mean=[0, 0], cov=[[1, r], [r, 1]]) - pij
            try:
                r = brentq(f, -0.99, 0.99, xtol=1e-3)
            except ValueError:
                r = 0.99 if f(0.99) < 0 else -0.99
            P[i, j] = P[j, i] = r
    w, V = np.linalg.eigh(P); w = np.clip(w, 1e-4, None)
    P = V @ np.diag(w) @ V.T; d = np.sqrt(np.diag(P)); P = P / np.outer(d, d)
    return thr, P


def sample_copula(thr, P, M, rng):
    L = np.linalg.cholesky(P)
    z = rng.standard_normal((M, len(thr))) @ L.T
    return (z < thr[None, :]).astype(np.uint8)


def _net(value, cost, lam):
    v = value - lam * cost; v[0] = -np.inf
    return int(np.argmax(v))


def choose_all(Zcal, costs, lam, rule, rng, M_sim=20000, n_boot=20):
    N = Zcal.shape[1]; out = {}
    v, c, s = enumerate_subsets(Zcal, costs, rule); out["raw"] = _net(v, c, lam)
    if rule == "oracle":
        p, q, R = stats_from_Z(Zcal)
        vm = np.zeros(1 << N)
        for m in range(1, 1 << N):
            vm[m] = 1 - pfail_second_order(q, R, mask_to_idx(m))
        out["secord"] = _net(vm, c, lam)
    thr, P = fit_copula_corr(Zcal)
    Zs = sample_copula(thr, P, M_sim, rng)
    vs, _, _ = enumerate_subsets(Zs, costs, rule); out["copula"] = _net(vs, c, lam)
    votes = np.zeros(1 << N)
    for _ in range(n_boot):
        Zb = Zcal[rng.integers(len(Zcal), size=len(Zcal))]
        vb, _, _ = enumerate_subsets(Zb, costs, rule); votes[_net(vb, c, lam)] += 1
    out["stable"] = int(np.argmax(votes))
    return out, v, c


def run_study(gen, costs, lam, rule, T_cals, seeds, T_true=60000, N=None):
    """gen(T, rng) -> Z. Returns rows of dict(method, T_cal, seed, regret, optimism)."""
    rng0 = np.random.default_rng(12345)
    Ztrue = gen(T_true, rng0)
    vt, ct, _ = enumerate_subsets(Ztrue, costs, rule)
    net_true = vt - lam * ct; net_true[0] = -np.inf; best_true = net_true.max()
    rows = []
    for T_cal in T_cals:
        for sd in seeds:
            rng = np.random.default_rng(sd)
            Zcal = gen(T_cal, rng)
            ch, v_cal, c_cal = choose_all(Zcal, costs, lam, rule, rng)
            for meth, m in ch.items():
                rows.append(dict(method=meth, T_cal=T_cal, seed=sd, rule=rule,
                                 regret=float(best_true - net_true[m]),
                                 optimism=float((v_cal[m] - vt[m]) if meth == "raw" else np.nan)))
    return rows
