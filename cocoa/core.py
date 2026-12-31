"""Shared primitives for the benchmark and synthetic experiments.
   Z : (T, N) uint8 correctness matrix for ONE cluster (rows=tasks, cols=agents), N <= 62.
Team rules ("rule" argument everywhere):
   "oracle"   : team right iff at least one member is right (upper bound; NOT deployable)
   "majority" : team right iff strictly more than half are right (ties count as wrong)
"""
import numpy as np

_POP16 = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)


def popcount(x):
    x = np.asarray(x, dtype=np.int64)
    out = np.zeros(x.shape, dtype=np.int64)
    for s in (0, 16, 32, 48):
        out += _POP16[(x >> s) & 0xFFFF]
    return out


def pack_patterns(Z):
    Z = np.asarray(Z, dtype=np.int64)
    return Z @ (1 << np.arange(Z.shape[1], dtype=np.int64))


def rule_correct(k, n, rule):
    if rule == "oracle":
        return k >= 1
    if rule == "majority":
        return 2 * k > n
    raise ValueError(f"unknown rule {rule}")


def mask_to_idx(mask):
    return [i for i in range(64) if (int(mask) >> i) & 1]


def measured_reliability(Z, S, rule="oracle"):
    """Exact reliability of subset S (list of columns) on the data."""
    S = list(S)
    k = np.asarray(Z)[:, S].sum(1)
    return float(rule_correct(k, len(S), rule).mean())


def corr_matrix(Z):
    """Correlation of success indicators. Zero-variance agents get correlation 0 with others
    (undefined otherwise) -- documented convention."""
    Z = np.asarray(Z, dtype=float)
    Zc = Z - Z.mean(0)
    cov = Zc.T @ Zc / len(Z)
    sd = np.sqrt(np.diag(cov))
    with np.errstate(divide="ignore", invalid="ignore"):
        C = cov / np.outer(sd, sd)
    C[~np.isfinite(C)] = 0.0
    np.fill_diagonal(C, 1.0)
    return C


def channels(C, S):
    """K^dagger(S) = 2^{H(C_S/|S|)}, H = von Neumann entropy in bits."""
    S = list(S)
    if len(S) == 1:
        return 1.0
    ev = np.linalg.eigvalsh(C[np.ix_(S, S)] / len(S))
    ev = ev[ev > 1e-12]
    return float(2.0 ** (-(ev * np.log2(ev)).sum()))


def stats_from_Z(Z):
    """accuracies p, failure q, residual co-failure covariance R (N x N)."""
    Z = np.asarray(Z, dtype=float)
    p = Z.mean(0)
    Zc = Z - p
    R = Zc.T @ Zc / len(Z)
    return p, 1 - p, R


def pfail_second_order(q, R, S):
    """Section 5.2 model: min{min q_i, prod q_i (1 + sum_{i<j} r_ij/(q_i q_j))}, clipped to [0,1].
    Models P(ALL members fail) => reliability for the ORACLE rule only."""
    S = list(S)
    qs = q[S]
    if qs.min() <= 0:
        return 0.0
    if len(S) == 1:
        return float(qs[0])
    corr = 0.0
    for a in range(len(S)):
        for b in range(a + 1, len(S)):
            corr += R[S[a], S[b]] / (qs[a] * qs[b])
    return float(np.clip(min(qs.min(), np.prod(qs) * (1 + corr)), 0.0, 1.0))
