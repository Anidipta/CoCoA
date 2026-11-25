"""SYNTHETIC worlds for testing the pipeline. Nothing generated here is evidence for H1-H5:
effects such as 'low-resource => higher co-failure' are PLANTED. Use only to validate code."""
import numpy as np
from scipy.stats import norm


def gen_copula(T, p, fam, rho_g, rho_f, rng):
    """Gaussian-copula correctness: z = sqrt(rho_g) g + sqrt(rho_f) f[fam] + sqrt(1-rho_g-rho_f) e;
    agent i correct iff z < Phi^{-1}(p_i). Returns Z (T,N) uint8 and margin m = thr - z (m>0 <=> correct)."""
    p = np.asarray(p); fam = np.asarray(fam); N = len(p); F = int(fam.max()) + 1
    g = rng.standard_normal((T, 1)); f = rng.standard_normal((T, F)); e = rng.standard_normal((T, N))
    z = np.sqrt(rho_g) * g + np.sqrt(rho_f) * f[:, fam] + np.sqrt(1 - rho_g - rho_f) * e
    m = norm.ppf(p)[None, :] - z
    return (m > 0).astype(np.uint8), m


def gen_hidden_type(T, P, pi, rng):
    """Misspecified-for-copula generator: task type h ~ pi; agents independent given h; P[h,i]=P(correct)."""
    h = rng.choice(len(pi), size=T, p=pi)
    return (rng.random((T, P.shape[1])) < P[h]).astype(np.uint8), h


def make_world(N=16, n_families=4, n_clusters=3, seed=0):
    """Agents in families (shared failure factor). Cluster 0 = high-resource ... last = low-resource
    (PLANTED: lower accuracy, higher shared-factor correlation)."""
    rng = np.random.default_rng(seed)
    fam = np.arange(N) % n_families
    base = rng.uniform(0.55, 0.85, N)
    costs = np.round(0.2 + 2.0 * (base - 0.5) ** 2 * 6 + rng.uniform(0, 0.2, N), 2)
    clusters = []
    for c in range(n_clusters):
        lvl = c / max(1, n_clusters - 1)
        p = np.clip(base - 0.18 * lvl + rng.normal(0, 0.02, N), 0.15, 0.95)
        clusters.append(dict(p=p, fam=fam, rho_g=0.15 + 0.15 * lvl, rho_f=0.20 + 0.15 * lvl))
    return dict(costs=costs, fam=fam, clusters=clusters)


def gen_answers(m, rng, K=4, attractor=0.5, conf_noise=0.8):
    """MCQ answers + raw confidences from the margin. Truth label random per task (no tie-break bias).
    Wrong answers: with prob `attractor` the task's shared wrong option, else uniform wrong."""
    T, N = m.shape
    y = rng.integers(K, size=T)
    attr = (y + rng.integers(1, K, size=T)) % K
    unif = (y[:, None] + rng.integers(1, K, size=(T, N))) % K
    use_attr = rng.random((T, N)) < attractor
    wrong = np.where(use_attr, attr[:, None], unif)
    ans = np.where(m > 0, y[:, None], wrong)
    conf = 1 / (1 + np.exp(-2.0 * (m + conf_noise * rng.standard_normal((T, N)))))
    return y, ans, conf
