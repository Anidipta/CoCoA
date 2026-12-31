"""Tool D: adaptive execution. Ask agents in order; after each answer compute the posterior of the
leading option under a naive-Bayes vote with CALIBRATED confidences; stop when posterior >= tau.
Caveat [Certain]: naive Bayes assumes independent errors, so the posterior is overconfident for
correlated agents -> tau must be tuned on held-out data (done via the tau sweep), not trusted as a probability."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


class Calibrator:
    """Per-agent Platt scaling of raw confidence -> P(correct)."""
    def fit(self, conf, correct):
        self.m = []
        for i in range(conf.shape[1]):
            x = np.log(np.clip(conf[:, i], 1e-6, 1 - 1e-6) / (1 - np.clip(conf[:, i], 1e-6, 1 - 1e-6)))[:, None]
            yi = correct[:, i]
            if yi.min() == yi.max():
                self.m.append(float(yi[0]))
            else:
                self.m.append(LogisticRegression(C=100).fit(x, yi))
        return self

    def transform(self, conf):
        out = np.empty_like(conf, dtype=float)
        for i, mod in enumerate(self.m):
            if isinstance(mod, float):
                out[:, i] = np.clip(mod, 0.02, 0.98); continue
            x = np.log(np.clip(conf[:, i], 1e-6, 1 - 1e-6) / (1 - np.clip(conf[:, i], 1e-6, 1 - 1e-6)))[:, None]
            out[:, i] = np.clip(mod.predict_proba(x)[:, 1], 0.02, 0.98)
        return out


def confidence_auroc(conf, correct):
    """H5-style informativeness check (Morandi's warning): is confidence better than chance? per agent."""
    return [float(roc_auc_score(correct[:, i], conf[:, i])) for i in range(conf.shape[1])
            if correct[:, i].min() != correct[:, i].max()]


def run_adaptive(ans, pcal, order, costs, K, tau):
    """ans (T,N) option ids; pcal (T,N) calibrated P(correct); order = agent indices in query order.
    Returns pred (T,), cost (T,), n_used (T,)."""
    T = ans.shape[0]
    score = np.zeros((T, K)); active = np.ones(T, bool)
    cost = np.zeros(T); n = np.zeros(T, int)
    for i in order:
        a = np.nonzero(active)[0]
        if len(a) == 0:
            break
        w = np.log((K - 1) * pcal[a, i] / (1 - pcal[a, i]))
        score[a, ans[a, i]] += w
        cost[a] += costs[i]; n[a] += 1
        s = score[a] - score[a].max(1, keepdims=True)
        post = 1.0 / np.exp(s).sum(1)  # posterior of the argmax option
        active[a[post >= tau]] = False
    return score.argmax(1), cost, n


def sweep(ans, pcal, y, order, costs, K, taus):
    rows = []
    for tau in taus:
        pred, c, n = run_adaptive(ans, pcal, order, costs, K, tau)
        rows.append(dict(tau=float(tau), acc=float((pred == y).mean()), cost=float(c.mean()), n=float(n.mean())))
    return rows


def static_vote(ans, pcal, y, S, costs, K):
    """Fixed committee, all members always queried (tau=2 never stops early)."""
    pred, c, n = run_adaptive(ans, pcal, list(S), costs, K, tau=2.0)
    return dict(acc=float((pred == y).mean()), cost=float(c.mean()), n=float(n.mean()))


def order_by_marginal(Z, costs, S):
    """Query order: greedy on marginal oracle-coverage gain per cost over the chosen subset."""
    Zb = np.asarray(Z).astype(bool); rem = list(S); cov = np.zeros(len(Zb), bool); out = []
    while rem:
        b = max(rem, key=lambda i: ((Zb[:, i] & ~cov).mean() + 1e-9 * Zb[:, i].mean()) / costs[i])
        out.append(b); rem.remove(b); cov |= Zb[:, b]
    return out
