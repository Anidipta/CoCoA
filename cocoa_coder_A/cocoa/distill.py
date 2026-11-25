"""Section 6.5: distil per-cluster optimiser output into a task-embedding -> subset classifier."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier


def make_embeddings(cluster_ids, d, sep, rng):
    mus = rng.standard_normal((cluster_ids.max() + 1, d)) * sep
    return mus[cluster_ids] + rng.standard_normal((len(cluster_ids), d))


def distill(Xtr, subset_id_tr, Xte, kind="logreg"):
    clf = LogisticRegression(max_iter=1000) if kind == "logreg" else KNeighborsClassifier(15)
    return clf.fit(Xtr, subset_id_tr).predict(Xte)
