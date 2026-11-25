from itertools import product

import numpy as np

from run import run_seed, synthetic_data
from baselines import allocate, evaluate
from dataset import split_rows
from cocoa_maths.statistics import majority_three, mutual_information, pair_coverage


def verify_identities():
    patterns = np.array(list(product((0, 1), repeat=3)))
    weights = np.array([.072, .068, .068, .092, .068, .092, .092, .448])
    p = weights @ patterns
    centered = patterns - p
    ab, ac, bc = (weights @ (centered[:, a] * centered[:, b]) for a, b in ((0, 1), (0, 2), (1, 2)))
    triple = weights @ centered.prod(axis=1)
    assert np.isclose(pair_coverage(*p[:2], ab), weights[patterns[:, :2].any(axis=1)].sum())
    assert np.isclose(majority_three(p, (ab, ac, bc), triple), .724)
    # Deterministic labels give their entropy even when some patterns omit classes.
    answers = np.array([[0, 0], [0, 0], [1, 1], [2, 2], [2, 2]])
    labels = np.array([0, 0, 3, 0, 0])
    assert np.isclose(mutual_information(answers, labels), -.8 * np.log(.8) - .2 * np.log(.2))


def verify_allocator():
    fronts = [[(1, .65, "a"), (2, .83, "b")], [(1, .70, "c"), (2, .96, "d")]]
    for budget in (1, 1.5, 2):
        expected = max((sum(p[1] for p in pair), [p[2] for p in pair])
                       for pair in product(*fronts) if sum(p[0] for p in pair) <= 2*budget)
        assert allocate(fronts, budget) == expected[1]
    assert allocate(fronts, .5) is None


def verify_votes():
    answers = np.array([[[1], [2], [3]], [[0], [2], [2]], [[-1], [1], [1]]])
    correct = np.array([[[1], [0], [0]], [[1], [0], [0]], [[0], [1], [1]]])
    parts = answers, np.full(answers.shape, .8), correct
    ok, paid = evaluate(parts, np.arange(3), ((0, 1, 2), "plurality", None), np.ones(3))
    assert ok.tolist() == [True, False, True]
    assert paid.tolist() == [3, 3, 3]


def verify_pipeline():
    rows, agents, matrices = synthetic_data()
    splits = split_rows(rows, 7)
    seen = {}
    for parts in splits.values():
        for name, i in parts.items():
            for j in i:
                key = rows[j]["group"]
                assert seen.setdefault(key, name) == name
    results, *_ = run_seed(rows, matrices, np.array([m["cost"] for m in agents]),
                           [m["name"] for m in agents], 7)
    successful = [r for r in results if r["language"] == "macro" and r["status"] == "ok"]
    assert all(r["selection_cost"] <= r["budget"] + 1e-10 for r in successful)
    assert any(r["method"] == "greedy_mi_multiclass" for r in successful)


def main():
    verify_identities()
    verify_allocator()
    verify_votes()
    verify_pipeline()
    print("Math identities, exact allocation, voting, split isolation and selection budgets passed.")


if __name__ == "__main__":
    main()
