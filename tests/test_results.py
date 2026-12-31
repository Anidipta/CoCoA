"""Check the public five-fold results without model weights or private caches."""
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"
METHODS = ("confidence", "cofailure", "channels", "budget", "joint", "topk")
LANGUAGES = "as bn en gu hi kn ml mr or pa ta te ur".split()


def read_table(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["pool"], row["method"], int(row["budget"])


def test_five_fold_results():
    # Reconstruct all operating points from independent language and fold counts.
    cells = defaultdict(list)
    for row in read_table("assignments.csv"):
        cells[key(row)].append(row)
    summary = read_table("summary.csv")
    expected = {(pool, method, budget) for pool, n in (("mixed", 5), ("lexical", 4))
                for method, budget in product(METHODS, range(1, n + 1))}
    assert set(cells) == {key(row) for row in summary} == expected
    assert len(summary) == len(expected)
    for result in summary:
        pool, method, budget = key(result)
        rows = cells[key(result)]
        assert len(rows) == 65
        assert {(int(r["fold"]), r["task_type"]) for r in rows} == set(product(range(1, 6), LANGUAGES))
        for row in rows:
            assert int(row["test_n"]) == 238
            assert int(row["size"]) == len(set(row["team"].split("+")))
            assert 1 <= int(row["size"]) <= (4 if pool == "lexical" else 5)
            assert 0 <= float(row["accuracy"]) <= 1
        for fold in range(1, 6):
            assert sum(int(r["size"]) for r in rows if int(r["fold"]) == fold) <= 13 * budget
        assert sum(float(r["accuracy"]) for r in rows) / 65 == pytest.approx(float(result["accuracy"]))
        assert sum(int(r["size"]) for r in rows) / 65 == pytest.approx(float(result["cost"]))
        assert sum(238 for r in rows if int(r["size"]) > 1) == int(result["multi_rows"])
        if method == "topk":
            assert float(result["matched_delta"]) == 0
