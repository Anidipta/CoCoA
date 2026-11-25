import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from time import sleep

import numpy as np

from run import OUTPUT, comparisons, write_csv
from baselines import evaluate
from cocoa.tool_d import Calibrator


def load_split(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in ("ans", "conf", "Z", "groups", "cluster", "model_names", "kappa")}


def compare_language(row, cal, test):
    names = cal["model_names"].tolist()
    team = tuple(names.index(name) for name in row["team"].split("|"))
    order = np.argsort(-cal["Z"].mean(axis=0), kind="stable")
    top_k = tuple(order[:len(team)])
    costs = cal["kappa"]
    if not np.isclose(costs[list(team)].sum(), costs[list(top_k)].sum(), rtol=0, atol=1e-10):
        raise ValueError("The same committee size has unequal execution costs")
    scores = Calibrator().fit(cal["conf"], cal["Z"]).transform(test["conf"])
    parts = test["ans"][:, :, None], scores[:, :, None], test["Z"][:, :, None]
    indexes = np.arange(len(test["Z"]))
    cocoa, paid = evaluate(parts, indexes, (team, row["rule"], None), costs)
    baseline, baseline_paid = evaluate(parts, indexes, (top_k, "plurality", None), costs)
    if not np.array_equal(paid, baseline_paid):
        raise ValueError("The reconstructed policies do not spend the same cost per task")
    if not np.isclose(cocoa.mean(), float(row["accuracy"]), rtol=0, atol=1e-10):
        raise ValueError("Reconstructed CoCoA predictions differ from the stored result")
    return cocoa, baseline, paid, test["groups"].tolist()


def matched_analysis(source):
    metadata = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    with (source / "results.csv").open(encoding="utf-8", newline="") as stream:
        plans = [r for r in csv.DictReader(stream)
                 if r["status"] == "ok" and r["method"] == "cocoa" and r["language"] != "macro"]
    grouped = defaultdict(list)
    for row in plans:
        grouped[int(row["seed"]), float(row["budget"])].append(row)
    output = []
    for seed in metadata["seeds"]:
        folder = source / f"seed_{seed}"
        indexed = {}
        for path in sorted(folder.glob("*_calibration.npz")):
            cal = load_split(path)
            test = load_split(path.with_name(path.name.replace("_calibration.npz", "_test.npz")))
            indexed[str(cal["cluster"])] = cal, test
        predictions = {}
        for (key_seed, budget), language_plans in sorted(grouped.items()):
            if key_seed != seed:
                continue
            if set(indexed) != {row["language"] for row in language_plans}:
                raise ValueError("Missing or unexpected language in CoCoA plan")
            blocks = [compare_language(row, *indexed[row["language"]]) for row in language_plans]
            cocoa, top_k, paid = (np.concatenate([block[i] for block in blocks]) for i in range(3))
            groups = [group for block in blocks for group in block[3]]
            weights = np.concatenate([np.full(len(block[0]), 1 / len(block[0])) for block in blocks])
            cost = float(np.average(paid, weights=weights))
            predictions[budget] = {"cocoa": (cocoa, cost, groups, weights),
                                   "top_k": (top_k, cost, groups, weights)}
        output.extend(comparisons(predictions, seed, 500))
    if not output or not all(row["matched_mean_cost"] for row in output):
        raise ValueError("No verified same-cost comparisons")
    write_csv(source / "matched_top_k.csv", output)
    print(f"Verified exact call matching for {len(output)} seed and budget comparisons", flush=True)


def main():
    source = Path(os.environ.get("COCOA_MATCHED_SOURCE", str(OUTPUT / "xquad_neural_research_full")))
    pid = os.environ.get("COCOA_MATCHED_PRIMARY_PID")
    if pid:
        import psutil

        while not (source / "paired_comparisons.csv").exists() and psutil.pid_exists(int(pid)):
            sleep(30)
    matched_analysis(source)


if __name__ == "__main__":
    main()
