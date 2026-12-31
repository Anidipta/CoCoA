import csv
import json
import os

import numpy as np

from run_research import ROSTER
from config import BUDGETS, MILU_ALL, OUTPUT, SEEDS, XQUAD_ALL


def audit_results(results, source):
    methods = {"best_single", "cocoa", "cocoa_adaptive", "confidence_cascade", "exact_plurality",
               "focal_diversity_pruning", "forward_selection", "independent_coverage", "no_channels",
               "no_confidence", "no_selection_split", "oracle_coverage", "random_subset",
               "second_order_coverage", "self_consistency", "static_routing", "top_k"}
    if source == "milu":
        methods.add("greedy_mi_multiclass")
    languages = XQUAD_ALL if source == "xquad" else MILU_ALL
    # Every planned method has a one-call option in the research roster.
    expected = {(seed, budget, method, language) for seed in SEEDS for budget in BUDGETS
                for method in methods for language in (*languages, "macro")}
    keys = {(int(row["seed"]), float(row["budget"]), row["method"], row["language"]) for row in results}
    if len(results) != len(expected) or keys != expected:
        raise ValueError("Missing, duplicated, or unexpected baseline results")
    for row in results:
        if row["status"] != "ok" or not 0 <= float(row["accuracy"]) <= 1 or int(row["n"]) <= 0:
            raise ValueError("Invalid held-out baseline result")
        if row["language"] == "macro" and not 0 < float(row["selection_cost"]) <= float(row["budget"]) + 1e-8:
            raise ValueError("Invalid selection cost at the requested budget")


def audit_exports(path, names, expected, source):
    tasks = json.loads((path / "tasks.json").read_text(encoding="utf-8"))
    task_lookup = {row["id"]: row for row in tasks}
    if len(task_lookup) != expected or len(tasks) != expected:
        raise ValueError(f"Expected {expected} distinct tasks")
    for seed in SEEDS:
        seen = set()
        group_splits = {}
        files = list((path / f"seed_{seed}").glob("*.npz"))
        clusters = {}
        for file in files:
            with np.load(file, allow_pickle=False) as arrays:
                cluster = str(arrays["cluster"])
                split = str(arrays["split"])
                ids = arrays["task_ids"].tolist()
                z, ans, conf = arrays["Z"], arrays["ans"], arrays["conf"]
                if z.shape != ans.shape or z.shape != conf.shape or z.shape != (len(ids), len(names)):
                    raise ValueError(f"Inconsistent matrix dimensions: {file}")
                if arrays["model_names"].tolist() != names:
                    raise ValueError(f"Unexpected model order: {file}")
                if np.any((z != 0) & (z != 1)) or not np.isfinite(conf).all() or np.any((conf < 0) | (conf > 1)):
                    raise ValueError(f"Invalid correctness or confidence values: {file}")
                if set(ids) & seen or len(set(ids)) != len(ids):
                    raise ValueError(f"Repeated task ID: {file}")
                seen.update(ids)
                for group in arrays["groups"].tolist():
                    if group_splits.setdefault(group, split) != split:
                        raise ValueError(f"Group crosses splits: {group}")
                if source == "milu" and not np.array_equal(z, ans == arrays["y"][:, None]):
                    raise ValueError(f"Correctness is inconsistent with the MCQ labels: {file}")
                for task_id, group in zip(ids, arrays["groups"].tolist(), strict=True):
                    task = task_lookup.get(task_id)
                    if task is None or task["cluster"] != cluster or task["group"] != group:
                        raise ValueError(f"Exported task, cluster, or group does not match the source: {task_id}")
                    if task.get("translated") and not task.get("translation_group_known") and split != "test":
                        raise ValueError(f"Unlinked translated MILU task is outside the test split: {task_id}")
                clusters.setdefault(cluster, set()).add(split)
        if seen != set(task_lookup) or any(parts != {"calibration", "selection", "test"} for parts in clusters.values()):
            raise ValueError(f"Missing tasks or splits for seed {seed}")
        expected_languages = XQUAD_ALL if source == "xquad" else MILU_ALL
        if set(clusters) != set(expected_languages):
            raise ValueError(f"Missing {source} languages for seed {seed}")


def audit_research(source):
    path = OUTPUT / ("xquad_neural_research_full" if source == "xquad" else "milu_full")
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    expected = [(repo, revision) for repo, revision, _ in ROSTER]
    actual = [(m["name"], m.get("checkpoint_revision")) for m in manifest["models"]]
    if actual != expected:
        raise ValueError("Manifest model list differs from the pinned research roster")
    task_count = sum(manifest["task_counts"].values())
    if task_count != {"xquad": 15470, "milu": 79605}[source]:
        raise ValueError(f"{source} export does not contain all distinct pinned test questions")
    audit_exports(path, [repo for repo, _ in expected], task_count, source)
    with (path / "results.csv").open(encoding="utf-8", newline="") as stream:
        audit_results(list(csv.DictReader(stream)), source)
    required = {(seed, budget) for seed in SEEDS for budget in BUDGETS}
    from matched_top_k import matched_analysis

    matched = path / "matched_top_k.csv"
    if not matched.is_file():
        matched_analysis(path)
    with matched.open(encoding="utf-8", newline="") as stream:
        comparisons = list(csv.DictReader(stream))
    if (len(comparisons) != len(required)
            or {(int(row["seed"]), float(row["budget"])) for row in comparisons} != required
            or any(row["matched_mean_cost"] != "True" for row in comparisons)):
        raise ValueError("Missing or unequal-cost Top k comparisons")
    for name in ("accuracy_cost.png", "cofailure_by_language.png", "pair_dependence.csv",
                 "team_audit.csv", "confidence.csv", "paired_comparisons.csv",
                 "fitted_scaling.csv", "failure_slices.csv", "failure_cases_for_annotation.json"):
        if not (path / name).is_file():
            raise ValueError(f"Missing research output: {name}")
    with (path / "fitted_scaling.csv").open(encoding="utf-8", newline="") as stream:
        scaling = list(csv.DictReader(stream))
    observed = {(int(row["seed"]), row["language"], int(row["pool_size"]), float(row["budget"]))
                for row in scaling}
    languages = XQUAD_ALL if source == "xquad" else MILU_ALL
    conditions = {(seed, language, size, budget) for seed in SEEDS for language in languages
                  for size in (50, 100, 200) for budget in (3, 5, 8)}
    if len(scaling) != len(conditions) or observed != conditions:
        raise ValueError("Fitted scaling did not cover all planned conditions")
    if any(not 0 <= float(row["calibration_coverage"]) <= float(row["certificate_upper"]) <= 1
           for row in scaling):
        raise ValueError("Invalid fitted scaling coverage certificate")
    print(f"Verified {task_count} tasks, {len(expected)} checkpoints and {len(SEEDS)} seeds for {source}.")


def main():
    audit_research(os.environ.get("COCOA_DATASET", "xquad"))


if __name__ == "__main__":
    main()
