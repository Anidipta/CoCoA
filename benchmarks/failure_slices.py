import json
import os
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from time import sleep

import numpy as np

from run import OUTPUT, write_csv, write_json


def dominant_script(question):
    supported = {"ARABIC", "BENGALI", "DEVANAGARI", "GUJARATI", "GURMUKHI", "KANNADA",
                 "LATIN", "MALAYALAM", "ORIYA", "TAMIL", "TELUGU"}
    counts = Counter()
    for character in question:
        if character.isalpha():
            script = unicodedata.name(character, "OTHER").split()[0]
            counts[script if script in supported else "OTHER"] += 1
    return counts.most_common(1)[0][0] if counts else "OTHER"


def read_split(source, seed, tasks):
    by_slice = defaultdict(list)
    for path in sorted((source / f"seed_{seed}").glob("*_test.npz")):
        with np.load(path, allow_pickle=False) as arrays:
            ids = arrays["task_ids"].tolist()
            matrix = arrays["Z"]
            for task_id, correct in zip(ids, matrix, strict=True):
                task = tasks[task_id]
                key = task["cluster"], task.get("topic") or "unknown", dominant_script(task["question"])
                by_slice[key].append((task_id, correct))
    return by_slice


def summarize(records):
    z = np.stack([correct for _, correct in records])
    fail = (z == 0)
    failures = fail.sum(axis=1)
    total_models = z.shape[1]
    p = fail.mean(axis=0)
    denominator = total_models * (total_models - 1)
    pair = float(np.mean(failures * (failures - 1)) / denominator) if denominator else None
    independent = float((p.sum() ** 2 - p @ p) / denominator) if denominator else None
    return dict(tasks=len(z), agents=total_models, mean_accuracy=float(z.mean()),
                all_agents_wrong=float((failures == total_models).mean()), observed_pair_failure=pair,
                independent_pair_failure=independent,
                excess_pair_failure=pair - independent if denominator else None)


def case_sample(records, tasks, per_language=5):
    queues = defaultdict(list)
    for task_id, correct in records:
        row = tasks[task_id]
        queues[row["cluster"]].append((int((correct == 0).sum()), task_id))
    taken = set()
    result = []
    for _, candidates in sorted(queues.items()):
        added = 0
        for failures, task_id in sorted(candidates, key=lambda item: (-item[0], item[1])):
            task = tasks[task_id]
            if task["group"] in taken:
                continue
            taken.add(task["group"])
            result.append(dict(task_id=task_id, language=task["cluster"], topic=task["topic"],
                               script=dominant_script(task["question"]), failed_agents=failures,
                               question=task["question"], annotation=None))
            added += 1
            if added == per_language:
                break
    return result


def failure_slices(source):
    metadata = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    tasks = {row["id"]: row for row in json.loads((source / "tasks.json").read_text(encoding="utf-8"))}
    rows = []
    for seed in metadata["seeds"]:
        slices = read_split(source, seed, tasks)
        if {key[0] for key in slices} != set(metadata["task_counts"]):
            raise ValueError(f"Incomplete held-out matrix exports for seed {seed}")
        for (language, topic, script), records in sorted(slices.items()):
            rows.append(dict(seed=seed, language=language, topic=topic, script=script, **summarize(records)))
        if seed == metadata["seeds"][0]:
            flat = [record for records in slices.values() for record in records]
            write_json(source / "failure_cases_for_annotation.json", case_sample(flat, tasks))
    write_csv(source / "failure_slices.csv", rows)
    print(f"Failure analysis: {len(rows)} held-out language, topic and script slices", flush=True)


def main():
    source = Path(os.environ.get("COCOA_ANALYSIS_SOURCE", str(OUTPUT / "xquad_neural_research_full")))
    pid = os.environ.get("COCOA_ANALYSIS_PRIMARY_PID")
    if pid:
        import psutil

        while not (source / "results.csv").exists() and psutil.pid_exists(int(pid)):
            sleep(30)
    if not (source / "results.csv").exists():
        raise FileNotFoundError(f"The prerequisite evaluation has not completed: {source}")
    failure_slices(source)


if __name__ == "__main__":
    main()
