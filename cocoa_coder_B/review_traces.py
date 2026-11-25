import json
from pathlib import Path

import numpy as np

from dataset import normalize
from inference import parse_output
from review_metrics import token_f1


def load_trace(path):
    rows = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        task = str(entry["id"])
        if task in rows:
            raise ValueError(f"Duplicate held-out task {task}")
        cost = float(entry["cost"])
        if not np.isfinite(cost) or cost < 0:
            raise ValueError(f"Invalid measured cost for {task}")
        rows[task] = entry
    return rows


def compare_external(tasks, policy, baseline):
    # Compare actual held-out traces only. Never substitute one method for another.
    ids = {str(row["id"]) for row in tasks}
    if not ids or set(policy) != ids or set(baseline) != ids:
        raise ValueError("Both traces must cover every supplied held-out task exactly once")
    output = []
    for row in tasks:
        task = str(row["id"])
        a, b = policy[task], baseline[task]
        left, right = str(a["answer"]), str(b["answer"])
        if row["kind"] == "mcq":
            left_ok, right_ok = (int(parse_output(row, text) == row["label"]) for text in (left, right))
            left_f1, right_f1 = None, None
        else:
            gold = row["references"]
            gold_norm = {normalize(r) for r in gold}-{""}
            left_ok, right_ok = (int(normalize(text) in gold_norm) for text in (left, right))
            left_f1, right_f1 = (token_f1(text,gold) for text in (left, right))
        output.append(dict(task=task, language=row["cluster"], group=row["group"],
                           exact_left=left_ok, exact_right=right_ok,
                           f1_left=left_f1, f1_right=right_f1,
                           left_cost=float(a["cost"]), right_cost=float(b["cost"]),
                           exact_cost_match=bool(np.isclose(float(a["cost"]),float(b["cost"]),rtol=0,atol=1e-9))))
    return output
