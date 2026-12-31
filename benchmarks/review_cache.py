import json
import sqlite3
from contextlib import closing
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np

from dataset import digest
from inference import cache_model_options, matrices, prompt_for
from review_metrics import token_f1


def full_span_f1(rows, models, records, draws):
    # Score each cached candidate once and let policy evaluation pick its output.
    if not all(row["kind"] == "generation" for row in rows):
        return None
    result = np.zeros((len(rows), len(models), draws), dtype=np.float32)
    memo = {}
    for i, row in enumerate(rows):
        references = tuple(row["references"])
        for j, model in enumerate(models):
            for draw in range(draws):
                entry = records.get((row["id"], model["name"], draw))
                if entry is None:
                    continue
                key = entry["raw"], references
                if key not in memo:
                    memo[key] = token_f1(*key)
                result[i, j, draw] = memo[key]
    return result


def read_primary(rows, models, path):
    cache = path.resolve()
    checkpoint_root = cache.parent / "checkpoints"
    records = {}
    with closing(sqlite3.connect(cache.as_uri() + "?mode=ro", uri=True)) as db:
        origin = db.execute("SELECT checkpoint_root FROM cache_origin WHERE id=1").fetchone()[0]
        windows = PureWindowsPath(origin)
        origin_path = windows if windows.is_absolute() else PurePosixPath(origin)
        configs = [cache_model_options({k:v for k,v in model.items() if k != "primary_backend_counts"},
                                       checkpoint_root, origin_path) for model in models]
        for row in rows:
            prompt = prompt_for(row)
            for model, config in zip(models, configs, strict=True):
                version = "inference-v4" if "checkpoint" in model else "inference-v3"
                key = digest([version, config, prompt, 0])
                hit = db.execute("SELECT payload FROM output WHERE key=?", (key,)).fetchone()
                if hit is None:
                    raise ValueError(f"Incomplete primary panel for {model['name']} at task {row['id']}")
                records[row["id"], model["name"], 0] = json.loads(hit[0])
    return records


def panel_from_cache(source, cache, include_flan=False):
    from run_research import ROSTER

    source = Path(source)
    rows = json.loads((source / "tasks.json").read_text(encoding="utf-8"))
    models = json.loads((source / "manifest.json").read_text(encoding="utf-8"))["models"]
    if include_flan:
        if any(row["kind"] != "generation" for row in rows):
            raise ValueError("The cached FLAN plus lexical panel requires XQuAD")
        repo, revision, chat = ROSTER[0]
        if any(model["name"] == repo for model in models):
            raise ValueError("FLAN-T5-small already appears in this panel")
        checkpoint = cache.resolve().parent / "checkpoints" / f"{repo.replace('/', '--')}--{revision[:12]}"
        models = [*models, dict(name=repo, checkpoint=str(checkpoint), checkpoint_revision=revision,
                                chat_template=chat, cost=1, batch_size=4, max_context=1024)]
    records = read_primary(rows, models, cache)
    ans, conf, z, _ = matrices(rows, models, records, 1)
    blocked = {r["group"] for r in rows if r.get("translated") and not r.get("translation_group_known")}
    elapsed = [[records[r["id"], m["name"], 0].get("seconds", np.nan) for m in models] for r in rows]
    return dict(ids=np.array([r["id"] for r in rows]), groups=np.array([r["group"] for r in rows]),
                language=np.array([r["cluster"] for r in rows]), questions=np.array([r["question"] for r in rows]),
                ans=ans[:, :, 0], conf=conf[:, :, 0], z=z[:, :, 0], names=np.array([m["name"] for m in models]),
                cost=np.array([m["cost"] for m in models], dtype=float), elapsed=np.asarray(elapsed),
                test_only=np.array([r["group"] in blocked for r in rows]),
                f1=full_span_f1(rows, models, records, 1))
