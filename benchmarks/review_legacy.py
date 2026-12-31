import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from run_review import panel_from_cache, write_csv
from baselines import evaluate
from cocoa.tool_d import Calibrator
from config import OUTPUT
from dataset import digest
from matched_top_k import compare_language
from review_metrics import subgroup_summary


BASE_METHODS = {"best_single","top_k","exact_plurality","focal_diversity_pruning","cocoa",
                "no_channels","cocoa_adaptive","no_confidence","oracle_coverage"}


def replay_legacy(source, panel, destination):
    # Confirm exact-match predictions before attaching the F1 score to them.
    row_index = {task:i for i,task in enumerate(panel["ids"])}
    names = panel["names"].tolist()
    grouped, paired = defaultdict(list), defaultdict(list)
    with (source/"results.csv").open(encoding="utf8",newline="") as stream:
        plans = [r for r in csv.DictReader(stream) if r["language"]!="macro" and
                 r["status"]=="ok" and r["method"] in BASE_METHODS]
    matrices = {}
    rng = np.random.default_rng(71)
    for row in plans:
        key = row["seed"],row["language"]
        if key not in matrices:
            stem = source/f"seed_{key[0]}"/digest(key[1])[:12]
            data = []
            for split in ("calibration","test"):
                with np.load(stem.with_name(f"{stem.name}_{split}.npz"),allow_pickle=False) as a:
                    data.append({name:a[name] for name in ("Z","ans","conf","groups","model_names","kappa","task_ids")})
            cal,test = data
            calibrated = Calibrator().fit(cal["conf"],cal["Z"]).transform(test["conf"])
            idx = [row_index[id] for id in test["task_ids"]]
            if not np.array_equal(panel["z"][idx],test["Z"]) or names!=test["model_names"].tolist():
                raise ValueError("Cached raw answers do not align with the source panel")
            matrices[key] = cal,test,(test["ans"][:,:,None],calibrated[:,:,None],test["Z"][:,:,None]),idx
        cal,test,parts,idx = matrices[key]
        members = tuple(names.index(name) for name in row["team"].split("|"))
        option = members,row["rule"],float(row["gate"]) if row["gate"] else None
        trial = np.arange(len(idx))
        exact,paid = evaluate(parts,trial,option,test["kappa"])
        if not np.isclose(exact.mean(),float(row["accuracy"])) or not np.isclose(paid.mean(),float(row["cost"])):
            raise ValueError("Archived policy does not reproduce")
        f1,_ = evaluate(parts,trial,option,test["kappa"],panel["f1"][idx])
        grouped[row["method"],int(row["budget"])].append((exact.mean(),f1.mean(),paid.mean()))
        if row["method"]=="cocoa":
            a,b,_,groups = compare_language(row,cal,test)
            paired[key[0],int(row["budget"])].append((a.astype(float)-b,groups,
                                                       np.full(len(a),1/len(a))))
    summary = []
    for (method,budget),results in sorted(grouped.items()):
        exact,f1,cost = np.mean(results,axis=0)
        summary.append(dict(method=method,budget=budget,accuracy=exact,token_f1=f1,cost=cost))
    tests = []
    for (seed,budget),blocks in sorted(paired.items()):
        differences,groups,weights = (np.concatenate([b[i] for b in blocks]) for i in range(3))
        # Each source group contributes its weighted sum over languages to the macro average.
        _, ix = np.unique(groups,return_inverse=True)
        ng = len(set(groups))
        grouped_diff = np.bincount(ix,weights=differences*weights)*ng/weights.sum()
        tests.append(dict(seed=seed,budget=budget,**subgroup_summary(
            grouped_diff,np.arange(ng),rng,999,.005)))
    destination.mkdir(parents=True,exist_ok=True)
    write_csv(destination/"legacy_token_f1.csv",summary)
    write_csv(destination/"legacy_tost.csv",tests)
    return summary


def main():
    source = Path(os.environ.get("COCOA_REVIEW_SOURCE", str(OUTPUT/"xquad_lexical_full")))
    destination = Path(os.environ.get("COCOA_REVIEW_OUTPUT",str(OUTPUT/"review_round2_legacy")))
    cache = Path(os.environ.get("COCOA_REVIEW_CACHE",str(OUTPUT/"outputs.sqlite")))
    replay_legacy(source,panel_from_cache(source,cache),destination)


if __name__=="__main__":
    main()
