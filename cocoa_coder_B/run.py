import json
import os
import sys
from collections import Counter
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np

from config import (BOOTSTRAPS, BUDGETS, CHANNEL_THRESHOLD, MAX_TEAM, MILU_ALL, MILU_LANGUAGES,
                    OUTPUT, ROOT, SEEDS, XQUAD_ALL, XQUAD_LANGUAGES)

sys.path[:0] = [str(ROOT), str(ROOT / "cocoa_coder_A")]

from analysis import comparisons, confidence_audit, dependence, figures, team_audit, write_csv
from baselines import allocate, evaluate, generate_options
from cocoa.core import stats_from_Z
from cocoa.synth import gen_answers, gen_copula, make_world
from cocoa.tool_d import Calibrator
from cocoa_maths.statistics import second_order_coverage
from dataset import digest, full_milu_rows, milu_rows, read_rows, split_rows, write_json, xquad_rows
from inference import collect, matrices


def synthetic_data():
    rng = np.random.default_rng(1024)
    world = make_world(N=8, n_clusters=3, seed=11)
    models = [dict(name=f"synthetic_{i}", cost=1 + i % 3) for i in range(8)]
    rows, answers, scores, truths, correctness = [], [], [], [], []
    for lang, params in zip(("synthetic_hi", "synthetic_ta", "synthetic_bn"), world["clusters"]):
        z, margin = gen_copula(300, **params, rng=rng)
        y, ans, conf = gen_answers(margin, rng)
        repeat_ans, repeat_conf = [ans], [conf]
        for _ in range(MAX_TEAM - 1):
            noisy = margin + rng.normal(0, .55, margin.shape)
            wrong = (y[:, None] + rng.integers(1, 4, margin.shape)) % 4
            repeat_ans.append(np.where(noisy > 0, y[:, None], wrong))
            repeat_conf.append(1 / (1 + np.exp(-noisy)))
        answers.append(np.stack(repeat_ans, axis=2))
        scores.append(np.stack(repeat_conf, axis=2))
        correctness.append((answers[-1] == y[:, None, None]).astype(np.uint8))
        truths.append(y)
        for i in range(len(z)):
            key = f"{lang}:{i}"
            rows.append(dict(id=key, group=key, cluster=lang, topic=f"topic_{i % 3}", kind="mcq"))
    return rows, models, tuple(np.concatenate(x) for x in (answers, scores, correctness, truths))


def real_data(mode, maximum):
    full = os.environ.get("COCOA_FULL_DATA") == "1"
    if mode.startswith("xquad"):
        rows = xquad_rows(XQUAD_ALL if full else XQUAD_LANGUAGES, OUTPUT / "source",
                          (maximum or None) if full else maximum or 180)
    elif mode == "milu":
        if full and not maximum:
            rows = full_milu_rows(MILU_ALL, OUTPUT / "datasets" / "milu_full.jsonl")
        else:
            rows = milu_rows(MILU_ALL if full else MILU_LANGUAGES, maximum or None)
    elif mode == "local":
        rows = read_rows(os.environ["COCOA_ROWS"])
    else:
        raise ValueError(f"Unknown COCOA_RUN mode: {mode}")
    lexical = [dict(name=name, cost=1) for name in
               ("overlap_span", "number_span", "frequent_span", "rare_span")]
    if mode.startswith("xquad_lexical"):
        models = lexical
    else:
        models = json.loads(os.environ["COCOA_MODELS"])
        if any(not m.get("checkpoint") for m in models):
            raise ValueError("Each model needs a Transformers checkpoint")
        if mode == "xquad_mixed_review":
            models = lexical + models
    if not models or len({m["name"] for m in models}) != len(models):
        raise ValueError("Supply a nonempty list of uniquely named models")
    if any(type(m["cost"]) is not int or m["cost"] <= 0 for m in models):
        raise ValueError("Each model cost must be a positive integer")
    cache = OUTPUT / "outputs.sqlite"
    data = collect(rows, models, cache, 1)
    primary = matrices(rows, models, data, 1)[2][:, :, 0]
    repeats = set()
    for seed in SEEDS:
        for cluster, parts in split_rows(rows, seed).items():
            winner = int(np.argmax(primary[parts["calibration"]].mean(axis=0)))
            repeats.add((cluster, models[winner]["name"]))
    data = collect(rows, models, cache, MAX_TEAM, repeats=repeats, existing=data)
    for model in models:
        if model.get("choice_onnx") or model.get("generation_onnx"):
            model["primary_backend_counts"] = dict(Counter(
                data[row["id"], model["name"], 0].get("backend", "pytorch-fp32") for row in rows))
    return rows, models, matrices(rows, models, data, MAX_TEAM)


def make_fronts(parts_by_cluster, splits, mappings, costs):
    fronts = {}
    for lang, options in mappings.items():
        parts = parts_by_cluster[lang]
        cal, val = splits[lang]["calibration"], splits[lang]["selection"]
        cal_accuracy, _, covariance = stats_from_Z(parts[2][cal, :, 0])
        scores_by_split = {"calibration": {}, "selection": {}}
        fronts[lang] = {}
        for method, candidates in options.items():
            split = "calibration" if method == "no_selection_split" else "selection"
            index = cal if split == "calibration" else val
            scores = scores_by_split[split]
            entries = []
            for option in dict.fromkeys(candidates):
                # Share identical evaluations across methods on the same split.
                if option not in scores:
                    ok, paid = evaluate(parts, index, option, costs)
                    scores[option] = ok.mean(), paid.mean()
                score, mean_cost = scores[option]
                if method == "independent_coverage":
                    score = 1 - np.prod(1 - cal_accuracy[list(option[0])])
                if method == "second_order_coverage":
                    score = second_order_coverage(cal_accuracy, covariance, option[0])
                entries.append((mean_cost, score, option))
            fronts[lang][method] = entries
    return fronts


def calibrated_parts(answers, scores, correct, splits):
    result = {}
    for lang, index in splits.items():
        cal = index["calibration"]
        model = Calibrator().fit(scores[cal, :, 0], correct[cal, :, 0])
        calibrated = np.stack([model.transform(scores[:, :, i]) for i in range(scores.shape[2])], axis=2)
        result[lang] = answers, calibrated, correct
    return result


def run_seed(rows, data, costs, names, seed):
    ans, score, z, labels = data
    rng = np.random.default_rng(seed)
    splits = split_rows(rows, seed)
    calibrated = calibrated_parts(ans, score, z, splits)
    mappings = {}
    for lang, index in splits.items():
        options = generate_options(calibrated[lang], index["calibration"], costs, MAX_TEAM,
                                   CHANNEL_THRESHOLD, rng, labels)
        options["no_selection_split"] = options["cocoa"]
        mappings[lang] = options
    fronts = make_fronts(calibrated, splits, mappings, costs)
    methods = sorted(set.intersection(*(set(m) for m in fronts.values())))
    results, predictions = [], {}
    for budget in BUDGETS:
        predictions[budget] = {}
        for method in methods:
            start = perf_counter()
            plan = allocate([fronts[c][method] for c in splits], budget)
            seconds = perf_counter() - start
            if plan is None:
                results.append(dict(seed=seed, budget=budget, method=method, language="macro", status="infeasible"))
                continue
            pooled, groups, weights, out = [], [], [], []
            validation_costs = []
            for lang, option in zip(splits, plan):
                test = splits[lang]["test"]
                ok, used = evaluate(calibrated[lang], test, option, costs)
                selected = next(entry for entry in fronts[lang][method] if entry[2] == option)
                validation_costs.append(selected[0])
                pooled.extend(ok)
                weights.extend([1 / len(test)] * len(test))
                groups.extend(rows[i]["group"] for i in test)
                result = dict(seed=seed, budget=budget, method=method, language=lang, n=len(test),
                              status="ok", accuracy=float(ok.mean()), cost=float(used.mean()),
                              selection_score=selected[1], selection_cost=selected[0], rule=option[1],
                              gate=option[2], team="|".join(names[i] for i in option[0]))
                if "translated" in rows[test[0]]:
                    translated = np.asarray([rows[i]["translated"] for i in test])
                    for name, mask in (("native", ~translated), ("translated", translated)):
                        result[f"{name}_n"] = int(mask.sum())
                        result[f"{name}_accuracy"] = float(ok[mask].mean()) if mask.any() else None
                out.append(result)
            cost = np.mean([r["cost"] for r in out])
            results.extend(out)
            results.append(dict(seed=seed, budget=budget, method=method, language="macro", status="ok",
                                n=len(pooled), accuracy=np.average(pooled, weights=weights), cost=cost,
                                selection_score=np.mean([r["selection_score"] for r in out]),
                                selection_cost=np.mean(validation_costs), test_within_budget=cost <= budget + 1e-10,
                                allocation_seconds=seconds))
            predictions[budget][method] = (np.asarray(pooled), cost, groups, np.asarray(weights))
    return (results, dependence(rows, z[:, :, 0], splits, names, seed),
            team_audit((ans, score, z), splits, costs, seed), comparisons(predictions, seed, BOOTSTRAPS), splits,
            confidence_audit(calibrated, score, splits, names, seed))


def export_matrices(path, data, splits, names, costs, rows):
    ans, score, z, y = data
    for lang, parts in splits.items():
        for part, ids in parts.items():
            filename = f"{digest(lang)[:12]}_{part}.npz"
            np.savez_compressed(path / filename, Z=z[ids, :, 0], ans=ans[ids, :, 0],
                                conf=score[ids, :, 0], y=y[ids], kappa=costs, w_c=1/len(splits),
                                task_ids=[rows[i]["id"] for i in ids], groups=[rows[i]["group"] for i in ids],
                                model_names=names, cluster=lang, split=part)


def software_versions():
    versions = {}
    for name in ("numpy", "scipy", "scikit-learn", "torch", "transformers", "datasets"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return versions


def run_experiment(mode):
    maximum = int(os.environ.get("COCOA_LIMIT", "0"))
    rows, models, data = synthetic_data() if mode == "synthetic" else real_data(mode, maximum)
    names = [model["name"] for model in models]
    costs = np.asarray([model["cost"] for model in models], dtype=float)
    out = OUTPUT / (mode + "_full" if os.environ.get("COCOA_FULL_DATA") == "1" else mode)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "manifest.json", dict(mode=mode, date=str(date.today()), models=models,
               sources=sorted({r["source"] for r in rows if "source" in r}), seeds=SEEDS, budgets=BUDGETS,
               software=software_versions(),
               task_counts=dict(Counter(r["cluster"] for r in rows)), cost_unit="configured call units",
               source_licenses={"milu": "CC BY 4.0", "xquad": "CC BY-SA 4.0"},
               metric="MCQ correctness or normalized exact match against any XQuAD answer",
               generation_y="Sentinel -1. Use Z; answer IDs are task-local and references may have aliases.",
               milu_translation_policy="Unlinked translations are test-only. Translated originals may overlap "
                                       "in content across languages because the source supplies no alignment IDs.",
               source_citations={"milu": "https://aclanthology.org/2025.naacl-long.507/",
                                 "xquad": "https://aclanthology.org/2024.acl-long.595/"},
               cluster_weighting="equal", select_threshold=CHANNEL_THRESHOLD, max_team=MAX_TEAM))
    write_json(out / "tasks.json", rows)
    all_results, pairs, audit, comparisons_all, confidence_all = [], [], [], [], []
    for seed in SEEDS:
        seed_out = out / f"seed_{seed}"
        seed_out.mkdir(exist_ok=True)
        results, dependence_rows, audit_rows, statistics, splits, confidence = run_seed(rows, data, costs, names, seed)
        export_matrices(seed_out, data, splits, names, costs, rows)
        all_results.extend(results)
        pairs.extend(dependence_rows)
        audit.extend(audit_rows)
        comparisons_all.extend(statistics)
        confidence_all.extend(confidence)
    selections = Counter((r["language"], r["budget"], r["method"], r["team"]) for r in all_results if "team" in r)
    plurality_optima = {(r["seed"], r["budget"]): r["selection_score"] for r in all_results
                        if r["method"] == "exact_plurality" and r["language"] == "macro" and r["status"] == "ok"}
    for row in all_results:
        key = row["seed"], row["budget"]
        comparable = {"top_k", "random_subset", "best_single", "forward_selection", "greedy_mi_multiclass",
                      "focal_diversity_pruning", "static_routing", "exact_plurality", "no_confidence"}
        if row["language"] == "macro" and row["status"] == "ok" and row["method"] in comparable:
            row["selection_gap_to_exact_plurality"] = plurality_optima[key] - row["selection_score"]
    write_csv(out / "selection_frequency.csv", [dict(language=c, budget=b, method=m, team=t, seeds=n)
                for (c,b,m,t),n in sorted(selections.items())])
    write_csv(out / "results.csv", all_results)
    write_csv(out / "pair_dependence.csv", pairs)
    write_csv(out / "team_audit.csv", audit)
    write_csv(out / "paired_comparisons.csv", comparisons_all)
    write_csv(out / "confidence.csv", confidence_all)
    figures(out, [r for r in all_results if r["status"] == "ok"], pairs)
    print(f"{mode}: {len(rows)} tasks, {len(models)} agents, {len(SEEDS)} seeds -> {out}", flush=True)


def main():
    for mode in os.environ.get("COCOA_RUN", "synthetic,xquad_lexical").split(","):
        run_experiment(mode.strip())


if __name__ == "__main__":
    main()
