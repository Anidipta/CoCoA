"""Run grouped reviewer audits after exporting a complete aligned prediction panel.

Set COCOA_REVIEW_SOURCE and COCOA_REVIEW_OUTPUT to override the default paths.
COCOA_REVIEW_BUDGETS accepts comma-separated ceilings. COCOA_REVIEW_COSTS points
to a JSON map of agent names to common integer cost ticks. COCOA_REVIEW_TRACES
can point to a JSON list of tasks, cocoa and baseline paths for trace comparisons.
Each trace row requires id, answer and measured cost in the same unit.
For token-F1 and cached per-call timing, set COCOA_REVIEW_CACHE to the prediction
database. COCOA_REVIEW_ADD_FLAN=1 adds the cached FLAN-T5-small column to the
lexical XQuAD source. Run review_figures with the same output path to summarize
cross-fitted tables and render plots. The full neural source is produced by the
research runner before these offline analyses are run.
"""

import json
import os
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import beta, t

from config import OUTPUT, ROOT
sys.path.insert(0, str(ROOT))

from analysis import write_csv
from baselines import allocate, evaluate, voters
from cocoa_maths.statistics import grouped_interval
from dataset import read_rows, write_json
from review_metrics import evaluate_language, fair_allocate, folds, load_panel, paired_bernstein, subgroup_summary
from review_cache import panel_from_cache
from review_traces import compare_external, load_trace


def read_costs(panel):
    configured = os.environ.get("COCOA_REVIEW_COSTS")
    if not configured:
        return np.asarray(panel["cost"], dtype=float)
    values = json.loads(Path(configured).read_text(encoding="utf-8"))
    costs = np.asarray([values[str(name)] for name in panel["names"]], dtype=float)
    if not np.all(np.isfinite(costs) & (costs > 0) & (costs == np.round(costs))):
        raise ValueError("Provide positive integral cost ticks for every agent")
    return costs


def matched_top_k(audit, option, costs):
    # When costs differ, restrict the comparator to teams with the exact target cost.
    chosen, rule, _ = option
    target = costs[list(chosen)].sum()
    rank = audit["rank"]
    teams = [team for team in combinations(rank, len(chosen)) if costs[list(team)].sum() == target]
    if not teams or rule == "adaptive":
        return None
    return teams[0], "plurality", None


def corrected_paired(fold_deltas, ratios, margin):
    # Nadeau--Bengio variance approximation for overlapping training sets.
    n = len(fold_deltas)
    estimate = np.mean(fold_deltas)
    se = np.sqrt((1/n + np.mean(ratios))*np.var(fold_deltas,ddof=1))
    low, high = estimate + t.ppf([.025,.975],n-1)*se
    lo90, hi90 = estimate + t.ppf([.05,.95],n-1)*se
    return dict(delta=float(estimate), low=float(low), high=float(high),
                tost_low=float(lo90), tost_high=float(hi90), equivalent=bool(se>0 and lo90 > -margin and hi90 < margin))


def stopped_error(pred, paid, full, groups):
    early = paid < full - 1e-9
    keys = np.unique(groups[early])
    # A triggered question group is an error if any early answer in it is wrong.
    failures = sum(bool(np.any(~pred[early & (groups==g)].astype(bool))) for g in keys)
    n = len(keys)
    return dict(triggered_rows=int(early.sum()), triggered_groups=n, error_groups=failures,
                lower=float(beta.ppf(.025,failures,n-failures+1)) if failures else 0.,
                upper=float(beta.ppf(.975,failures+1,n-failures)) if failures<n else 1.)


def vote_audit(audit, option):
    team, rule, _ = option
    test = audit["tests"]
    pred, _ = audit["outcomes"](option)
    available = audit["z"][test][:, team].any(axis=1)
    _, scores = voters(audit["ans"][test][:, team], audit["conf"][test][:, team])
    ties = (scores == scores.max(axis=1, keepdims=True)) & (scores >= 0)
    eligible = np.any(ties & audit["z"][test][:, team], axis=1)
    missed = available & ~pred[test]
    return dict(unavailable=int((~available).sum()), covered=int(available.sum()),
                vote_lost=int((missed & ~eligible).sum()), tie_lost=int((missed & eligible).sum()))


def quality_cost_plot(summary, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = ("unrestricted", "adaptive", "learned_ranker", "top_k", "fair", "channel_1.8",
               "learned_router", "confidence_cascade", "best_single")
    fig, ax = plt.subplots(figsize=(7.4,4.3))
    limits = []
    for method in methods:
        points = sorted((p for p in summary if p["method"]==method),key=lambda p:p["cost"])
        if not points:
            continue
        score = np.array([p["accuracy"] for p in points])
        low, high = (np.array([p[k] for p in points]) for k in ("low","high"))
        ax.errorbar([p["cost"] for p in points], 100*score,
                    yerr=100*np.maximum(0,[score-low,high-score]),
                    marker="o", capsize=3, label=method.replace("_"," "))
        limits.extend(100*np.concatenate([low,high,score]))
    ax.set(xlabel="Realized mean cost (configured units)", ylabel="Language-macro accuracy (%)")
    if limits:
        lower,upper = min(limits),max(limits)
        padding = max(.15,.12*(upper-lower))
        ax.set_ylim(max(0,lower-padding),min(100,upper+padding))
    ax.legend(fontsize=7, ncols=3, loc="upper center", bbox_to_anchor=(.5,-.19), frameon=False)
    fig.tight_layout()
    fig.savefig(destination)
    plt.close(fig)


def summarize(predictions, repeats, rng, expected_rows):
    grouped = {}
    for (method,budget), blocks in predictions.items():
        rows, pred, paid, groups, lang = (np.concatenate([b[i] for b in blocks]) for i in range(5))
        if len(np.unique(rows)) != expected_rows:
            continue
        _, index, counts = np.unique(lang, return_inverse=True, return_counts=True)
        weights = 1/counts[index]
        lo,hi = grouped_interval(pred, groups, repeats, rng, weights)
        grouped[method,budget] = dict(method=method,budget=budget,n=len(rows),
                                    accuracy=float(np.average(pred,weights=weights)),
                                    cost=float(np.average(paid,weights=weights)),low=lo,high=hi)
    for p in grouped.values():
        p["pareto"] = not any(q["cost"] <= p["cost"] and q["accuracy"] >= p["accuracy"] and
                              (q["cost"] < p["cost"] or q["accuracy"] > p["accuracy"])
                              for q in grouped.values())
    return list(grouped.values())


def run_review(panel, destination, budgets, n_folds=5, maximum=3, repeats=200, channel_repeats=30, margin=.005):
    if n_folds < 3 or maximum < 1 or repeats < 1 or channel_repeats < 1 or margin <= 0:
        raise ValueError("Require at least three folds, positive resampling settings, and a positive equivalence margin")
    start = perf_counter()
    split = folds(panel["groups"], n_folds)
    languages = sorted(set(panel["language"]))
    panel = dict(panel, fold_count=n_folds, language_count=len(languages))
    maximum = min(maximum,len(panel["names"]))
    rng = np.random.default_rng(1864)
    predictions, matches = {}, {}
    details, theory, calibration, audit_rows, regret, covariances, plurality = [], [], [], [], [], [], []
    stops, router_pairs, timing = [], [], []
    for fold in range(n_folds):
        language_audits = []
        for language in languages:
            rows = np.flatnonzero(panel["language"]==language)
            a = evaluate_language(panel, rows, fold, split[rows], maximum, channel_repeats, rng)
            language_audits.append((language,rows,a))
            theory.extend(dict(fold=fold,language=str(language),**v) for v in a["audits"])
            calibration.extend(dict(fold=fold,language=str(language),**v) for v in a["calibration"])
            plurality.append(dict(fold=fold,language=str(language),**a["plurality"]))
            z = a["z"][a["tests"]]
            for i,j in combinations(range(z.shape[1]),2):
                covariances.append(dict(fold=fold, language=str(language), first=str(panel["names"][i]),
                                        second=str(panel["names"][j]), n=len(z),
                                        covariance=float(np.cov(z[:,i],z[:,j],ddof=1)[0,1]) if len(z)>1 else None,
                                        both_fail=float(((z[:,i]==0)&(z[:,j]==0)).mean())))
        for method in language_audits[0][2]["fronts"]:
            const = [a["fronts"][method] for _,_,a in language_audits]
            if any(not front for front in const):
                continue
            for budget in budgets:
                plan = (fair_allocate if method=="fair" else allocate)(const,budget)
                if plan is None:
                    continue
                for (language,rows,a),option in zip(language_audits,plan,strict=True):
                    test=a["tests"]
                    pred,paid=(v[test] for v in a["outcomes"](option))
                    group=a["groups"][test]
                    f1 = a["outcomes"](option,True)[0][test] if panel.get("f1") is not None else None
                    predictions.setdefault((method,budget),[]).append((rows[test],pred,paid,group,panel["language"][rows[test]]))
                    details.append(dict(method=method,budget=budget,fold=fold,language=str(language),n=len(test),
                                        team="|".join(str(panel["names"][i]) for i in option[0]),accuracy=float(pred.mean()),
                                        cost=float(paid.mean()),p95=float(np.quantile(paid,.95)),p99=float(np.quantile(paid,.99)),
                                        max_cost=float(paid.max()),pool_coverage=float(a["z"][test].any(axis=1).mean()),
                                        token_f1=None if f1 is None else float(f1.mean())))
                    if method=="adaptive":
                        stops.append(dict(fold=fold,language=str(language),budget=budget,
                                          **stopped_error(pred,paid,panel["cost"][list(option[0])].sum(),group)))
                        if "elapsed" in panel:
                            team = list(option[0])
                            prefix = np.searchsorted(np.cumsum(panel["cost"][team]), paid-1e-9)
                            elapsed = panel["elapsed"][np.ix_(rows[test],team)]
                            seconds = np.where(np.arange(len(team)) <= prefix[:,None],elapsed,0).sum(axis=1)
                            if np.isfinite(seconds).all():
                                timing.append(dict(fold=fold,language=str(language),budget=budget,
                                                   cached_mean_seconds=float(seconds.mean()),
                                                   cached_p95_seconds=float(np.quantile(seconds,.95)),
                                                   cached_p99_seconds=float(np.quantile(seconds,.99))))
                    if method in ("unrestricted","channel_1.8","learned_ranker"):
                        comparator=matched_top_k(a,option,panel["cost"])
                        if comparator is not None:
                            other = a["outcomes"](comparator)[0]
                            matches.setdefault((method,budget,str(language)),[]).append(
                                (pred.astype(float)-other[test],group))
                            if method=="unrestricted":
                                sel=a["selection"]
                                d=a["outcomes"](option)[0].astype(float)-other
                                regret.append(dict(fold=fold,language=str(language),budget=budget,
                                                   hoeffding=float(a["radius"]),bernstein=paired_bernstein(
                                                       d[sel],a["groups"][sel],len(a["fronts"][method]),.05/len(languages)),
                                                   paired_selection_test_gap=float(d[sel].mean()-d[test].mean())))
                    if method=="unrestricted":
                        audit_rows.append(dict(fold=fold,language=str(language),budget=budget,**vote_audit(a,option)))
    summary=summarize(predictions,repeats,rng,len(split))
    comparisons=[]
    corrected=[]
    for (method,budget,language),blocks in matches.items():
        if len(blocks) != n_folds:
            continue
        diff,group=(np.concatenate([b[i] for b in blocks]) for i in range(2))
        comparisons.append(dict(method=method,budget=budget,language=language,
                                **subgroup_summary(diff,group,rng,repeats,margin)))
    for method,budget in sorted({(m,b) for m,b,_ in matches}):
        complete = [blocks for (m,b,_),blocks in matches.items() if (m,b)==(method,budget) and len(blocks)==n_folds]
        if len(complete)==len(languages):
            fold_delta = [np.mean([blocks[f][0].mean() for blocks in complete]) for f in range(n_folds)]
            ratios = [np.sum(split==f)/np.sum(split!=f) for f in range(n_folds)]
            corrected.append(dict(method=method,budget=budget,**corrected_paired(fold_delta,ratios,margin)))
    for budget in budgets:
        target = predictions.get(("adaptive",budget),[])
        for comparator in ("learned_router","confidence_cascade"):
            other = predictions.get((comparator,budget),[])
            if not target or len(other)!=len(target):
                continue
            for a,b in zip(target,other,strict=True):
                if not np.array_equal(a[0],b[0]):
                    continue
                use=np.isclose(a[2],b[2],rtol=0,atol=1e-10)
                router_pairs.append(dict(budget=budget,comparator=comparator,language=str(a[4][0]),
                                         n=len(use),matched=int(use.sum()),
                                         delta_on_matched=float((a[1][use].astype(float)-b[1][use]).mean()) if use.any() else None))
    destination.mkdir(parents=True,exist_ok=True)
    for name,records in (("frontier",summary),("language_policies",details),("paired_power",comparisons),
                         ("vote_audit",audit_rows),("regret",regret),("covariances",covariances),
                         ("plurality_diagnostics",plurality),("early_stop",stops),
                         ("macro_corrected",corrected),("matched_comparators",router_pairs),
                         ("cached_compute_time",timing)):
        write_csv(destination/f"{name}.csv",records)
    write_json(destination/"team_moments.json",theory)
    write_json(destination/"calibration.json",calibration)
    write_json(destination/"run_summary.json",dict(agents=panel["names"].tolist(),folds=n_folds,
                 cost_ticks=panel["cost"].tolist(),evaluated_rows=len(split),runtime_seconds=perf_counter()-start))
    if summary:
        quality_cost_plot(summary,destination/"pareto.pdf")
    return summary


def main():
    source = Path(os.environ.get("COCOA_REVIEW_SOURCE", str(OUTPUT/"xquad_lexical_full")))
    destination = Path(os.environ.get("COCOA_REVIEW_OUTPUT", str(OUTPUT/"review_audit")))
    cache = os.environ.get("COCOA_REVIEW_CACHE")
    panel = (panel_from_cache(source,Path(cache),os.environ.get("COCOA_REVIEW_ADD_FLAN")=="1")
             if cache else load_panel(source))
    panel["cost"] = read_costs(panel)
    budgets = [float(b) for b in os.environ.get("COCOA_REVIEW_BUDGETS","1,2,3").split(",")]
    run_review(panel,destination,budgets)
    trace_config = os.environ.get("COCOA_REVIEW_TRACES")
    if trace_config:
        pairs = json.loads(Path(trace_config).read_text(encoding="utf-8"))
        for index, pair in enumerate(pairs):
            rows = compare_external(read_rows(Path(pair["tasks"])), load_trace(pair["cocoa"]), load_trace(pair["baseline"]))
            write_csv(destination/f"external_pair_{index+1}.csv",rows)
    print(f"Saved cross-fitted reviewer audits to {destination}",flush=True)


if __name__ == "__main__":
    main()
