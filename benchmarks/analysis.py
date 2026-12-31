import csv
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from baselines import evaluate, team_options
from cocoa.core import channels, corr_matrix
from cocoa_maths.statistics import covariance_and_se, grouped_interval, holm, paired_permutation


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def dependence(rows, correct, splits, model_names, seed):
    output = []
    for lang, index in splits.items():
        train, test = index["calibration"], index["test"]
        means = correct[train].mean(axis=0)
        topics = {}
        for topic in {rows[i]["topic"] for i in train}:
            members = [i for i in train if rows[i]["topic"] == topic]
            topics[topic] = (correct[members].sum(axis=0) + 10*means) / (len(members)+10)
        z = correct[test]
        residual = z - np.array([topics.get(rows[i]["topic"], means) for i in test])
        for a, b in combinations(range(z.shape[1]), 2):
            cov, se = covariance_and_se(z[:, a], z[:, b])
            controlled, _ = covariance_and_se(residual[:, a], residual[:, b])
            output.append(dict(seed=seed, language=lang, first=model_names[a], second=model_names[b],
                               n=len(z), accuracy_first=z[:, a].mean(), accuracy_second=z[:, b].mean(),
                               joint_failure=float(((z[:, a] == 0) & (z[:, b] == 0)).mean()),
                               covariance=cov, covariance_se=se, topic_adjusted_covariance=controlled))
    return output


def team_audit(parts, splits, costs, seed):
    output = []
    for lang, index in splits.items():
        cal, test = index["calibration"], index["test"]
        z = parts[2][:, :, 0]
        correlation = corr_matrix(z[cal])
        for size in (2, 3):
            data = []
            for team in team_options(len(costs), size):
                if len(team) != size:
                    continue
                single = max(team, key=lambda i: z[cal, i].mean())
                pred, _ = evaluate(parts, test, (team, "plurality", None), costs)
                data.append((channels(correlation, team), z[cal][:, team].mean(),
                             pred.mean() - z[test, single].mean()))
            if not data:
                continue
            x = np.asarray(data)
            result = dict(seed=seed, language=lang, size=size, teams=len(data),
                          fraction_beating_best_single=float((x[:, 2] > 0).mean()))
            for name, column in (("channels", 0), ("accuracy", 1)):
                result[f"spearman_{name}"] = (float(spearmanr(x[:, column], x[:, 2]).statistic)
                                              if len(set(x[:, column])) > 1 and len(set(x[:, 2])) > 1 else None)
            output.append(result)
    return output


def confidence_audit(parts, raw, splits, names, seed):
    output = []
    for lang, split in splits.items():
        test = split["test"]
        _, calibrated, correct = parts[lang]
        for i, name in enumerate(names):
            z = correct[test, i, 0]
            a = raw[test, i, 0]
            p = calibrated[test, i, 0]
            output.append(dict(seed=seed, language=lang, model=name, n=len(z),
                               raw_brier=float(np.mean((a-z)**2)), calibrated_brier=float(np.mean((p-z)**2)),
                               raw_auroc=roc_auc_score(z, a) if np.ptp(z) else None,
                               calibrated_auroc=roc_auc_score(z, p) if np.ptp(z) else None))
    return output


def comparisons(predictions, seed, repeats):
    rng = np.random.default_rng(seed)
    output = []
    for budget, methods in sorted(predictions.items()):
        if "cocoa" not in methods or "top_k" not in methods:
            continue
        a, a_cost, groups, weights = methods["cocoa"]
        b, b_cost, _, _ = methods["top_k"]
        diff = a.astype(float) - b
        low, high = grouped_interval(diff, groups, repeats, rng, weights)
        output.append(dict(seed=seed, budget=budget, difference=float(np.average(diff, weights=weights)),
                           ci_low=low, ci_high=high, cocoa_cost=a_cost, top_k_cost=b_cost,
                           matched_mean_cost=abs(a_cost-b_cost) < 1e-10,
                           p=paired_permutation(diff, groups, weights, 1999, rng)))
    for row, adjusted in zip(output, holm([row["p"] for row in output])):
        row["p_holm_within_seed"] = adjusted
    return output


def figures(output, results, pairs):
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(10, 6))
    labels = {"cocoa": "CoCoA", "top_k": "Top k", "static_routing": "Static routing",
              "confidence_cascade": "Confidence cascade", "cocoa_adaptive": "Adaptive CoCoA",
              "oracle_coverage": "Oracle coverage"}
    markers = ("o", "s", "^", "D", "v", "P")
    scores = []
    for (method, label), marker in zip(labels.items(), markers, strict=True):
        records = [r for r in results if r["method"] == method and r["language"] == "macro"]
        values = []
        for budget in sorted({r["budget"] for r in records}):
            subset = [r for r in records if r["budget"] == budget]
            values.append((np.mean([r["cost"] for r in subset]), np.mean([r["accuracy"] for r in subset])))
        if values:
            scores.extend(value for _, value in values)
            ax.plot(*zip(*values), marker=marker, linestyle="--" if method == "oracle_coverage" else "-",
                    label=label)
    ceiling = min(1.02, max(.05, max(scores, default=0) * 1.18))
    ax.set(xlabel="Mean call cost (configured units)", ylabel="Held-out score", ylim=(0, ceiling))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", alpha=.22)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "accuracy_cost.png", dpi=180)
    plt.close(fig)
    langs = sorted({r["language"] for r in pairs})
    if langs:
        fig, ax = plt.subplots(figsize=(8, 4))
        for key in ("covariance", "topic_adjusted_covariance"):
            means = [np.mean([r[key] for r in pairs if r["language"] == lang]) for lang in langs]
            ax.plot(langs, means, marker="o", label=key)
        ax.axhline(0, color="grey", linewidth=1)
        ax.set(ylabel="Mean pair covariance")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / "cofailure_by_language.png", dpi=180)
        plt.close(fig)
