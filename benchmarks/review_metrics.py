import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.covariance import LedoitWolf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from baselines import allocate, evaluate, voters
from cocoa.core import channels, corr_matrix
from cocoa.tool_d import Calibrator, order_by_marginal
from cocoa_maths.statistics import grouped_interval
from dataset import digest, normalize


def load_panel(folder):
    # Each exported seed partitions the complete panel into three disjoint blocks.
    seeds = sorted(Path(folder).glob("seed_*"))
    if not seeds:
        raise FileNotFoundError(f"No exported seed in {folder}")
    blocks = []
    for path in sorted(seeds[0].glob("*.npz")):
        with np.load(path, allow_pickle=False) as a:
            blocks.append(dict(ids=a["task_ids"], groups=a["groups"], language=np.repeat(str(a["cluster"]), len(a["Z"])),
                               names=a["model_names"], z=a["Z"], ans=a["ans"], conf=a["conf"], cost=a["kappa"]))
    if not blocks:
        raise ValueError("No aligned arrays in the exported seed")
    for block in blocks:
        if not all(np.array_equal(block[key], blocks[0][key]) for key in ("names", "cost")):
            raise ValueError("Agent columns or costs differ across blocks")
    panel = {k: np.concatenate([b[k] for b in blocks]) for k in ("ids", "groups", "language", "z", "ans", "conf")}
    panel.update(names=blocks[0]["names"], cost=blocks[0]["cost"])
    if len(set(panel["ids"])) != len(panel["ids"]):
        raise ValueError("Duplicate task IDs in panel")
    metadata = Path(folder)/"tasks.json"
    if metadata.is_file():
        tasks = json.loads(metadata.read_text(encoding="utf-8"))
        blocked = {t["group"] for t in tasks if t.get("translated") and not t.get("translation_group_known")}
        panel["test_only"] = np.isin(panel["groups"],list(blocked))
        questions = {t["id"]: t["question"] for t in tasks}
        panel["questions"] = np.array([questions[task] for task in panel["ids"]])
    return panel


def folds(groups, count):
    group_ids = sorted(set(groups), key=lambda group: digest(["review-crossfit", str(group)]))
    mapping = {group: i % count for i, group in enumerate(group_ids)}
    return np.array([mapping[group] for group in groups])


def reliability(prob, correct):
    bins = np.minimum((prob * 10).astype(int), 9)
    records = []
    for b in range(10):
        use = bins == b
        if use.any():
            records.append((b, int(use.sum()), float(prob[use].mean()), float(correct[use].mean())))
    ece = sum(n * abs(p - y) for _, n, p, y in records) / len(prob)
    return float(np.mean((prob - correct) ** 2)), ece, records


def paired_bernstein(diff, groups, menu_size, delta):
    # Independent, equally weighted group averages in [-1,1].
    _, index = np.unique(groups, return_inverse=True)
    count = np.bincount(index)
    if len(count)<2:
        return 2.
    group_diff = np.bincount(index, weights=diff)/count
    factor = np.log(2*menu_size**2/delta)
    return min(2., np.sqrt(2*group_diff.var(ddof=1)*factor/len(count)) + 14*factor/(3*(len(count)-1)))


def router_scores(questions, correct, calibration):
    # The router only sees the question at inference.
    encoder = TfidfVectorizer(analyzer="char", ngram_range=(2,4), min_df=2, max_features=2000)
    try:
        train = encoder.fit_transform(questions[calibration])
    except ValueError:
        return np.broadcast_to(correct[calibration].mean(axis=0), correct.shape)
    all_rows = encoder.transform(questions)
    estimates = []
    for y in correct[calibration].T:
        if y.any() and not y.all():
            model = LogisticRegression().fit(train,y)
            estimates.append(model.predict_proba(all_rows)[:,1])
        else:
            estimates.append(np.full(len(correct),y.mean()))
    return np.asarray(estimates).T


def token_f1(answer, references):
    # Use the same Unicode normalization as exact match.
    from collections import Counter
    tokens = Counter(normalize(answer).split())
    scores = []
    for ref in references:
        gold = Counter(normalize(ref).split())
        denom = sum(tokens.values()) + sum(gold.values())
        scores.append(2 * sum((tokens & gold).values()) / denom if denom else 0.0)
    return max(scores, default=0.0)


def shrinkage_corr(z):
    cov = LedoitWolf().fit(z).covariance_
    scale = np.sqrt(np.maximum(np.diag(cov), 1e-15))
    result = cov / np.outer(scale, scale)
    np.fill_diagonal(result, 1)
    return result


def majority_terms(bits):
    p = bits.mean(axis=0)
    centered = bits - p
    pair = sum((1-2*p[k])*np.mean(centered[:, i]*centered[:, j])
               for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)))
    tau = float(centered.prod(axis=1).mean())
    independent = p[0]*p[1] + p[0]*p[2] + p[1]*p[2] - 2*p.prod()
    return float(independent), float(pair), tau


def plurality_diagnostics(teams, score):
    # Enumerate diminishing-return checks up to the configured team-size cap.
    violations, checks, ratios = 0, 0, []
    for team in teams:
        if len(team)<2:
            continue
        for agent in team:
            smaller = tuple(i for i in team if i != agent)
            gain = score[team]-score[smaller]
            for i in smaller:
                base = tuple(j for j in smaller if j != i)
                expanded = tuple(sorted((*base,agent)))
                violations += gain > score[expanded]-score[base]+1e-12
                checks += 1
        for size in range(len(team)-1):
            for base in combinations(team,size):
                joint = score[team]-score[base]
                if joint > 1e-12:
                    marginal = sum(score[tuple(sorted((*base,i)))]-score[base] for i in team if i not in base)
                    ratios.append(marginal/joint)
    return dict(violations=int(violations), checks=checks,
                minimum_ratio=float(min(ratios)) if ratios else None)


def ranker_features(ans, scores):
    valid = ans >= 0
    agreement = (ans[:, :, None] == ans[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    features = np.stack((scores, agreement.sum(axis=2)/ans.shape[1],
                         (agreement * scores[:, None, :]).sum(axis=2)/ans.shape[1]), axis=2)
    return valid, features


def learned_choices(ans, conf, z, cal):
    valid, features = ranker_features(ans, conf)
    x, y = features[cal][valid[cal]], z[cal][valid[cal]]
    if y.any() and not y.all():
        predictor = LogisticRegression().fit(x, y)
        score = predictor.predict_proba(features.reshape(-1, features.shape[-1]))[:, 1].reshape(ans.shape)
    else:
        score = conf.copy()
    score[~valid] = -1
    return score.argmax(axis=1)


def regret_radius(groups, menu_size, delta):
    _, counts = np.unique(groups, return_counts=True)
    return min(1.0, np.sqrt(np.sum((counts/counts.sum())**2) * np.log(2*menu_size/delta)/2))


def fair_allocate(fronts, budget):
    # Maximize the minimum selection score before maximizing the macro score.
    levels = sorted({value for front in fronts for _, value, _ in front})
    low, high = 0, len(levels)
    while low < high:
        middle = (low + high) // 2
        floor = levels[middle]
        cheapest = [min((c for c, v, _ in front if v >= floor), default=np.inf) for front in fronts]
        if np.mean(cheapest) <= budget + 1e-10:
            low = middle + 1
        else:
            high = middle
    if not low:
        return None
    return allocate([[item for item in front if item[1] >= levels[low-1]] for front in fronts], budget)


def subgroup_summary(diff, groups, rng, repeats, margin):
    low, high = grouped_interval(diff, groups, repeats, rng, np.ones(len(diff)))
    keys, ids = np.unique(groups, return_inverse=True)
    n = len(diff)
    g = len(keys)
    influence = np.bincount(ids, weights=diff-diff.mean())
    se = np.sqrt(g/(g-1)*np.square(influence).sum())/n if g > 1 else np.nan
    lo90, hi90 = diff.mean() + norm.ppf([.05, .95])*se
    return dict(delta=float(diff.mean()), low=float(low), high=float(high), groups=g,
                mde80=float((norm.ppf(.975)+norm.ppf(.8))*se), tost_low=float(lo90), tost_high=float(hi90),
                equivalence_margin=margin, equivalent=bool(np.isfinite(se) and se > 0 and lo90 > -margin and hi90 < margin))


def evaluate_language(panel, rows, fold, split, maximum, repeats, rng):
    # Outer test groups never enter calibration or policy selection.
    table = tuple(panel[k][rows] for k in ("ans", "conf", "z"))
    ans, raw, z = table
    eligible = ~panel.get("test_only", np.zeros(len(panel["ids"]), dtype=bool))[rows]
    cal = np.where((split != fold) & (split != (fold+1) % panel["fold_count"]) & eligible)[0]
    sel = np.where((split == (fold+1) % panel["fold_count"]) & eligible)[0]
    test = np.where(split == fold)[0]
    if min(map(len, (cal, sel, test))) == 0:
        raise ValueError("Every language needs rows in each calibration, selection and test rotation")
    cost = panel["cost"]
    calibrated = Calibrator().fit(raw[cal], z[cal]).transform(raw)
    parts = ans[:, :, None], calibrated[:, :, None], z[:, :, None]
    rank = tuple(np.argsort(-z[cal].mean(axis=0), kind="stable"))
    corr = corr_matrix(z[cal])
    shrunk = shrinkage_corr(z[cal])
    teams = [team for s in range(1, maximum+1) for team in combinations(range(len(cost)), s)]
    groups = panel["groups"][rows]
    cal_blocks = [np.where(groups[cal] == group)[0] for group in np.unique(groups[cal])]
    calibration_draws = [cal[np.concatenate([cal_blocks[i] for i in rng.integers(len(cal_blocks), size=len(cal_blocks))])]
                         for _ in range(repeats)]
    boot_corr = [corr_matrix(z[draw]) for draw in calibration_draws]
    audits = []
    profiles = {}
    for team in teams:
        if len(team) == 1:
            profiles[team] = (1., 1.)
            continue
        channel = channels(corr, team)
        stable = channels(shrunk, team)
        profiles[team] = channel, stable
        pred, _ = evaluate(parts, test, (team, "weighted", None), cost)
        best = next(i for i in rank if i in team)
        row = dict(team=list(team), channel=float(channel), shrinkage_channel=float(stable),
                   channel_interval=np.quantile([channels(a, team) for a in boot_corr], [.025,.975]).tolist(),
                   vote_gain=float(pred.mean()-z[test,best].mean()))
        if len(team) == 3:
            independent, pair, tau = majority_terms(z[sel][:, team])
            row.update(independent=independent, pair=pair, tau=tau,
                       majority_pair_only=independent+pair, majority_full=independent+pair-2*tau)
        audits.append(row)
    variants = {"unrestricted": [], "raw_confidence": [], "plurality": [], "adaptive": [],
                "top_k": [], "learned_ranker": [], "fair": [], "fixed_pairs": [],
                "confidence_cascade": [], "best_single": []}
    prior = router_scores(panel["questions"][rows],z,cal) if "questions" in panel else None
    if prior is not None:
        variants["learned_router"] = []
    span = None if panel.get("f1") is None else panel["f1"][rows]
    for threshold in np.arange(1,maximum+.01,.2):
        for estimator in ("channel", "shrinkage"):
            variants[f"{estimator}_{threshold:.1f}"] = []
    cache = {}

    def outcomes(option, secondary=False):
        key = option,secondary
        if key in cache:
            return cache[key]
        team, rule, _ = option
        ix = np.arange(len(z))
        utility = span if secondary else None
        values = span[:,:,0] if secondary else z
        if rule == "router":
            cols = np.asarray(team)
            chosen = cols[prior[:,cols].argmax(axis=1)]
            pred, paid = values[ix,chosen], cost[chosen]
        elif rule == "learned":
            cols = list(team)
            choice = learned_choices(ans[:, cols], calibrated[:, cols], z[:, cols], cal)
            pred = values[ix, np.asarray(cols)[choice]]
            paid = np.full(len(ix), cost[cols].sum())
        elif rule == "raw":
            pred, paid = evaluate((parts[0], raw[:, :, None], parts[2]), ix, (team, "weighted", None), cost, utility)
        else:
            pred, paid = evaluate(parts, ix, option, cost, utility)
        cache[key] = pred, paid
        return pred, paid

    for team in teams:
        weighted = team, "weighted", None
        variants["unrestricted"].append(weighted)
        variants["fair"].append(weighted)
        variants["raw_confidence"].append((team, "raw", None))
        variants["plurality"].append((team, "plurality", None))
        if len(team) == 2:
            variants["fixed_pairs"].append(weighted)
        variants["learned_ranker"].append((team, "learned", None))
        ordered = tuple(order_by_marginal(z[cal], cost, team))
        variants["adaptive"].extend((ordered, "adaptive", gate) for gate in (.60,.75,.90))
        for threshold in np.arange(1,maximum+.01,.2):
            for i, estimator in enumerate(("channel", "shrinkage")):
                if len(team)==1 or profiles[team][i]>=threshold-1e-9:
                    variants[f"{estimator}_{threshold:.1f}"].append(weighted)
    variants["top_k"] = [(rank[:k],"plurality",None) for k in range(1,maximum+1)]
    variants["best_single"] = [((rank[0],),"plurality",None)]
    cascade_order = tuple(sorted(rank,key=lambda i: cost[i]))
    variants["confidence_cascade"] = [(cascade_order[:k],"cascade_last",gate)
                                      for k in range(1,maximum+1) for gate in (.5,.65,.8,.95)]
    if prior is not None:
        variants["learned_router"] = [(tuple(np.flatnonzero(cost<=ceiling)),"router",None)
                                      for ceiling in sorted(set(cost))]
    fronts = {}
    for method, options in variants.items():
        fronts[method] = []
        for option in options:
            pred, paid = outcomes(option)
            fronts[method].append((float(paid[sel].mean()), float(pred[sel].mean()), option))
    conf_audit = []
    for i,name in enumerate(panel["names"]):
        for kind, values in (("raw",raw),("calibrated",calibrated)):
            brier,ece,bins = reliability(values[test,i], z[test,i])
            labels = z[test,i]
            rate = labels.mean()
            conf_audit.append(dict(agent=str(name), stage=kind, brier=brier, ece=ece, bins=bins,
                                   base_brier=float(np.square(labels-z[cal,i].mean()).mean()),
                                   observed_rate=float(rate), auroc=float(roc_auc_score(labels,values[test,i]))
                                   if labels.any() and not labels.all() else None))
    plurality = {team: float(outcomes((team,"plurality",None))[0][test].mean()) for team in teams}
    plurality[()] = 0.
    return dict(fronts=fronts, outcomes=outcomes, tests=test, selection=sel, rank=rank, z=z, ans=ans,
                conf=calibrated, audits=audits, calibration=conf_audit, groups=groups,
                plurality=plurality_diagnostics(teams,plurality),
                radius=regret_radius(groups[sel], len(teams), .05/panel["language_count"]))
