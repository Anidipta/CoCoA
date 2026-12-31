"""Replay the five-fold selector study from exported lexical and cached neural answers."""
import csv
from itertools import combinations
from collections import defaultdict

import numpy as np

from config import OUTPUT as RUN
from run_review import folds, load_panel, panel_from_cache
from baselines import allocate, evaluate, team_options
from cocoa.core import channels, corr_matrix
from cocoa.tool_d import Calibrator
from cocoa_maths.statistics import grouped_interval

OUT = RUN / "workload"
METHODS = ("confidence","cofailure","channels","budget","joint","topk")


def shortlist(z, raw, cal, teams):
    p = z[cal].mean(0)
    calibrated = Calibrator().fit(raw[cal],z[cal]).transform(raw[cal]).mean(0)
    centered = z[cal]-p
    covariance = centered.T@centered/len(cal)
    corr = corr_matrix(z[cal])
    rank = tuple(np.argsort(-p,kind="stable"))
    profiles = {}

    def corrected(team, means):
        q = 1-means
        fail = np.prod(q[list(team)]) + sum(covariance[i,j]*np.prod(
            [q[k] for k in team if k not in (i,j)]) for i,j in combinations(team,2))
        return float(1-np.clip(fail,max(0,1-means[list(team)].sum()),q[list(team)].min()))

    for team in teams:
        profiles[team] = (1-np.prod(1-calibrated[list(team)]),corrected(team,p),
                          channels(corr,team),corrected(team,calibrated))
    menus = {method:[] for method in METHODS}
    menus["budget"] = teams
    for size in range(1,len(p)+1):
        same = [team for team in teams if len(team)==size]
        menus["topk"].append(tuple(sorted(rank[:size])))
        for i,method in enumerate(("confidence","cofailure","channels","joint")):
            eligible = [t for t in same if method!="joint" or size==1 or profiles[t][2]>=1.8]
            if eligible:
                menus[method].append(max(eligible,key=lambda t:(profiles[t][i],p[list(t)].mean())))
    return menus, rank


def write(name, records):
    with (OUT/name).open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def experiment(panel, label):
    agents = panel["names"]
    size = len(agents)
    costs = panel["cost"]
    assert np.all(costs==1)
    lang = panel["language"]
    groups = panel["groups"]
    split = folds(groups,5)
    languages = sorted(set(lang))
    teams = team_options(size,size)
    chosen = defaultdict(list)
    records = []
    for f in range(5):
        blocks = []
        for typ in languages:
            rows = np.flatnonzero(lang==typ)
            fold = split[rows]
            cal, val, test = (np.flatnonzero(mask) for mask in
                              ((fold!=f)&(fold!=(f+1)%5), fold==(f+1)%5, fold==f))
            z = panel["z"][rows]
            parts = tuple(panel[field][rows,:,None] for field in ("ans","conf","z"))
            menus, rank = shortlist(z,parts[1][:,:,0],cal,teams)
            val_scores,test_scores = {},{}
            for team in teams:
                option = team,"plurality",None
                val_scores[team] = evaluate(parts,val,option,costs)[0].mean()
                test_scores[team] = evaluate(parts,test,option,costs)[0]
            fronts = {m:[(len(t),val_scores[t],t) for t in menu] for m,menu in menus.items()}
            blocks.append((typ, rows[test], rank, fronts, test_scores))
        for b in range(1,size+1):
            for method in METHODS:
                plan=allocate([item[3][method] for item in blocks],b)
                assert plan is not None and np.mean([len(t) for t in plan])<=b+1e-12
                for (typ, rows, rank, _, scores),team in zip(blocks,plan,strict=True):
                    top=tuple(sorted(rank[:len(team)]))
                    correct=scores[team].astype(float)
                    chosen[method,b].append((rows,correct,scores[top],np.full(len(rows),len(team))))
                    records.append(dict(pool=label,fold=f+1,budget=b,method=method,task_type=typ,
                                        team="+".join(str(agents[i]) for i in team),size=len(team),
                                        test_n=len(rows),accuracy=correct.mean()))
    results=[]
    rng=np.random.default_rng(402)
    for (method,b),cells in chosen.items():
        rows, correct, baseline, paid = (np.concatenate([block[i] for block in cells]) for i in range(4))
        _, ix, counts=np.unique(lang[rows],return_inverse=True,return_counts=True)
        assert len(np.unique(rows))==len(lang)
        weights=1/counts[ix]
        delta=correct-baseline
        low,high=grouped_interval(delta,groups[rows],999,rng,weights)
        results.append(dict(pool=label,method=method,budget=b,accuracy=np.average(correct,weights=weights),
                            cost=np.average(paid,weights=weights),matched_delta=np.average(delta,weights=weights),
                            low=low,high=high,multi_rows=int((paid>1).sum())))
    return results,records


def graph(records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes=plt.subplots(2,2,figsize=(7.2,4.7),layout="constrained")
    display=("Confidence","Co-failure","Channels","Budget frontier","Joint CoCoA","Top-k")
    palette=plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for col,(pool,title) in enumerate(zip(("lexical","mixed"),("(a) Four lexical agents","(b) Lexical + FLAN-T5-small"))):
        ax=axes[0,col]
        for name,label,marker,color in zip(METHODS,display,("o","s","^","D","P","X"),palette):
            rows=[r for r in records if r["pool"]==pool and r["method"]==name]
            pts=sorted({(r["cost"],r["accuracy"]) for r in rows})
            ax.plot([c for c,_ in pts],[100*s for _,s in pts],marker=marker,ms=4,label=label,alpha=.85,color=color)
        scores=[100*r["accuracy"] for r in records if r["pool"]==pool]
        pad=max(.20,.15*(max(scores)-min(scores)))
        ax.set(title=title,xlabel="Realized calls per task",ylim=(min(scores)-pad,max(scores)+pad))
        ax.grid(axis="y",alpha=.15)
        lower=axes[1,col]
        comparisons={r["method"]:r for r in records if r["pool"]==pool and r["budget"]==2}
        for y,(key,color) in enumerate(zip(METHODS[:-1],palette)):
            r=comparisons[key]
            d,lo,hi=(100*r[field] for field in ("matched_delta","low","high"))
            lower.errorbar(d,y,xerr=[[max(d-lo,0)],[max(hi-d,0)]],fmt="o",ms=4,capsize=2,color=color)
        lower.axvline(0,color=".45",ls=":",lw=.8)
        lower.margins(x=.12)
        lower.set(xlabel="Exact-cost difference vs Top-k (pp)",
                  yticks=range(5),yticklabels=display[:-1],title=f"({'cd'[col]}) Matched at ceiling two")
        lower.invert_yaxis()
        lower.tick_params(axis="y",labelsize=8)
    axes[0,0].set_ylabel("Macro exact match (%)")
    axes[0,1].legend(fontsize=7,ncol=2,loc="lower right",frameon=False)
    fig.savefig(OUT / "workload-selectors.pdf")
    plt.close(fig)


def assignment_graph(records):
    # Weight each fold by its held-out row count within each type.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ("Confidence", "Co-failure", "Channels", "Budget", "Joint CoCoA", "Top-k")
    selected = [r for r in records if int(r["budget"]) == 2]
    types = sorted({r["task_type"] for r in selected})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), layout="constrained")
    for col, (pool, label) in enumerate((("lexical", "Four lexical agents"),
                                        ("mixed", "Lexical + FLAN-T5-small"))):
        heat, distribution = [], []
        relevant = [r for r in selected if r["pool"] == pool]
        for method in METHODS:
            rows = [r for r in relevant if r["method"] == method]
            task_sizes = np.array([int(r["size"]) for r in rows])
            counts = np.array([int(r["test_n"]) for r in rows])
            distribution.append(np.bincount(task_sizes, weights=counts, minlength=6)[1:6] / counts.sum())
            means = []
            for task_type in types:
                use = np.array([r["task_type"] == task_type for r in rows])
                means.append(np.average(task_sizes[use], weights=counts[use]))
            heat.append(means)
        ax = axes[0, col]
        mesh = ax.imshow(heat, aspect="auto", vmin=1, vmax=3, cmap="Blues")
        ax.set(xticks=range(len(types)), xticklabels=types, yticks=range(len(names)),
               yticklabels=names if col == 0 else [], title=label)
        for y, row in enumerate(heat):
            for x, value in enumerate(row):
                ax.text(x, y, f"{value:.1f}", ha="center", va="center", fontsize=5.5,
                        color="white" if value >= 2.25 else "#102337")
        ax.tick_params(axis="both", labelsize=7, length=0)
        ax = axes[1, col]
        baseline = np.zeros(len(names))
        for i, (share, color) in enumerate(zip(np.array(distribution).T,
                                               ("#dce8f0", "#9ac0d4", "#548aab", "#275c81", "#17354d"))):
            if not np.any(share):
                continue
            ax.barh(names, share * 100, left=baseline * 100, color=color, label=str(i+1))
            baseline += share
        ax.invert_yaxis()
        ax.set(xlim=(0, 100), xlabel="Held-out tasks (%)")
        if col:
            ax.tick_params(axis="y", labelleft=False)
        ax.tick_params(labelsize=7, length=0)
        ax.spines[["right", "top"]].set_visible(False)
    fig.colorbar(mesh, ax=axes[0, :], label="Mean calls by type", shrink=.8)
    axes[1, 1].legend(title="Assigned team size", fontsize=7, title_fontsize=7,
                      loc="upper right", bbox_to_anchor=(1, -0.19), ncol=5, frameon=False)
    fig.savefig(OUT / "workload-assignments.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src=RUN/"xquad_lexical_full"
    summaries,details=[],[]
    for label,panel in (("lexical",load_panel(src)),
                        ("mixed",panel_from_cache(src,RUN/"outputs.sqlite",True))):
        summary,plans=experiment(panel,label)
        summaries.extend(summary)
        details.extend(plans)
        print(label,len(summary),flush=True)
    write("summary.csv",summaries)
    write("assignments.csv",details)
    graph(summaries)
    assignment_graph(details)


if __name__=="__main__":
    main()
