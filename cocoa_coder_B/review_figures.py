import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm


def save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def observed_figure(source, output):
    # Plot observed reassurance checks on separate axes and preserve their scales.
    calibration = pd.DataFrame(json.loads((source/"calibration.json").read_text(encoding="utf-8")))
    moments = pd.DataFrame(json.loads((source/"team_moments.json").read_text(encoding="utf-8")))
    regret = pd.read_csv(source/"regret.csv").query("budget == 2")
    lang = pd.read_csv(source/"paired_power.csv").query("method == 'unrestricted' and budget == 2").sort_values("language")
    fig, axes = plt.subplots(2,2,figsize=(7.2,4.7),layout="constrained")
    for stage, point in calibration.groupby("stage"):
        totals = np.zeros((10,3))
        for bins in point.bins:
            for b,n,p,y in bins:
                totals[b] += n, n*p, n*y
        use = totals[:,0]>0
        vals = totals[use,1:]/totals[use,:1]
        axes[0,0].plot(*vals.T,marker="o",ms=3,label=stage.title())
    axes[0,0].plot([0,1],[0,1],color=".6",ls=":")
    axes[0,0].set(title="(a) Reliability by score bin",xlabel="Mean confidence",ylabel="Observed fraction correct")
    axes[0,0].legend(frameon=False,fontsize=8)
    triple = moments.dropna(subset=["tau"])
    sources = [abs(triple["pair"])*100, abs(2*triple["tau"])*100]
    axes[0,1].boxplot(sources,tick_labels=["Pair correction","Third-order term"])
    axes[0,1].set(title="(b) Majority correction magnitudes",ylabel="Absolute size (pp)")
    gap = regret.groupby("fold")[["hoeffding","bernstein","paired_selection_test_gap"]].agg(
        {"hoeffding":"mean","bernstein":"mean","paired_selection_test_gap":lambda x: np.abs(x).mean()})
    for key,label in (("hoeffding","Single-option Hoeffding"),("bernstein","Paired Bernstein"),("paired_selection_test_gap","Observed absolute gap")):
        axes[1,0].plot(gap.index+1,100*gap[key],marker="o",ms=3,label=label)
    axes[1,0].set(title="(c) Bounds and observed gaps",xlabel="Outer fold",ylabel="Macro size (pp)")
    axes[1,0].legend(frameon=False,fontsize=7)
    axes[1,1].errorbar(100*lang.delta,np.arange(len(lang)),xerr=np.maximum(0,100*np.array(
        [lang.delta-lang.low,lang.high-lang.delta])),fmt="o",ms=3,capsize=2)
    axes[1,1].set(title="(d) Paired language contrasts",xlabel="Exact-match change (pp)",
                  yticks=np.arange(len(lang)),yticklabels=lang.language)
    axes[1,1].axvline(0,color=".6",ls=":")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.title.set_fontsize(10)
        ax.tick_params(labelsize=8)
    save(fig,output)


def scenario_figure(output):
    # Analytic sensitivity curves; no predictions or latency observations enter.
    n = np.geomspace(350,150000,200)
    q = np.linspace(.005,.12,120)
    constant = norm.ppf(.975)+norm.ppf(.8)
    fig,(a,b) = plt.subplots(1,2,figsize=(7.0,2.35),layout="constrained")
    for discordance in (.01,.03,.10):
        a.plot(n,100*constant*np.sqrt(discordance/n),label=f"{discordance:.0%} discordance")
    a.set(xscale="log",yscale="log",xlabel="Independent source groups",ylabel="Detectable difference (pp)",
          title="(a) Power under fixed discordance")
    a.axhline(.20,color=".45",ls=":")
    a.legend(frameon=False,fontsize=7)
    for delta in (.002,.005,.01):
        b.plot(100*q,q*(constant/delta)**2,label=f"{delta*100:.2f}-point effect")
    b.set(yscale="log",xlabel="Paired discordance (%)",ylabel="Required groups",title="(b) Sample size for a target effect")
    b.legend(frameon=False,fontsize=7)
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False)
        ax.title.set_fontsize(10)
        ax.grid(alpha=.16)
    save(fig,output)


def summarize_tables(folder):
    path=Path(folder)
    policy=pd.read_csv(path/"language_policies.csv")
    metrics=[]
    for (method,budget),part in policy.groupby(["method","budget"]):
        by_language = part.groupby("language")
        result = [[np.average(g[k],weights=g.n) for k in ("accuracy","token_f1","cost")] for _,g in by_language]
        score, f1, cost=np.mean(result,axis=0)
        metrics.append(dict(method=method,budget=budget,accuracy=score,token_f1=f1,cost=cost,
                            worst_language=min(cell[0] for cell in result)))
    moments = pd.DataFrame(json.loads((path/"team_moments.json").read_text(encoding="utf-8")))
    reversals=[]
    for (fold,language),part in moments.dropna(subset=["tau"]).groupby(["fold","language"]):
        strict=0
        for a,b in combinations(part.itertuples(),2):
            pair, full = a.majority_pair_only-b.majority_pair_only,a.majority_full-b.majority_full
            strict += abs(pair)>1e-10 and abs(full)>1e-10 and pair*full<0
        reversals.append(dict(fold=fold,language=language,reversals=strict,triples=len(part),
                              absolute_tau=part.tau.abs().mean(),absolute_pair=part.pair.abs().mean()))
    pd.DataFrame(reversals).to_csv(path/"rank_reversals.csv",index=False)
    pd.DataFrame(metrics).to_csv(path/"policy_summary.csv",index=False)


def main():
    import os

    source = Path(os.environ["COCOA_REVIEW_OUTPUT"])
    summarize_tables(source)
    observed_figure(source,source/"round2_diagnostics.pdf")
    scenario_figure(source/"round2_power_scenarios.pdf")


if __name__=="__main__":
    main()
