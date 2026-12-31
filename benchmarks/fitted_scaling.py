import json
import os
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from run import OUTPUT, write_csv
from cocoa.synth import gen_answers
from cocoa.selbias import fit_copula_corr
from cocoa.tool_c import certificate, f_oracle, greedy_budgeted
from cocoa.tool_d import Calibrator, order_by_marginal, sweep
from cocoa_maths.fitted_copula import augment_correlation, simulated_scores


def simulate(count, size, thresholds, latent, z, conf, archetypes, rng):
    margin = thresholds[archetypes] - rng.standard_normal((count, size)) @ latent.T
    correct = (margin > 0).astype(np.uint8)
    labels, answers, _ = gen_answers(margin, rng)
    scores = simulated_scores(correct, z, conf, archetypes, rng)
    return correct, labels, answers, scores


def fitted_pool(z, conf, costs, thresholds, correlation, size, rng):
    archetypes = rng.permutation(np.resize(np.arange(z.shape[1]), size))
    latent = np.linalg.cholesky(augment_correlation(correlation, archetypes, .85))
    instances = [simulate(n, size, thresholds, latent, z, conf, archetypes, rng)
                 for n in (512, 512, 1024)]
    return instances, costs[archetypes]


def measure(instances, costs, budget):
    (zc, _, _, cc), (_, ys, ans_s, cs), (zt, yt, ans_t, ct) = instances
    start = perf_counter()
    subset = greedy_budgeted(zc, costs, budget, n_max=8)
    if not subset:
        return None
    cert = certificate(zc, costs, subset, budget, n_max=8)
    duration = perf_counter() - start
    order = order_by_marginal(zc, costs, subset)
    calibration = Calibrator().fit(cc[:, order], zc[:, order])
    thresholds = [.6, .8, .9, .95, .99]
    selection = sweep(ans_s[:, order], calibration.transform(cs[:, order]), ys,
                      range(len(order)), costs[order], 4, thresholds)
    choice = max(selection, key=lambda row: (row["acc"], -row["cost"], -row["tau"]))
    result, static = sweep(ans_t[:, order], calibration.transform(ct[:, order]), yt,
                           range(len(order)), costs[order], 4, [choice["tau"], 2.0])
    return dict(budget=budget, size_selected=len(subset), certificate_upper=cert["upper_bound"],
                calibration_coverage=cert["value"], certificate_gap_relative=cert["gap_rel"],
                test_coverage=f_oracle(zt, subset), adaptive_threshold=choice["tau"],
                adaptive_test_accuracy=result["acc"], adaptive_test_cost=result["cost"],
                static_test_accuracy=static["acc"], static_test_cost=static["cost"],
                selection_seconds=duration)


def fitted_scaling(source, output):
    metadata = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    records = []
    for seed in metadata["seeds"]:
        paths = sorted((source / f"seed_{seed}").glob("*_calibration.npz"))
        if len(paths) != len(metadata["task_counts"]):
            raise ValueError(f"Incomplete calibration exports for seed {seed}")
        for index, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as data:
                cluster = str(data["cluster"])
                z, conf, source_costs = data["Z"], data["conf"], data["kappa"]
                thresholds, correlation = fit_copula_corr(z)
                for size in (50, 100, 200):
                    rng = np.random.default_rng(np.random.SeedSequence([seed, index, size]))
                    instances, costs = fitted_pool(z, conf, source_costs, thresholds, correlation, size, rng)
                    for budget in (3, 5, 8):
                        row = measure(instances, costs, budget)
                        if row is not None:
                            records.append(dict(seed=seed, language=cluster, pool_size=size,
                                                source_mode=metadata["mode"], **row))
    write_csv(output, records)
    print(f"Fitted scaling: {len(records)} simulation rows -> {output}", flush=True)


def main():
    source = Path(os.environ.get("COCOA_SCALING_SOURCE", str(OUTPUT / "xquad_neural_research_full")))
    pid = os.environ.get("COCOA_SCALING_PRIMARY_PID")
    if pid:
        import psutil

        while not (source / "results.csv").exists() and psutil.pid_exists(int(pid)):
            sleep(30)
    if not (source / "results.csv").exists():
        raise FileNotFoundError(f"The prerequisite evaluation has not completed: {source}")
    fitted_scaling(source, source / "fitted_scaling.csv")


if __name__ == "__main__":
    main()
