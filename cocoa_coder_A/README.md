# Coder A — Team selection and synthetic experiments

Coder A implements the algorithms for evaluating model teams, allocating a budget across clusters, and deciding when an adaptive team should stop calling models. The experiment scripts use generated data with known accuracy and dependence patterns.

## Run

Install the root [`requirements.txt`](../requirements.txt) in an active virtual environment. From the repository root, run these commands in order.

```sh
cd cocoa_coder_A
python -m pytest tests -q
python -m experiments.run_scaling
python -m experiments.run_tool_d
python -m experiments.run_selbias
python -m experiments.run_distill
```

The experiments write `experiments/scaling.json`, `experiments/tool_d.json`, `experiments/selbias.csv`, and `experiments/distill.json`. Each command regenerates its output for the settings and seeds in the corresponding script. These local outputs are ignored by Git.

## Interface contract
- One correctness matrix per cluster: `Z` (tasks x agents) uint8, N <= 62 columns, same column order across clusters.
- For Tool D also: answer ids `ans` (T,N), raw confidences `conf` (T,N), true label `y` (T,).
  Store ANSWERS, not just correct/incorrect: plurality voting on multiple choice cannot be evaluated from bits.
- Costs `kappa` (N,), cluster weights `w_c`.

## Modules
| File | Paper item | Notes |
|---|---|---|
| core.py | 5.2, 5.3 | measured reliability, second-order model, channels K†, correlation matrix |
| tool_a.py | Tool A | all 2^N subsets over unique bit patterns, lazy channel check, cost-value frontier |
| tool_b.py | Tool B | grid DP (exact when w_c*cost lies on the grid) + Lagrangian price with a dual upper bound |
| tool_c.py | Tool C | lazy cost-benefit greedy + swaps + certificate (oracle rule); hill_climb for vote rules (no certificate) |
| tool_d.py | Tool D | per-agent Platt calibration, naive-Bayes posterior stop gate, tau sweep, confidence AUROC check |
| selbias.py | 6.4 | raw / second-order / Gaussian-copula / bootstrap-stability selection, regret + optimism |
| distill.py | 6.5 | embedding -> subset classifier |
| synth.py | — | SYNTHETIC generators. Planted effects. Not evidence for H1–H5. |

## Interpretation and limits
1. Reliability needs a declared team rule. `oracle` (any member right) is an upper bound nobody can deploy; `majority` is deployable.
   Section 5.5's table and the 5.2 model are oracle-only; P2 is majority-only. Pick one headline objective.
2. Oracle saturates: with N >= 16 the best 5-agent oracle team is ~99.5-100% on the synthetic world. Certified-greedy results on the
   oracle objective are tight but nearly uninformative. Headline results must use a vote or confidence rule.
3. Tool C's guarantee holds exactly on the stored data for the oracle rule (coverage function), no conditional-independence model needed.
   It does NOT hold for majority vote.
4. K†(S) = |S| only when the correlation matrix is exactly the identity. With sampling noise, K_req = |S| is never met.
   Set K_req as a fraction (e.g. 0.9|S|) and justify it.
5. Tool B is exact only on the cost grid; the DP rounds costs up (never exceeds budget). The Lagrangian price alone reaches only convex-hull
   vertices; its dual bound is the certificate.
6. Frontiers selected on calibration data are optimistic. Use the 3-way split: enumerate on calibration, choose on selection, report on test.
