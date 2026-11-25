# CoCoA mathematics

This folder implements the numerical calculations used to select teams and evaluate their results. The functions work with probabilities, correctness matrices, costs, cluster weights, or labelled answers, depending on the calculation.

## Modules

| File | What it calculates |
| --- | --- |
| [`joint_selection.py`](joint_selection.py) | Exact team enumeration and weighted allocation using rational arithmetic. Includes coverage and plurality examples, a linear price penalty, and the report's numerical checks. |
| [`allocation.py`](allocation.py) | Cost–value Pareto pruning and a price-based upper bound for a budgeted allocation. |
| [`statistics.py`](statistics.py) | Pair and three-agent dependence identities, second-order coverage estimates, covariance standard errors, grouped bootstrap intervals, paired permutation tests, Holm adjustment, mutual information, and focal diversity. |
| [`fitted_copula.py`](fitted_copula.py) | Constructs correlation matrices for simulated pools and samples confidence scores from empirical calibration outcomes. |

## How to read the quantities

- Each row of a correctness matrix is a task and each column is a model. An entry is `1` when that answer is correct and `0` otherwise.
- **Oracle coverage** is the probability that at least one model is correct. It defines a useful upper bound. **Plurality** uses the actual answer choices and a voting rule, so it also needs information about the models' wrong answers.
- A cost–value frontier keeps an option only if its value cannot be matched by an equal or cheaper option. The weighted allocation combines choices across clusters under the total budget.
- Pairwise dependence helps explain why similarly accurate models can form teams with different performance. A fitted copula extrapolates under its assumptions. Measurements from held-out tasks belong to a different source of evidence.

## Run the checks

Run from the repository root.

```sh
python -m cocoa_maths.joint_selection
python cocoa_coder_B/verify.py
```

The first command verifies the report's pair and triple calculations with `fractions.Fraction`, including the weighted allocation examples. The second exercises these calculations through Coder B's evaluation pipeline. NumPy is required by the array-based modules.
