# Team selection and synthetic experiments

This package implements the algorithms for evaluating model teams, allocating a budget across clusters, and deciding when an adaptive team should stop calling models. The experiment scripts use generated data with known accuracy and dependence patterns.

## Run

Install the root [`requirements.txt`](../requirements.txt) in an active virtual environment. From the repository root, run these commands in order.

```sh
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

| Module | Responsibility |
| --- | --- |
| [core](core.py) | Correctness matrices, correlations, second-order coverage and effective channels |
| [tool_a](tool_a.py) | Team enumeration and cost-value frontiers |
| [tool_b](tool_b.py) | Dynamic programming and a price-based upper bound |
| [tool_c](tool_c.py) | Greedy search, swaps and coverage certificates |
| [tool_d](tool_d.py) | Confidence calibration, voting and adaptive stopping |
| [selbias](selbias.py) | Selection bias, stability and regret |
| [distill](distill.py) | Learning to predict subsets from embeddings |
| [synth](synth.py) | Synthetic tasks for controlled tests |

## Interpretation

Oracle coverage measures whether any member was right. A deployable vote can score lower. The greedy coverage guarantee applies to the oracle objective. The budget solver is exact when weighted costs fall on its grid and rounds other costs up. Separate calibration, selection and held-out data keep test outcomes out of team choice.
