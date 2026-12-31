# Five-fold XQuAD-IN results

These two tables contain group-level statistics. They omit passages, questions, prompts, model checkpoints and individual predictions.

- [Summary](summary.csv) contains 54 operating points. Each of six selectors runs at integer ceilings from one to four in the lexical pool and one to five in the mixed pool.
- [Assignments](assignments.csv) contains 3,510 team choices. Every operating point covers five held-out folds and 13 languages. Each cell covers 238 questions.

## Reading the columns

| Field | Meaning |
| --- | --- |
| `pool`, `method`, `budget` | Common key across both tables. The budget is the maximum mean calls per question in a fold. |
| `accuracy`, `cost` | Exact match as a fraction and mean calls actually used. Multiply accuracy by 100 for a percentage. |
| `matched_delta` | Exact match minus Top-k at the same team size in every cell, in fractional units. Multiply by 100 for percentage points. |
| `low`, `high` | 95% source-group bootstrap interval for that difference, conditional on the selected policies. |
| `multi_rows` | Test questions assigned more than one call. |
| `fold`, `task_type` | Held-out fold and language code. Translations of the same question share a fold. |
| `team`, `size`, `test_n` | Selected agent identifiers joined by a plus sign, number called, and test count. |

For mixed confidence ranking at a ceiling of two, 57 cells use one agent, six use two and two use three. The mean is (57 + 12 + 6) / 65 = 1.154 calls. All cells have the same number of questions, so a simple mean of their accuracies recovers the summary.

Run `python -m pytest tests/test_results.py -q` to check the tables. The [benchmark guide](../benchmarks/README.md) explains how to regenerate them from predictions.
