# CoCoA

**Correlation- and Confidence-Aware Allocation for Multilingual Agent Teams**

Which agents should answer each question when every call costs something? CoCoA compares ways to assign teams across a workload, combine their answers, and check whether extra calls improve accuracy.

[![Watch the five-minute CoCoA explainer on team selection, accuracy and realized cost](assets/CoCoA_Thumbnail_Revised.png)](https://github.com/Anidipta/CoCoA/raw/refs/heads/main/assets/CoCoA_Research_Explainer_Revised.mp4)

**[Watch the five-minute explainer](https://github.com/Anidipta/CoCoA/raw/refs/heads/main/assets/CoCoA_Research_Explainer_Revised.mp4)** · [Interactive demo](index.html) · [Results](#results) · [Quick start](#quick-start) · [Data tables](results/)

The video covers the task and agent matrix at **0:18**, terminology at **0:43**, budget optimization at **1:58**, and a real example of a correct answer losing the vote at **3:54**. It includes English narration, captions, and chapter markers.

Open `index.html` in a browser after cloning the repository. Change the call budget, inspect each language and fold, or replay a vote with recorded answers. The demo runs locally without model downloads.

## Results

We evaluated **15,470 question–passage pairs across 13 languages** using [IndicGenBench XQuAD-IN](https://aclanthology.org/2024.acl-long.595/). The four lexical agents choose passage words using local overlap, numeric cues, or word frequency. The mixed pool adds FLAN-T5-small, which can generate a phrase. Each agent answers independently in a single turn.

At a ceiling of **two calls per question on average**, confidence ranking had the highest observed exact match in both pools. A one-call policy in the mixed pool reached **7.705%**, about one more correct answer across the workload than confidence ranking at the higher ceiling.

| Team selector | Lexical EM | Calls | Mixed EM | Calls |
| --- | ---: | ---: | ---: | ---: |
| Confidence | **3.588%** | 1.154 | **7.699%** | 1.154 |
| Co-failure | 3.555% | 1.169 | 7.666% | 1.323 |
| Effective channels | 3.516% | 1.246 | 7.628% | 1.446 |
| Budget frontier | 3.504% | 1.000 | 7.608% | 1.092 |
| Joint CoCoA | 3.581% | 1.262 | 7.692% | 1.462 |
| Top-k | 3.555% | 1.138 | 7.666% | 1.123 |

**EM** is the percentage of returned answers that exactly match an accepted reference after normalization, averaged equally across languages. **Calls** is the mean number of agents used per question. Each call counts as one unit. The table uses five held-out folds and a common plurality vote.

- **At matched cost**, we replayed Top-k with the same team size on every question as Joint CoCoA. The joint selector gained 0.065 percentage points in the lexical pool and 0.058 in the mixed pool. The mixed 95% interval reached zero. The comparisons cover several selectors and budgets, so these small differences do not establish a general winner.
- **In a separate routing experiment**, a learned router read each question and selected one agent. It reached **7.98% EM and 13.58 Token-F1** in the mixed pool at one call per question. This router could choose different agents within a language.
- **In a separate three-split lexical audit**, the weighted vote scored 3.80% EM at 1.41 calls. At least one called agent had the right answer on 4.25% of questions. That 0.45-point gap measures how often the vote discarded an available correct answer.

## How CoCoA works

1. **Build candidate teams.** Start with N tasks of known types and X available agents. A team can contain 1 to X agents. Calibration data reveal how often agents are right, when they fail together, and how different their correctness patterns are.
2. **Allocate calls.** Score the candidate teams on separate selection data. A multiple-choice knapsack solver chooses one team per task type to maximize weighted accuracy within the shared budget.
3. **Evaluate on held-out questions.** Keep translations of a source question in the same fold. Record the chosen team, returned answer, actual calls, and whether any selected proposal matched the reference. This last measure is called same-team oracle coverage.

For example, a two-call average allows one agent for one language and three for another equally weighted language. In the mixed confidence run there were 65 language assignments across five folds. Of these, 57 used one agent, six used two, and two used three. That averages **1.154 calls per question**.

## Quick start

Use Python 3.12. From the repository root, create a virtual environment.

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run the checks and the small example.

```sh
python -m pip install -r requirements.txt
python -m pytest tests -q
python -m cocoa_maths.joint_selection
python benchmarks/verify.py
python benchmarks/run.py
```

The default run uses synthetic data and a small lexical XQuAD sample. It downloads benchmark data on first use. The full lexical baseline and its matched Top-k audit can be run from PowerShell with the following settings.

```powershell
$env:COCOA_FULL_DATA = '1'
$env:COCOA_RUN = 'xquad_lexical'
python -u benchmarks/run.py
$env:COCOA_MATCHED_SOURCE = 'benchmarks/runs/xquad_lexical_full'
python benchmarks/matched_top_k.py
```

These commands run the three-seed lexical evaluation. For the five-fold study, use the same full lexical export and run the following commands. The first fills any missing FLAN-T5-small predictions. Skip it if the full cache is available. The second runs the allocation study offline.

```sh
python benchmarks/prepare_mixed.py
python benchmarks/workload.py
```

Compare the regenerated tables in `benchmarks/runs/workload/` with [the published summaries and assignments](results/). The study uses one neural checkpoint. Running the larger model roster is optional.

## Repository layout

| Guide | Contents |
| --- | --- |
| [Selection algorithms](cocoa/README.md) | Team search, calibration, synthetic experiments, and tests |
| [Benchmark pipeline](benchmarks/README.md) | XQuAD and MILU preparation, model settings, inference, baselines, and audits |
| [Synthetic experiments](experiments/) | Scaling, calibration, selection bias and distillation |
| [Tests](tests/) | Algorithm checks and verification of the published result tables |
| [Five-fold results](results/) | Summary metrics and all 3,510 language assignments |
| [Website](index.html) and [media](assets/) | Browser demo, explainer video and poster |
| [Mathematics](cocoa_maths/README.md) | Allocation, statistical checks, and worked calculations |

The [neural evaluation runner](benchmarks/run_research.py) includes additional checkpoints for larger experiments. For [MILU](https://huggingface.co/datasets/ai4bharat/MILU), copy [.env.example](.env.example) to `.env` and set `HF_TOKEN` to a read token with approved access.

Runs write metrics and manifests under `benchmarks/runs/`. Restart the same command to reuse committed predictions. To move a run, use `python benchmarks/backup_resume.py`, transfer the prepared datasets and backup privately, and restore the backup as `benchmarks/runs/outputs.sqlite` with matching checkpoints, prompts, and settings.
