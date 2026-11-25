# CoCoA · Which Agents Should Answer?

**Budgeted, correlation-aware team selection for multilingual NLP**

CoCoA studies how to choose teams of answering agents under a fixed inference budget. A team can benefit from agents that make different mistakes. The code measures that dependence, compares team-selection methods with baselines, and evaluates the selected teams on held-out questions.

Maintainer: [Anidipta Pal](https://github.com/Anidipta)

Project authors: Prof. (Dr.) Sujay Saha, Anidipta Pal, Ankana Datta, Soumyadip Roy, Saptadeep Mitra, and Anwayee Das · Heritage Institute of Technology, Kolkata.

## Contents

- [How CoCoA works](#how-cocoa-works)
- [Agents and call settings](#agents-and-call-settings)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Verify and run](#verify-and-run)
- [Full benchmark runs](#full-benchmark-runs)
- [Reading the outputs](#reading-the-outputs)
- [Completed lexical results](#completed-lexical-results)
- [Data, results, and reproducibility](#data-results-and-reproducibility)
- [Resume a saved evaluation](#resume-a-saved-evaluation)

## How CoCoA works

If two models fail on the same questions, calling both can spend twice the budget without adding a useful answer. CoCoA selects teams by language under a shared average call budget. Four quantities inform that decision.

| Quantity | What it tells you |
| --- | --- |
| Calibrated confidence | How often a given score corresponds to a correct answer |
| Co-failure | How often two agents are wrong together beyond the independent baseline |
| Effective channels | How concentrated the team's correctness correlation is |
| Call cost | How many calls an option consumes under the chosen accounting rule |

The calibration split fits scores and builds candidate teams. The selection split fixes a budgeted policy. The test split evaluates that policy. **Oracle coverage** counts questions where any called agent had the right answer. **Deployed accuracy** counts questions where the policy actually returned it. A correct answer can be available and still lose a vote.

## Agents and call settings

The completed team experiment uses four deterministic lexical agents on 15,470 XQuAD questions across 13 languages. Each agent receives the same question and passage and proposes one passage token.

| Agent | How it scores candidates |
| --- | --- |
| `overlap_span` | Counts nearby question words and prefers earlier passage positions when overlap is tied |
| `number_span` | Adds a bonus for tokens containing digits when it detects a numeric question |
| `frequent_span` | Gives priority to common passage tokens, with local overlap and position as secondary signals |
| `rare_span` | Adds a bonus for rare and longer normalized tokens |

Primary calls are zero-shot and single-turn. Agents receive the question independently and cannot see other agents' outputs. Neural chat checkpoints receive one user message, while plain checkpoints receive the task as text. MILU selects among the given answer letters. XQuAD uses greedy primary decoding of up to 24 new tokens. The controller can stop after confident agreement, and self-consistency uses additional seeded draws from one agent. Every call or draw costs one unit.

The [pinned neural roster](cocoa_coder_B/run_research.py) contains FLAN-T5 (small, base, large), mT0 (small, base), SmolLM2 Instruct (135M, 360M, 1.7B), Qwen2.5 Instruct (0.5B, 1.5B, 3B), Qwen3 (0.6B, 1.7B), Sarvam-1, and Phi-3 Mini 4k Instruct. The completed full-benchmark neural anchor is FLAN-T5-small.

## Repository layout

| Folder | What it contains |
| --- | --- |
| [`cocoa_coder_A`](cocoa_coder_A/) | Team-selection algorithms, confidence calibration, synthetic experiments, and unit tests |
| [`cocoa_coder_B`](cocoa_coder_B/) | Dataset preparation, checkpoint downloads, inference, baselines, plots, and evaluation audits |
| [`cocoa_maths`](cocoa_maths/) | Exact report calculations and shared statistical and allocation functions |

## Setup

Use Python 3.12. From the repository root, create the virtual environment.

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then install the tested dependencies.

```sh
python -m pip install -r requirements.txt
```

For CUDA, install a compatible PyTorch 2.3 build for the target machine. The runner detects CUDA through PyTorch.

The synthetic checks and the XQuAD lexical baseline run without credentials. To build MILU, copy `.env.example` to `.env` and set `HF_TOKEN` to a Hugging Face read token with approved access to [ai4bharat/MILU](https://huggingface.co/datasets/ai4bharat/MILU). The loader reads the root `.env` automatically and gives an existing `HF_TOKEN` environment variable precedence.

## Verify and run

Run the shared mathematics check and Coder B verification from the root. Run Coder A's tests from its folder.

```sh
python -m cocoa_maths.joint_selection
python cocoa_coder_B/verify.py
cd cocoa_coder_A
python -m pytest -q
```

The default `python cocoa_coder_B/run.py` runs the synthetic experiment and a small lexical XQuAD baseline. See the [Coder B guide](cocoa_coder_B/README.md) for the full datasets, the 15-model run, and the scoring and resume workflow.

## Full benchmark runs

Run these commands in PowerShell from the repository root. For a POSIX shell, use `export NAME=value` for the environment settings.

**Full lexical run**

```powershell
$env:COCOA_FULL_DATA = '1'
$env:COCOA_RUN = 'xquad_lexical'
python -u cocoa_coder_B/run.py
$env:COCOA_MATCHED_SOURCE = 'cocoa_coder_B/runs/xquad_lexical_full'
python cocoa_coder_B/matched_top_k.py
```

**Prepare both benchmarks and run the pinned neural roster**

```powershell
$env:COCOA_FULL_DATA = '1'
$env:COCOA_DATASET = 'milu'
python cocoa_coder_B/build_dataset.py
$env:COCOA_DATASET = 'xquad'
python cocoa_coder_B/build_dataset.py
python cocoa_coder_B/prefetch_research.py
$env:COCOA_DATASET = 'both'
python -u cocoa_coder_B/run_research.py
```

`both` runs one dataset after the other. Set `COCOA_DATASET` to `milu` or `xquad` to run only one. The research runner checks the primary predictions before collecting seeded repeats and scoring the full team comparison.

## Reading the outputs

Results live under `cocoa_coder_B/runs/`. The full lexical run uses `xquad_lexical_full/`. The full neural results use `milu_full/` and `xquad_neural_research_full/`.

| File | What to look for |
| --- | --- |
| `manifest.json` | Dataset, checkpoint versions, seed, budget, and metric definitions |
| Per-seed `.npz` files | Answer, confidence, correctness, cost, and group arrays |
| `results.csv` | Held-out accuracy and realized calls by policy, language, seed, and budget |
| `pair_dependence.csv` | Individual accuracy, joint failure, covariance, and paired row counts |
| `matched_top_k.csv` | Reconstructed Top-k choices matched per task on static call cost |
| `team_audit.csv` | Fraction of teams beating their own strongest calibration member on held-out rows, plus rank-based diagnostics |
| `fitted_scaling.csv` | Simulated larger pools and coverage search bounds |
| `failure_slices.csv` | Error summaries by language, topic, and script |

Check the realized calls before comparing methods. Two policies with an equal budget ceiling can spend different numbers of calls.

## Completed lexical results

| Nominal mean call ceiling | Static CoCoA calls | Exact match | Oracle coverage of the same teams |
| --- | ---: | ---: | ---: |
| 1 | 1.00 | 3.74% | 3.74% |
| 2 | 1.41 | 3.80% | 4.25% |
| 3 | 1.41 | 3.80% | 4.25% |

Scores average the 13 languages and three grouped split seeds. To audit the oracle column, use the saved static team per language in `results.csv` and check whether any team member is correct in each held-out `Z` row. The two higher ceilings yield the same voting decisions. At either ceiling, static CoCoA's score advantage over per-question matched-cost Top-k ranges from 0.10 to 0.38 percentage points across the three splits. This is a low-accuracy lexical benchmark of the selection method. The full neural-team comparison is still in progress.

## Data, results, and reproducibility

- MILU is a multilingual multiple-choice benchmark. CoCoA uses its pinned test shards and measures accuracy. [MILU paper](https://aclanthology.org/2025.naacl-long.507/)
- XQuAD is a multilingual reading-comprehension benchmark. CoCoA uses the IndicGenBench version and measures normalized exact match against any accepted answer. [IndicGenBench paper](https://aclanthology.org/2024.acl-long.595/)
- The evaluation separates calibration, team selection, and testing. Group IDs keep related examples together where the source supplies the necessary IDs. The manifests record the model roster, budgets, seeds, and task counts.
- Generated datasets, model weights, prediction databases, reports, and plots stay in ignored local paths. The repository contains experiment code. Full model results require running the evaluation.

| Evidence available | Status |
| --- | --- |
| Mathematical checks and synthetic experiments | Completed |
| Full four-agent lexical XQuAD run and matched-cost audit | Completed |
| FLAN-T5-small primary pass on full MILU and XQuAD | Completed |
| Full 15-model neural-team comparison across both benchmarks | In progress |

## Resume a saved evaluation

`cocoa_coder_B/runs/outputs.sqlite` holds committed answers. Start the same run again to reuse those answers and evaluate the missing ones. A batch interrupted before its transaction commits may be retried.

```sh
python cocoa_coder_B/backup_resume.py
```

The backup is written to `cocoa_coder_B/runs/resume_backup/outputs.sqlite`. To resume elsewhere, transfer the prepared datasets, checkpoint files or their pinned revisions, and backup privately. Place the backup at `cocoa_coder_B/runs/outputs.sqlite` in the new workspace. Keep the model revisions, prompts, and evaluation settings consistent.
