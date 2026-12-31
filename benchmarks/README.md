# Benchmark pipeline

This folder turns benchmark questions into cached model predictions, selects model teams under call budgets, and evaluates the selected teams on held-out questions. It uses the algorithms in [the selection library](../cocoa/) and the shared calculations in [the maths folder](../cocoa_maths/).

## Main entry points

Run commands from the repository root after installing [`requirements.txt`](../requirements.txt). The PowerShell examples set the run options through environment variables. In POSIX shells, set the same options with `export` or before the `python` command.

```powershell
python benchmarks/verify.py
python benchmarks/run.py
```

`verify.py` checks mathematical identities, exact allocation, answer aggregation, split isolation, and selection budgets. `run.py` defaults to `synthetic,xquad_lexical`, using a small XQuAD sample for the lexical run. To run the lexical baseline on the full XQuAD dataset, use the following settings.

```powershell
$env:COCOA_FULL_DATA = '1'
$env:COCOA_RUN = 'xquad_lexical'
python benchmarks/run.py
```

## Reproduce the five-fold comparison

Run the full lexical baseline above with no row limit. Then run the two commands below. The first caches only FLAN-T5-small for the same questions. It resumes existing predictions and may take a long time on a CPU. A complete cache lets you skip straight to the second command.

```sh
python benchmarks/prepare_mixed.py
python benchmarks/workload.py
```

The replay uses three folds for calibration, one for selection and one for testing. It rotates roles five times. It writes two plots and two tables to `benchmarks/runs/workload/`. See [result definitions](../results/README.md). The public results contain aggregated scores, so they cannot replace the per-question prediction cache.

## Prepare the full datasets

The dataset builder writes normalized JSONL files into `runs/datasets/`. Raw XQuAD source files are cached in `runs/source/`. For MILU, put a Hugging Face read token with approved dataset access in the root `.env`. [`dataset.py`](dataset.py) pins the dataset revisions and handles normalization and grouping.

```powershell
$env:COCOA_FULL_DATA = '1'
$env:COCOA_DATASET = 'milu'
python benchmarks/build_dataset.py
$env:COCOA_DATASET = 'xquad'
python benchmarks/build_dataset.py
```

| Dataset | Full build | Scoring |
| --- | --- | --- |
| MILU | 11 languages and 79,605 questions after deduplication and conflict filtering | Multiple-choice accuracy |
| IndicGenBench XQuAD | 13 languages and 15,470 questions | Normalized exact match against any accepted span |

XQuAD translations share an example ID across languages for grouped splits. MILU keeps translations without alignment IDs in the test split. Some overlap across languages remains possible when the source cannot link translations.

## Run the neural evaluation

[`run_research.py`](run_research.py) lists the 15 pinned model revisions. [`prefetch_research.py`](prefetch_research.py) downloads the weights and verifies their checksums. Prefetch requires workspace disk space for both downloaded parts and assembled models.

```powershell
python benchmarks/prefetch_research.py
$env:COCOA_DATASET = 'both'
python -u benchmarks/run_research.py
```

Set `COCOA_DATASET` to `milu` or `xquad` for a single dataset. `both` runs the two datasets sequentially. The runner performs primary inference, collects seeded repeat predictions for self-consistency, evaluates the team baselines, fits scaling curves, and runs the output audit. CUDA is used by the native predictor when supported. CPU ONNX benchmarks can check output agreement and timing before enabling an eligible graph.

The complete run is compute-intensive. The cache commits batches as they finish. Restarting the same run skips committed model, prompt, and seed combinations. Keep `runs/outputs.sqlite` to resume and use `backup_resume.py` to make a verified copy. The root README describes moving the cache between workspaces.

## Protocol and outputs

- **Selection.** Candidate methods include Top-k, random subsets, best single, forward selection, mutual-information selection, focal-diversity pruning, static routing, and exact plurality. The evaluation also measures confidence-aided selection and self-consistency.
- **Splits.** The default seeds are 7, 19, and 31. Calibration fits or estimates selection inputs, the selection split chooses teams, and the test split measures final performance. Language scores are macro-averaged.
- **Costs.** The default roster uses configured call units. Model latency is stored separately; a score at a fixed call budget does not imply equal elapsed time across different teams.
- **Exports.** Full neural runs write to `runs/milu_full/` and `runs/xquad_neural_research_full/`. Each includes a manifest, normalized task metadata, per-seed matrices, result tables, dependence and confidence summaries, team audits, and plots. The full lexical baseline writes to `runs/xquad_lexical_full/`.

| Module | Purpose |
| --- | --- |
| `build_dataset.py`, `dataset.py` | Build benchmark rows and group related examples for splitting |
| `download_models.py`, `prefetch_research.py` | Download and validate pinned checkpoints |
| `inference.py`, `backup_resume.py` | Score questions, cache completed batches, and back up predictions |
| `baselines.py`, `run.py`, `run_research.py` | Select teams, compare baselines, and run experiments |
| `analysis.py`, `audit_research.py` | Report results and audit saved outputs |
| `matched_top_k.py`, `fitted_scaling.py`, `failure_slices.py`, `prompt_audit.py` | Run matched-cost comparisons, scaling fits, error slices, and prompt audits |
| `benchmark_*.py`, `onnx_*.py` | Export and verify optional optimized inference paths |
