# CoCoA

CoCoA studies how to choose teams of language models under a fixed inference budget. A team can benefit from models that make different mistakes. The code measures that dependence, compares team-selection methods with baselines, and evaluates the selected teams on held-out questions.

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

## Data, results, and reproducibility

- MILU is a multilingual multiple-choice benchmark. CoCoA uses its pinned test shards and measures accuracy. [MILU paper](https://aclanthology.org/2025.naacl-long.507/)
- XQuAD is a multilingual reading-comprehension benchmark. CoCoA uses the IndicGenBench version and measures normalized exact match against any accepted answer. [IndicGenBench paper](https://aclanthology.org/2024.acl-long.595/)
- The evaluation separates calibration, team selection, and testing. Group IDs keep related examples together where the source supplies the necessary IDs. The manifests record the model roster, budgets, seeds, and task counts.
- Generated datasets, model weights, prediction databases, reports, and plots stay in ignored local paths. The repository contains experiment code. Full model results require running the evaluation.

## Resume a saved evaluation

`cocoa_coder_B/runs/outputs.sqlite` holds committed answers. Start the same run again to reuse those answers and evaluate the missing ones. A batch interrupted before its transaction commits may be retried.

```sh
python cocoa_coder_B/backup_resume.py
```

The backup is written to `cocoa_coder_B/runs/resume_backup/outputs.sqlite`. To resume elsewhere, transfer the prepared datasets, checkpoint files or their pinned revisions, and backup privately. Place the backup at `cocoa_coder_B/runs/outputs.sqlite` in the new workspace. Keep the model revisions, prompts, and evaluation settings consistent.
