import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from inference import render_prompt
from run import OUTPUT, write_csv
from run_research import ROSTER


def audit_lengths(tokenizer, rows, chat, max_context):
    per_language = defaultdict(list)
    for start in range(0, len(rows), 64):
        batch = rows[start:start + 64]
        prompts = [render_prompt(tokenizer, row, chat) for row in batch]
        tokens = tokenizer(prompts, add_special_tokens=not chat, truncation=False, return_attention_mask=False)
        for row, ids in zip(batch, tokens["input_ids"], strict=True):
            per_language[row["cluster"]].append(len(ids))
    summaries = []
    for language, values in sorted(per_language.items()):
        sizes = np.asarray(values)
        exceeding = int((sizes > max_context).sum())
        summaries.append(dict(language=language, tasks=len(sizes), max_context=max_context, exceeding=exceeding,
                              fraction_exceeding=exceeding / len(sizes), median_tokens=float(np.median(sizes)),
                              p95_tokens=float(np.quantile(sizes, .95)), longest_prompt=int(sizes.max())))
    return summaries


def main():
    from transformers import AutoTokenizer

    requested = set(os.environ.get("COCOA_PROMPT_MODELS", "").split(",")) - {""}
    rows = []
    for repo, revision, chat in ROSTER:
        if requested and repo not in requested:
            continue
        directory = OUTPUT / "checkpoints" / f"{repo.replace('/', '--')}--{revision[:12]}"
        if not (directory / "tokenizer_config.json").is_file():
            continue
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        for source in ("milu", "xquad"):
            path = OUTPUT / "datasets" / f"{source}_full.jsonl"
            with path.open(encoding="utf-8") as stream:
                data = [json.loads(line) for line in stream]
            summary = audit_lengths(tokenizer, data, chat, max_context=1024)
            rows.extend(dict(model=repo, checkpoint_revision=revision, dataset=source, **item) for item in summary)
            print(f"{repo} {source}: {sum(r['exceeding'] for r in summary)}/{len(data)} prompts exceed 1,024 tokens",
                  flush=True)
    if not rows:
        raise ValueError("No local pinned tokenizer was available for the prompt audit")
    path = Path(os.environ.get("COCOA_PROMPT_AUDIT_OUTPUT", str(OUTPUT / "prompt_context_audit.csv")))
    write_csv(path, rows)


if __name__ == "__main__":
    main()
