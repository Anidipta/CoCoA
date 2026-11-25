import json
import os
from collections import Counter
from time import perf_counter

import numpy as np

from config import MILU_ALL, OUTPUT
from dataset import write_json
from inference import choice_token_ids, fit_prompt_ids, prompt_for
from onnx_scoring import choice_probabilities, open_choice_session, run_choice_session


def sample_milu(path, per_language=4):
    counts = Counter()
    rows = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            language = row["cluster"]
            if counts[language] < per_language:
                rows.append(row)
                counts[language] += 1
            if all(counts[language] == per_language for language in MILU_ALL):
                break
    if len(rows) != len(MILU_ALL) * per_language:
        raise ValueError("The sample does not contain enough questions in every MILU language")
    return rows


def benchmark():
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
    from run_research import ROSTER, model_config, ready_checkpoint

    repo = os.environ.get("COCOA_ONNX_PROBE_MODEL", ROSTER[0][0])
    _, revision, chat = next(entry for entry in ROSTER if entry[0] == repo)
    checkpoint = ready_checkpoint(repo, revision)
    options = model_config(repo, revision, chat, checkpoint, "milu")
    causal = not AutoConfig.from_pretrained(checkpoint, local_files_only=True).is_encoder_decoder
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if causal:
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True,
                                                   torch_dtype=options.get("dtype", "auto"),
                                                   attn_implementation="eager").eval()
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True).eval()
    torch.set_num_threads(1)
    rows = sample_milu(OUTPUT / "datasets" / "milu_full.jsonl", per_language=2 if causal else 4)
    tokens = choice_token_ids(tokenizer, 4)
    decoder_start = getattr(model.config, "decoder_start_token_id", None)

    class FirstToken(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            if causal:
                positions = (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 1)
                steps = torch.arange(input_ids.shape[1], device=input_ids.device)
                causal_mask = steps[None, :] <= steps[:, None]
                valid_keys = attention_mask[:, None, None, :].bool()
                allowed = causal_mask[None, None, :, :] & valid_keys
                low = torch.finfo(self.model.dtype).min
                additive_mask = torch.zeros_like(allowed, dtype=self.model.dtype).masked_fill(~allowed, low)
                hidden = self.model.model(input_ids=input_ids, attention_mask=additive_mask,
                                          position_ids=positions, cache_position=steps,
                                          use_cache=False, return_dict=False)[0]
                return self.model.lm_head(hidden[:, -1, :])
            start = torch.full_like(input_ids[:, :1], decoder_start)
            return self.model(input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=start,
                              use_cache=False, return_dict=False)[0][:, 0, :]

    wrapper = FirstToken().eval()
    batches = []
    for i in range(0, len(rows), 4):
        subset = rows[i:i+4]
        if options.get("preserve_prompt_frame"):
            ids = [fit_prompt_ids(tokenizer, row, chat, 1024, 4096) for row in subset]
            batch = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")
        else:
            batch = tokenizer([prompt_for(row) for row in subset], padding=True,
                              truncation=True, max_length=1024, return_tensors="pt")
        batches.append(batch)
    folder = OUTPUT / "onnx_latency_probe"
    if repo != ROSTER[0][0]:
        folder = folder / f"{repo.replace('/', '--')}--{revision[:12]}"
        if repo != ROSTER[1][0]:
            # Keep external weight files separate from the XQuAD decoder export.
            folder = folder / "milu"
    graph_name = "choice_logits_dynamic.onnx" if causal else "flan_t5_small_choice_logits.onnx"
    path = folder / graph_name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        print(f"Exporting choice logits for {repo}", flush=True)
        temporary = path.with_suffix(".tmp")
        with torch.inference_mode():
            torch.onnx.export(wrapper, (batches[0]["input_ids"], batches[0]["attention_mask"]),
                              str(temporary), input_names=["input_ids", "attention_mask"],
                              output_names=["logits"], dynamic_axes={
                                  "input_ids": {0: "batch", 1: "sequence"},
                                  "attention_mask": {0: "batch", 1: "sequence"},
                                  "logits": {0: "batch"}}, opset_version=17)
        temporary.replace(path)
    session = open_choice_session(path)

    def torch_logits(batch):
        with torch.inference_mode():
            if causal:
                result = model.generate(**batch, max_new_tokens=1, do_sample=False, output_logits=True,
                                        pad_token_id=tokenizer.pad_token_id, return_dict_in_generate=True)
                return result.logits[0].float().numpy()
            return wrapper(batch["input_ids"], batch["attention_mask"]).numpy()

    def onnx_logits(batch):
        return run_choice_session(session, batch)

    def timed(function):
        start = perf_counter()
        result = np.concatenate([choice_probabilities(function(batch), tokens) for batch in batches])
        return perf_counter() - start, result

    for batch in (batches[-1], batches[0]):
        result = onnx_logits(batch)
        if result.shape != (len(batch["input_ids"]), model.config.vocab_size):
            raise ValueError(f"Unexpected ONNX output shape: {result.shape}")
    torch_logits(batches[0])
    timings = {"pytorch": [], "onnx": []}
    for iteration in range(2):
        order = [("pytorch", torch_logits), ("onnx", onnx_logits)]
        for name, function in (order if iteration == 0 else reversed(order)):
            duration, probabilities = timed(function)
            timings[name].append(duration)
            if name == "pytorch":
                reference = probabilities
            else:
                candidate = probabilities
    summary = dict(model=repo, checkpoint_revision=revision, dataset="milu", sample_count=len(rows),
                   sample_ids=[row["id"] for row in rows], languages=sorted({row["cluster"] for row in rows}),
                   pytorch_seconds=timings["pytorch"], onnx_seconds=timings["onnx"],
                   same_choices=int((reference.argmax(axis=1) == candidate.argmax(axis=1)).sum()),
                   max_probability_delta=float(np.abs(reference - candidate).max()))
    write_json(path.parent / "benchmark.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "sample_ids"}), flush=True)


if __name__ == "__main__":
    benchmark()
