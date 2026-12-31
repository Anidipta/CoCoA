import os
from time import perf_counter

import numpy as np

from config import OUTPUT, XQUAD_ALL
from dataset import write_json
from inference import fit_prompt_ids, prompt_for
from onnx_generation import select_causal_ort
from onnx_scoring import open_choice_session
from run_research import ROSTER, load_tasks


def export_graph(path, checkpoint, batch):
    import torch
    from transformers import AutoModelForCausalLM, DynamicCache

    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True, torch_dtype=torch.float32,
                                               attn_implementation="eager").eval()
    config = model.config
    layers = config.num_hidden_layers
    heads = config.num_key_value_heads
    head_size = config.hidden_size // config.num_attention_heads

    class CausalStep(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, *cache):
            # Export the same step for an empty prefix cache and subsequent tokens.
            past = tuple(zip(cache[::2], cache[1::2], strict=True))
            kv = DynamicCache.from_legacy_cache(past)
            steps = torch.arange(input_ids.shape[1], device=input_ids.device) + cache[0].shape[2]
            keys = torch.arange(attention_mask.shape[1], device=input_ids.device)
            allowed = (keys[None, :] <= steps[:, None])[None, None, :, :] & attention_mask[:, None, None, :].bool()
            mask = torch.zeros_like(allowed, dtype=torch.float32).masked_fill(~allowed, torch.finfo(torch.float32).min)
            positions = (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 1)[:, -input_ids.shape[1]:]
            output = self.model.model(input_ids=input_ids, attention_mask=mask, position_ids=positions,
                                      cache_position=steps, past_key_values=kv, use_cache=True)
            logits = self.model.lm_head(output.last_hidden_state[:, -1, :])
            updated = output.past_key_values.to_legacy_cache()
            return logits, *(state for layer in updated for state in layer)

    input_names = ["input_ids", "attention_mask", *[f"past_{i}" for i in range(2 * layers)]]
    output_names = ["logits", *[f"present_{i}" for i in range(2 * layers)]]
    dynamic = {"input_ids": {0: "batch", 1: "new_tokens"}, "attention_mask": {0: "batch", 1: "total_tokens"},
               "logits": {0: "batch"}}
    dynamic.update({name: {0: "batch", 2: "past_tokens"} for name in input_names[2:]})
    dynamic.update({name: {0: "batch", 2: "total_tokens"} for name in output_names[1:]})
    ids = torch.as_tensor(batch["input_ids"][:, -2:])
    mask = torch.ones((len(ids), 3), dtype=torch.int64)
    past = tuple(torch.zeros((len(ids), heads, 1, head_size)) for _ in range(2 * layers))
    temporary = path.with_suffix(".tmp")
    with torch.inference_mode():
        torch.onnx.export(CausalStep(model).eval(), (ids, mask, *past), str(temporary), input_names=input_names,
                          output_names=output_names, dynamic_axes=dynamic, opset_version=17)
    temporary.replace(path)


def reference_generation(engine, batch, pad, limit=24):
    import torch

    inputs = {name: torch.as_tensor(values, dtype=torch.long) for name, values in batch.items()}
    with torch.inference_mode():
        output = engine.generate(**inputs, max_new_tokens=limit, do_sample=False, pad_token_id=pad,
                                 output_scores=True, return_dict_in_generate=True)
        scores = engine.compute_transition_scores(output.sequences, output.scores, normalize_logits=True)
    tokens = output.sequences[:, -len(output.scores):]
    eos = torch.as_tensor(np.atleast_1d(engine.generation_config.eos_token_id))
    active = torch.ones_like(tokens, dtype=torch.bool)
    active[:, 1:] = ~torch.isin(tokens[:, :-1], eos).cumsum(dim=1).bool()
    selected = [row[mask].tolist() for row, mask in zip(tokens, active, strict=True)]
    confidence = (scores.masked_fill(~active, 0).sum(1) / active.sum(1)).exp().tolist()
    for index, value in enumerate(confidence):
        if 0 <= value <= 1:
            continue
        if len(confidence) == 1:
            raise ValueError("PyTorch confidence is invalid even after removing padding")
        # Apply the same unpadded retry as the production PyTorch path.
        valid = np.asarray(batch["attention_mask"][index], dtype=bool)
        single = {name: values[index:index + 1, valid] for name, values in batch.items()}
        unpadded_tokens, unpadded_confidence = reference_generation(engine, single, pad, limit)
        selected[index] = unpadded_tokens[0]
        confidence[index] = unpadded_confidence[0]
    return selected, confidence


def benchmark():
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    requested = os.environ.get("COCOA_ONNX_PROBE_MODEL", ROSTER[1][0])
    repo, revision, chat = next(entry for entry in ROSTER if entry[0] == requested)
    key = f"{repo.replace('/', '--')}--{revision[:12]}"
    checkpoint = OUTPUT / "checkpoints" / key
    rows = load_tasks("xquad")
    sample = []
    for i, language in enumerate(XQUAD_ALL):
        # Include short, medium, and long prompts while covering every XQuAD language.
        candidates = sorted((row for row in rows if row["cluster"] == language), key=lambda row: len(prompt_for(row)))
        sample.append(candidates[int((len(candidates) - 1) * (.1, .5, .9)[i % 3])])
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    ids = [fit_prompt_ids(tokenizer, row, chat, 1024, 1024) for row in sorted(sample, key=lambda row: len(prompt_for(row)))]
    batches = [tokenizer.pad({"input_ids": ids[i:i + 4]}, padding=True, return_tensors="np")
               for i in range(0, len(ids), 4)]
    graph = OUTPUT / "onnx_latency_probe" / key / "generation_cached.onnx"
    if not graph.is_file():
        print("Exporting the cached causal decoder", flush=True)
        graph.parent.mkdir(parents=True, exist_ok=True)
        export_graph(graph, checkpoint, batches[0])
    session = open_choice_session(graph)
    print("Loading the pinned PyTorch reference", flush=True)
    engine = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True, torch_dtype=torch.float32).eval()
    eos = engine.generation_config.eos_token_id
    pad = tokenizer.pad_token_id
    repetition_penalty = engine.generation_config.repetition_penalty
    shape = config.num_hidden_layers, config.num_key_value_heads, config.hidden_size // config.num_attention_heads
    matching, delta, elapsed, baseline = 0, 0.0, 0.0, 0.0
    for i, batch in enumerate(batches):
        start = perf_counter()
        outputs = select_causal_ort(batch, session, shape, eos, pad, repetition_penalty=repetition_penalty)
        selected, confidence = zip(*outputs, strict=True)
        elapsed += perf_counter() - start
        if not np.isfinite(confidence).all():
            raise ValueError("ONNX decoding returned invalid confidence")
        start = perf_counter()
        tokens, scores = reference_generation(engine, batch, pad)
        baseline += perf_counter() - start
        matching += sum(a == b for a, b in zip(selected, tokens, strict=True))
        delta = max(delta, float(np.max(np.abs(np.array(confidence) - scores))))
        print(f"Compared batch {i + 1}/{len(batches)}: {matching} token sequences matched so far", flush=True)
    print(f"Cached ONNX matched {matching}/{len(sample)} token sequences. Maximum confidence delta {delta:.6g}.")
    print(f"ONNX decoding: {elapsed:.2f}s. Recorded PyTorch decoding: {baseline:.2f}s.")
    if matching != len(sample) or delta > 1e-4:
        raise ValueError("Cached ONNX decoding differs from the reference")
    if elapsed >= baseline:
        raise ValueError("Cached ONNX decoding is slower than the reference")
    write_json(graph.with_suffix(".json"), dict(model=repo, checkpoint_revision=revision, sample_count=len(sample),
               sample_ids=[row["id"] for row in sample], languages=list(XQUAD_ALL), matching_tokens=matching,
               max_confidence_delta=delta, onnx_seconds=elapsed, pytorch_seconds=baseline,
               repetition_penalty=repetition_penalty))


if __name__ == "__main__":
    benchmark()
