import json
from itertools import chain
from time import perf_counter

import numpy as np

from config import OUTPUT
from dataset import read_rows, write_json
from inference import prompt_for
from onnx_generation import select_ort
from onnx_scoring import open_choice_session


def export_graphs(torch, model, batch, directory):
    from transformers.cache_utils import EncoderDecoderCache

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            return self.model.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                      return_dict=False)[0]

    class Decode(torch.nn.Module):
        def __init__(self, with_past):
            super().__init__()
            self.model = model
            self.with_past = with_past

        def forward(self, token, memory, attention_mask, position, *past):
            cache = None
            if self.with_past:
                layers = tuple(tuple(past[i:i+4]) for i in range(0, len(past), 4))
                cache = EncoderDecoderCache.from_legacy_cache(layers)
            output = self.model(decoder_input_ids=token, encoder_outputs=(memory,),
                                attention_mask=attention_mask, past_key_values=cache,
                                cache_position=position, use_cache=True, return_dict=True)
            returned = output.past_key_values
            layers = returned.to_legacy_cache() if isinstance(returned, EncoderDecoderCache) else returned
            flat = chain.from_iterable(layer[:2] if self.with_past else layer for layer in layers)
            return (output.logits[:, -1, :], *flat)

    def export(name, module, example, input_names, output_names, axes):
        path = directory / f"{name}.onnx"
        if not path.is_file():
            temporary = path.with_suffix(".tmp")
            torch.onnx.export(module.eval(), example, str(temporary), input_names=input_names,
                              output_names=output_names, dynamic_axes=axes, opset_version=17)
            temporary.replace(path)
        return path

    mask = batch["attention_mask"]
    prefix = torch.full_like(batch["input_ids"][:, :1], model.config.decoder_start_token_id)
    encoder = Encoder()
    initial = Decode(False)
    advance = Decode(True)
    directory.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        memory = encoder(batch["input_ids"], mask)
        _, *past = initial(prefix, memory, mask, torch.tensor([0]))
        axis_batch = {0: "batch"}
        axis_input = {0: "batch", 1: "source"}
        names = ["token", "memory", "attention_mask", "position"]
        axes = {"token": axis_batch, "memory": axis_input, "attention_mask": axis_input, "logits": axis_batch}
        length = len(past)
        old = [f"past_{i}" for i in range(length)]
        saved = [f"cache_{i}" for i in range(length)]
        for i in range(length):
            axes[old[i]] = {0: "batch", 2: "past" if i % 4 < 2 else "source"}
            axes[saved[i]] = {0: "batch", 2: "updated" if i % 4 < 2 else "source"}
        paths = [
            export("encoder", encoder, (batch["input_ids"], mask), ["input_ids", "attention_mask"], ["memory"],
                   {"input_ids": axis_input, "attention_mask": axis_input, "memory": axis_input}),
            export("decoder_initial", initial, (prefix, memory, mask, torch.tensor([0])), names,
                   ["logits", *saved], {key: value for key, value in axes.items() if key not in old}),
            export("decoder_cached", advance, (prefix, memory, mask, torch.tensor([1]), *past),
                   [*names, *old], ["logits", *(saved[i] for i in range(length) if i % 4 < 2)],
                   {key: value for key, value in axes.items()
                    if key not in {saved[i] for i in range(length) if i % 4 >= 2}}),
        ]
    return [open_choice_session(path) for path in paths]


def select_torch(torch, model, batches, eos, pad):
    rows = []
    for batch in batches:
        with torch.inference_mode():
            result = model.generate(**batch, max_new_tokens=24, do_sample=False, pad_token_id=pad,
                                    return_dict_in_generate=True, output_scores=True)
            scores = model.compute_transition_scores(result.sequences, result.scores, normalize_logits=True)
        for tokens, log_probs in zip(result.sequences[:, -len(result.scores):].tolist(), scores.tolist()):
            stop = tokens.index(eos) + 1 if eos in tokens else len(tokens)
            rows.append((tokens[:stop], float(np.exp(np.mean(log_probs[:stop])))))
    return rows


def main():
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    torch.set_num_threads(1)
    checkpoint = OUTPUT / "checkpoints" / "google--flan-t5-small--0fc9ddf78a1e"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True).eval()
    rows = read_rows(OUTPUT / "datasets" / "xquad_full.jsonl")
    sample = [next(row for row in rows if row["cluster"] == lang) for lang in sorted({r["cluster"] for r in rows})]
    batches = [tokenizer([prompt_for(row) for row in sample[i:i+4]], padding=True,
                         truncation=True, max_length=1024, return_tensors="pt")
               for i in range(0, len(sample), 4)]
    directory = OUTPUT / "onnx_generation_probe"
    sessions = export_graphs(torch, model, batches[0], directory)
    eos, pad = model.config.eos_token_id, model.config.pad_token_id
    start = model.config.decoder_start_token_id
    select_ort(batches[:1], sessions, start, eos, pad, limit=2)
    t = perf_counter()
    torch_result = select_torch(torch, model, batches, eos, pad)
    torch_time = perf_counter() - t
    t = perf_counter()
    ort_result = select_ort(batches, sessions, start, eos, pad)
    ort_time = perf_counter() - t
    result = dict(samples=len(sample), matching_tokens=sum(a[0] == b[0] for a, b in zip(torch_result, ort_result, strict=True)),
                  max_confidence_error=max(abs(a[1] - b[1]) for a, b in zip(torch_result, ort_result, strict=True)),
                  pytorch_seconds=torch_time, onnx_seconds=ort_time)
    write_json(directory / "benchmark.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
