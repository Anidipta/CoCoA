import os
from time import perf_counter

import numpy as np

from benchmark_onnx_choices import sample_milu
from config import OUTPUT
from dataset import write_json
from inference import choice_token_ids, fit_prompt_ids
from onnx_scoring import choice_probabilities, open_choice_session, run_choice_session
from run_research import ROSTER


def reduce_projection(source, destination, tokens):
    import onnx
    from onnx import numpy_helper

    model = onnx.load(source)
    graph = model.graph
    projection = graph.node[-1]
    if projection.op_type != "MatMul" or list(projection.output) != [graph.output[0].name]:
        raise ValueError("Expected the choice graph to end in an unmodified vocabulary projection")
    weight = next(tensor for tensor in graph.initializer if tensor.name == projection.input[1])
    if sum(weight.name in node.input for node in graph.node) != 1:
        raise ValueError("The vocabulary projection weight is reused elsewhere in the graph")
    # Preserve exactly the weight columns used by the answer-token probability calculation.
    reduced = np.ascontiguousarray(numpy_helper.to_array(weight)[:, tokens])
    weight.CopyFrom(numpy_helper.from_array(reduced, name=weight.name))
    graph.output[0].type.tensor_type.shape.dim[1].dim_value = len(tokens)
    temporary = destination.with_suffix(".tmp")
    onnx.save_model(model, temporary)
    temporary.replace(destination)


def evaluate(graph, batches, tokens):
    session = open_choice_session(graph)
    run_choice_session(session, batches[0])
    start = perf_counter()
    scores = np.concatenate([choice_probabilities(run_choice_session(session, batch), tokens) for batch in batches])
    return perf_counter() - start, scores


def benchmark(reverse=False):
    from transformers import AutoTokenizer

    repo, revision, chat = ROSTER[1]
    key = f"{repo.replace('/', '--')}--{revision[:12]}"
    checkpoint = OUTPUT / "checkpoints" / key
    directory = OUTPUT / "onnx_latency_probe" / key
    source = directory / "choice_logits_dynamic.onnx"
    destination = directory / "choice_logits_reduced.onnx"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="left", local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokens = choice_token_ids(tokenizer, 4)
    ids = sorted({token for group in tokens for token in group})
    index = {token: i for i, token in enumerate(ids)}
    reduced_tokens = [[index[token] for token in group] for group in tokens]
    rows = sample_milu(OUTPUT / "datasets" / "milu_full.jsonl", per_language=2)
    encoded = [fit_prompt_ids(tokenizer, row, chat, 1024, 4096) for row in rows]
    encoded.sort(key=len)
    batches = [tokenizer.pad({"input_ids": encoded[i:i + 4]}, padding=True, return_tensors="np")
               for i in range(0, len(encoded), 4)]
    if not destination.is_file():
        reduce_projection(source, destination, ids)
    graphs = [("original", source, tokens), ("reduced", destination, reduced_tokens)]
    results = {}
    for name, graph, groups in (reversed(graphs) if reverse else graphs):
        results[name] = evaluate(graph, batches, groups)
        print(f"{name.capitalize()} ONNX graph: {results[name][0]:.2f}s", flush=True)
    baseline, reference = results["original"]
    duration, candidate = results["reduced"]
    matches = int(np.count_nonzero(candidate.argmax(axis=1) == reference.argmax(axis=1)))
    delta = float(np.max(np.abs(candidate - reference)))
    print(f"Reduced ONNX graph: {duration:.2f}s. Decisions match {matches}/{len(rows)}. Max probability delta {delta:g}.",
          flush=True)
    if matches != len(rows) or not 0 <= delta <= 1e-4:
        raise ValueError("Reduced vocabulary projection differs from the reference")
    if duration >= baseline:
        raise ValueError("Reduced vocabulary projection did not speed up the reference")
    receipt = destination.with_name(destination.stem + ("_reverse.json" if reverse else ".json"))
    write_json(receipt, dict(model=repo, checkpoint_revision=revision,
               visible_token_ids=ids, sample_count=len(rows), same_choices=matches, max_probability_delta=delta,
               original_seconds=baseline, reduced_seconds=duration))


if __name__ == "__main__":
    benchmark(os.environ.get("COCOA_PROJECTION_REVERSE") == "1")
