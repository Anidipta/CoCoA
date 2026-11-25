import json
import os
from pathlib import Path
from time import sleep

from run import run_experiment
from config import MILU_ALL, OUTPUT, XQUAD_ALL
from dataset import full_milu_rows, write_json, xquad_rows
from download_models import download_model
from inference import collect


ROSTER = (
    ("google/flan-t5-small", "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab", False),
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac", True),
    ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775", True),
    ("bigscience/mt0-small", "8116a34237e19160ec003147e758f065876d95f0", False),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951", True),
    ("google/flan-t5-base", "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2", False),
    ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", True),
    ("bigscience/mt0-base", "0c500042c1f80b6b6ec208cf73d9ee43f1dac245", False),
    ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", True),
    ("google/flan-t5-large", "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a", False),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "31b70e2e869a7173562077fd711b654946d38674", True),
    ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", True),
    ("sarvamai/sarvam-1", "e9607337286ddf496d4a2562b194e489dcf3feea", False),
    ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1", True),
    ("microsoft/Phi-3-mini-4k-instruct", "f39ac1d28e925b323eae81227eaba4464caced4e", True),
)


def load_tasks(source):
    if source in ("xquad", "xquad_mixed"):
        return xquad_rows(XQUAD_ALL, OUTPUT / "source", None)
    if source == "milu":
        return full_milu_rows(MILU_ALL, OUTPUT / "datasets" / "milu_full.jsonl")
    raise ValueError(f"Unknown research dataset: {source}")


def reduced_choice_projection(folder, revision):
    graph = folder / "choice_logits_reduced.onnx"
    receipts = (graph.with_suffix(".json"), folder / "choice_logits_reduced_reverse.json")
    if not graph.is_file() or not all(path.is_file() for path in receipts):
        return {}
    first, reverse = [json.loads(path.read_text(encoding="utf-8")) for path in receipts]
    if all(meta["checkpoint_revision"] == revision
           and meta["same_choices"] == meta["sample_count"] == 2 * len(MILU_ALL)
           and meta["max_probability_delta"] == 0
           and 0 < meta["reduced_seconds"] < meta["original_seconds"] for meta in (first, reverse)):
        ids = first["visible_token_ids"]
        if ids and ids == reverse["visible_token_ids"] == sorted(set(ids)):
            return {"choice_onnx": str(graph), "choice_onnx_tokens": ids}
    return {}


def model_config(repo, revision, chat, checkpoint, source="xquad"):
    config = dict(name=repo, checkpoint=str(checkpoint.resolve()), checkpoint_revision=revision,
                  cost=1, chat_template=chat, batch_size=4, max_context=1024)
    cpu_fp32 = False
    if repo in ("HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
                "HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct",
                "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"):
        import torch

        # Keep the precision used by saved predictions when resuming on a GPU.
        config["dtype"] = "float32"
        cpu_fp32 = not torch.cuda.is_available()
    if source == "milu":
        config["choice_logits"] = True
        if repo == "google/flan-t5-small" and os.environ.get("COCOA_MILU_ONNX") == "1":
            graph = OUTPUT / "onnx_latency_probe" / "flan_t5_small_choice_logits.onnx"
            if not graph.is_file():
                raise FileNotFoundError(f"Validated FLAN ONNX graph missing: {graph}")
            config["choice_onnx"] = str(graph)
        if cpu_fp32 and os.environ.get("COCOA_MILU_ONNX") == "1":
            folder = OUTPUT / "onnx_latency_probe" / f"{repo.replace('/', '--')}--{revision[:12]}"
            if repo != "HuggingFaceTB/SmolLM2-135M-Instruct":
                folder = folder / "milu"
            graph, receipt = folder / "choice_logits_dynamic.onnx", folder / "benchmark.json"
            if graph.is_file() and receipt.is_file():
                verified = json.loads(receipt.read_text(encoding="utf-8"))
                if (verified.get("model") == repo and verified.get("checkpoint_revision") == revision
                        and verified.get("dataset") == source and verified.get("languages") == sorted(MILU_ALL)
                        and verified.get("same_choices") == verified.get("sample_count") == 2 * len(MILU_ALL)
                        and verified["max_probability_delta"] <= 1e-4
                        and max(verified["onnx_seconds"]) < min(verified["pytorch_seconds"])):
                    config["choice_onnx"] = str(graph)
                    config.update(reduced_choice_projection(folder, revision))
    if source == "xquad" and repo == "google/flan-t5-small" and os.environ.get("COCOA_XQUAD_ONNX") == "1":
        from onnx_generation import GRAPH_FILES

        directory = OUTPUT / "onnx_generation_probe"
        verification = json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
        if verification["matching_tokens"] != len(XQUAD_ALL) or not all(
                (directory / name).is_file() for name in GRAPH_FILES):
            raise RuntimeError("FLAN cached decoder graphs have not passed the generation probe")
        config["generation_onnx"] = str(directory)
    if source == "xquad" and cpu_fp32 and os.environ.get("COCOA_XQUAD_ONNX") == "1":
        folder = OUTPUT / "onnx_latency_probe" / f"{repo.replace('/', '--')}--{revision[:12]}"
        graph = folder / "generation_cached.onnx"
        receipt = graph.with_suffix(".json")
        if graph.is_file() and receipt.is_file():
            verified = json.loads(receipt.read_text(encoding="utf-8"))
            generation = json.loads((checkpoint / "generation_config.json").read_text(encoding="utf-8"))
            if (verified.get("model") == repo and verified.get("checkpoint_revision") == revision
                    and verified.get("languages") == list(XQUAD_ALL)
                    and verified.get("matching_tokens") == verified.get("sample_count") == len(XQUAD_ALL)
                    and verified.get("repetition_penalty", 1.0) == generation.get("repetition_penalty", 1.0)
                    and verified["max_confidence_delta"] <= 1e-4
                    and verified["onnx_seconds"] < verified["pytorch_seconds"]):
                config["generation_onnx"] = str(graph)
    if repo != "google/flan-t5-small":
        config["preserve_prompt_frame"] = True
        if source == "milu":
            config["max_choice_context"] = 4096
    return config


def ready_checkpoint(repo, revision, primary_pid=None):
    path = OUTPUT / "checkpoints" / f"{repo.replace('/', '--')}--{revision[:12]}"
    receipt = path / "cocoa_checkpoint.json"
    if primary_pid is not None:
        import psutil

        leader = OUTPUT / "research_xquad_progress.json"
        while not receipt.exists() and psutil.pid_exists(primary_pid):
            if leader.exists():
                status = json.loads(leader.read_text(encoding="utf-8"))["models"].get(repo, "")
                if status.startswith("failed:"):
                    break
            sleep(20)
    if receipt.exists():
        metadata = json.loads(receipt.read_text(encoding="utf-8"))
        if metadata == {"repository": repo, "revision": revision}:
            return path
    return download_model(repo, revision)


def research(source):
    rows = load_tasks(source)
    inference_source = "xquad" if source == "xquad_mixed" else source
    ready = []
    state = {"dataset": source, "tasks": len(rows), "models": {}}
    progress = OUTPUT / f"research_{source}_progress.json"
    primary_pid = os.environ.get("COCOA_CHECKPOINT_PRIMARY_PID")
    for repo, revision, chat in ROSTER:
        state["models"][repo] = "preparing_checkpoint"
        write_json(progress, state)
        try:
            checkpoint = ready_checkpoint(repo, revision, int(primary_pid) if primary_pid else None)
            model = model_config(repo, revision, chat, checkpoint, inference_source)
            state["models"][repo] = "running_primary_inference"
            write_json(progress, state)
            collect(rows, [model], OUTPUT / "outputs.sqlite", 1)
            ready.append(model)
            state["models"][repo] = "primary_complete"
        except (OSError, RuntimeError, ValueError) as error:
            state["models"][repo] = f"failed:{type(error).__name__}"
            print(f"{repo}: {type(error).__name__}", flush=True)
        write_json(progress, state)
    if len(ready) != len(ROSTER):
        raise RuntimeError(f"Primary results are complete for {len(ready)}/{len(ROSTER)} models")
    os.environ["COCOA_MODELS"] = json.dumps(ready)
    os.environ["COCOA_FULL_DATA"] = "1"
    os.environ.pop("COCOA_LIMIT", None)
    mode = {"xquad": "xquad_neural_research", "xquad_mixed": "xquad_mixed_review", "milu": "milu"}[source]
    run_experiment(mode)
    state["inference_and_evaluation_complete"] = True
    write_json(progress, state)

    from audit_research import audit_research
    from failure_slices import failure_slices
    from fitted_scaling import fitted_scaling

    output = OUTPUT / f"{mode}_full"
    fitted_scaling(output, output / "fitted_scaling.csv")
    failure_slices(output)
    if source != "xquad_mixed":
        audit_research(source)
    state["evaluation_complete"] = True
    write_json(progress, state)


def main():
    dataset = os.environ.get("COCOA_DATASET", "xquad")
    for source in ("milu", "xquad") if dataset == "both" else (dataset,):
        research(source)


if __name__ == "__main__":
    main()
