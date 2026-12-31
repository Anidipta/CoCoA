import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import sleep, time_ns

import requests

from config import OUTPUT
from dataset import write_json


def fetch_range(url, destination, start, end, size):
    length = end - start + 1
    if destination.exists() and destination.stat().st_size == length:
        return
    for attempt in range(5):
        temporary = destination.with_name(destination.name + ".tmp")
        try:
            headers = {"Range": f"bytes={start}-{end}"}
            params = {"download": "true", "cocoa_range": start}
            if attempt:
                # Request a fresh redirect when a cached signed URL has expired.
                params["cocoa_retry"] = time_ns()
            with requests.get(url, params=params, headers=headers, stream=True, timeout=(20, 60)) as response:
                response.raise_for_status()
                if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise ValueError("Checkpoint server returned an unexpected byte range")
                with temporary.open("wb") as stream:
                    for chunk in response.iter_content(1 << 20):
                        stream.write(chunk)
            if temporary.stat().st_size != length:
                raise ValueError("Checkpoint range has the wrong size")
            temporary.replace(destination)
            return
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            sleep(2 ** attempt)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_weights(url, path, size, checksum):
    if path.exists() and path.stat().st_size == size and file_sha(path) == checksum:
        return
    chunk_size = 8 << 20
    chunks = [(path.with_suffix(f".part{i}"), start, min(size, start + chunk_size) - 1)
              for i, start in enumerate(range(0, size, chunk_size))]
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(fetch_range, url, piece, start, end, size) for piece, start, end in chunks]
        for number, future in enumerate(as_completed(futures), 1):
            future.result()
            if number % 10 == 0 or number == len(chunks):
                print(f"{path.parent.name}: verified range sizes {number}/{len(chunks)}", flush=True)
    temporary = path.with_suffix(".assembling")
    with temporary.open("wb") as stream:
        for piece, _, _ in chunks:
            with piece.open("rb") as source:
                while chunk := source.read(1 << 20):
                    stream.write(chunk)
    if file_sha(temporary) != checksum:
        temporary.unlink()
        for piece, _, _ in chunks:
            piece.unlink()
        raise ValueError(f"Checkpoint checksum mismatch: {path.name}")
    temporary.replace(path)
    for piece, _, _ in chunks:
        piece.unlink()


def download_model(repo, revision=None):
    api = f"https://huggingface.co/api/models/{repo}"
    if revision:
        api += f"/revision/{revision}"
    info = requests.get(api, params={"blobs": "true"},
                        timeout=(20, 60))
    info.raise_for_status()
    meta = info.json()
    if revision and revision != meta["sha"]:
        raise ValueError(f"Checkpoint revision changed for {repo}")
    revision = meta["sha"]
    root = OUTPUT / "checkpoints" / f"{repo.replace('/', '--')}--{revision[:12]}"
    root.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"
    file_names = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json", "added_tokens.json", "spiece.model", "tokenizer.model",
                  "sentencepiece.bpe.model", "vocab.json", "merges.txt", "model.safetensors.index.json",
                  "chat_template.jinja"}
    weights = []
    for item in meta["siblings"]:
        name = item["rfilename"]
        if "/" in name:
            continue
        if name.endswith(".safetensors"):
            weights.append(item)
        elif name in file_names and not (root / name).exists():
            response = requests.get(base + name, timeout=(20, 60))
            response.raise_for_status()
            (root / name).write_bytes(response.content)
    if not weights:
        raise ValueError(f"No root-level Safetensors checkpoint available: {repo}")
    single = [item for item in weights if item["rfilename"] == "model.safetensors"]
    for item in single or weights:
        name = item["rfilename"]
        lfs = item["lfs"]
        download_weights(base + name, root / name, lfs["size"], lfs["sha256"])
    write_json(root / "cocoa_checkpoint.json", {"repository": repo, "revision": revision})
    print(f"Checkpoint ready: {root}", flush=True)
    return root


def main():
    for repo in json.loads(os.environ.get("COCOA_CHECKPOINTS", '["google/flan-t5-small"]')):
        download_model(repo)


if __name__ == "__main__":
    main()
