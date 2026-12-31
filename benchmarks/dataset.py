import hashlib
import json
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from re import fullmatch

import numpy as np
import requests

from config import ROOT


def normalize(value):
    return " ".join("".join(c if not unicodedata.category(c).startswith("P") else " "
                            for c in unicodedata.normalize("NFKC", value).casefold()).split())


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def xquad_rows(languages, cache, limit=180):
    revision = "c96a10d90ed9b38cc2108cac6f515a1b8bfdc230"
    repo = f"https://raw.githubusercontent.com/google-research-datasets/indic-gen-bench/{revision}"

    def load_language(language):
        source = f"{repo}/xquad_in/xquad_{language}_test.json"
        path = cache / revision / f"xquad_{language}_test.json"
        if not path.exists():
            response = requests.get(source, timeout=(20, 90))
            response.raise_for_status()
            write_json(path, response.json())
        examples = json.loads(path.read_text(encoding="utf-8"))["examples"]
        rows = []
        for row in sorted(examples, key=lambda item: digest(item["id"]))[:limit]:
            rows.append(dict(id=f"xquad:{language}:{row['id']}", group=f"xquad:{row['id']}",
                             cluster=language, topic="reading_comprehension", kind="generation",
                             question=row["question"], context=row["context"],
                             references=[a["text"] for a in row["answers"]], source=source))
        return rows

    with ThreadPoolExecutor(max_workers=4) as pool:
        return [row for records in pool.map(load_language, languages) for row in records]


def milu_rows(languages, limit=None):
    from dotenv import load_dotenv
    from huggingface_hub import get_token, hf_hub_download
    import pyarrow.parquet as parquet

    load_dotenv(ROOT / ".env", override=False)
    if not get_token():
        raise RuntimeError("MILU requires a Hugging Face token with approved access to ai4bharat/MILU.")

    revision = "846d7016558b2004386f30e59a2158731262492f"
    rows = []
    for language in languages:
        filename = f"{language}/test-00000-of-00001.parquet"
        path = hf_hub_download("ai4bharat/MILU", filename, repo_type="dataset", revision=revision, token=True)
        data = parquet.read_table(path).to_pylist()
        source = f"https://huggingface.co/datasets/ai4bharat/MILU/blob/{revision}/{filename}"
        unique = {}
        conflicts = set()
        for raw in data:
            translated = raw.get("translation_status", raw.get("is_translated", raw.get("translated")))
            translated = str(translated).strip().lower() in {"true", "translated", "yes", "1"}
            options, label = milu_answer(raw)
            source_id = raw.get("source_question_id") or raw.get("original_question_id")
            group = source_id or digest(normalize(raw["question"]))
            identifier = digest([language, raw["question"], options])
            record = dict(id=f"milu:{identifier}", group=f"milu:{group}", cluster=language,
                          topic=raw.get("subject", "unknown"), kind="mcq", question=raw["question"],
                          options=options, label=label, source=source, translated=translated,
                          translation_group_known=bool(source_id))
            previous = unique.get(identifier)
            if previous is not None and previous["label"] != label:
                conflicts.add(identifier)
            if previous is not None:
                record["translated"] |= previous["translated"]
            unique[identifier] = record
        for identifier in conflicts:
            unique.pop(identifier)
        rows.extend(sorted(unique.values(), key=lambda row: row["id"])[:limit])
        print(f"MILU {language}: {len(data)} source rows, {len(unique)} distinct tasks, "
              f"{len(conflicts)} excluded conflicting IDs", flush=True)
    return rows


def milu_answer(raw):
    options = raw.get("options")
    if options is None:
        keys = [f"option{i}" for i in "1234"] if "option1" in raw else [f"option_{i}" for i in "abcd"]
        options = [raw[key] for key in keys]
    answer = raw.get("answer", raw.get("correct_answer", raw.get("target", raw.get("label"))))
    code = str(answer).strip().lower()
    named = fullmatch(r"option_?([1-4a-d])", code)
    if named:
        label = "1234".index(named[1]) if named[1].isdigit() else "abcd".index(named[1])
    elif isinstance(answer, str) and answer.strip() in options:
        label = options.index(answer.strip())
    elif len(code) == 1 and code in "abcd":
        label = "abcd".index(code)
    else:
        label = int(code)
    if not 0 <= label < len(options):
        raise ValueError(f"Invalid MILU label: {answer!r}")
    return options, label


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def full_milu_rows(languages, cache_path):
    if cache_path.is_file():
        rows = read_rows(cache_path)
        if set(languages) == {row["cluster"] for row in rows}:
            return rows
        raise ValueError("Cached MILU export has an incomplete language list")
    rows = milu_rows(languages)
    write_rows(cache_path, rows)
    return rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def split_rows(rows, seed):
    # Global group hashes keep matching translations in the same split across languages.
    buckets = defaultdict(lambda: defaultdict(list))
    ids = set()
    if not rows:
        raise ValueError("No dataset rows were loaded")
    test_only_groups = {row["group"] for row in rows
                        if row.get("translated") and not row.get("translation_group_known")}
    for index, row in enumerate(rows):
        if row["id"] in ids:
            raise ValueError(f"Duplicate task ID: {row['id']}")
        ids.add(row["id"])
        draw = int(digest([seed, row["group"]])[:12], 16) / 16**12
        part = "test" if row["group"] in test_only_groups else (
            "calibration" if draw < .4 else "selection" if draw < .7 else "test")
        buckets[row["cluster"]][part].append(index)
    for cluster, parts in buckets.items():
        if set(parts) != {"calibration", "selection", "test"}:
            raise ValueError(f"Cluster {cluster} has an empty split; increase its sample size")
    return {c: {p: np.array(i) for p, i in parts.items()} for c, parts in sorted(buckets.items())}
