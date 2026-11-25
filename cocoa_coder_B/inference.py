import gc
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path, PurePosixPath, PureWindowsPath
from time import perf_counter

import numpy as np

from dataset import digest, normalize


def prompt_for(row):
    if row["kind"] == "mcq":
        options = "\n".join(f"{chr(65+i)}. {item}" for i, item in enumerate(row["options"]))
        return f"Choose the correct answer. Output only its letter.\n{row['question']}\n{options}\nAnswer:"
    return (f"Answer the question with a short span copied from the passage. Output only the span.\n"
            f"Question: {row['question']}\nPassage: {row['context']}\nAnswer:")


def render_prompt(tokenizer, row, chat):
    prompt = prompt_for(row)
    if chat:
        return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    return prompt


def fit_prompt_ids(tokenizer, row, chat, limit, max_choice_context=None):
    # Trim only the passage or question stem, keeping the answer choices and the final answer marker.
    def encode(item):
        return tokenizer.encode(render_prompt(tokenizer, item, chat), add_special_tokens=not chat)

    full = encode(row)
    if len(full) <= limit:
        return full
    field = "context" if row["kind"] == "generation" else "question"
    text = row[field]
    shortest = encode({**row, field: ""})
    if len(shortest) > limit:
        if row["kind"] != "mcq" or max_choice_context is None or len(shortest) >= max_choice_context:
            raise ValueError("The configured input limit cannot fit the prompt frame and complete answer choices")
        # Give a long set of choices extra context and keep room for the question stem.
        limit = min(max_choice_context, len(shortest) + 128)
        if len(full) <= limit:
            return full
    low, high = 0, len(text)
    while low + 1 < high:
        middle = (low + high) // 2
        candidate = encode({**row, field: text[:middle]})
        if len(candidate) <= limit:
            low, shortest = middle, candidate
        else:
            high = middle
    return shortest


def lexical_predict(row, name, seed):
    rng = np.random.default_rng(seed)
    query = set(normalize(row["question"]).split())
    if row["kind"] == "mcq":
        candidates = row["options"]
    else:
        words = [(w, normalize(w)) for w in row["context"].split()]
        words = [(word, token) for word, token in words if token]
        counts = Counter(token for _, token in words)
        numeric = any(c.isdigit() for c in row["question"]) or any(
            marker in normalize(row["question"]) for marker in ("कितन", "எத்தனை", "how many", "year"))
        choices = []
        for i, (word, token) in enumerate(words):
            if token in query:
                continue
            nearby = {token for _, token in words[max(0, i-5):i+6]}
            score = len(nearby & query) + 1 / (1 + i)
            if name == "number_span":
                score += 5 * (numeric and any(c.isdigit() for c in token))
            if name == "frequent_span":
                score = counts[token] + score / 10
            if name == "rare_span":
                score += 1 / counts[token] + len(token) / 20
            choices.append((score, word))
        if not choices:
            return "", 0.0
        scores = np.array([x[0] for x in choices])
        candidates = [x[1] for x in choices]
    if row["kind"] == "mcq":
        scores = np.array([len(query & set(normalize(x).split())) for x in candidates], float)
    if seed:
        scores += rng.gumbel(0, .35, len(scores))
    pick = int(np.argmax(scores))
    other = np.delete(scores, pick)
    margin = scores[pick] - other.max() if len(other) else 1.0
    return (chr(65 + pick) if row["kind"] == "mcq" else candidates[pick]), float(min(.99, .5 + .1 * margin))


def choice_token_ids(tokenizer, count):
    candidates = []
    for i in range(count):
        letter = chr(65 + i)
        ids = set()
        for text in (letter, f" {letter}", f"{letter}.", f" {letter}."):
            encoded = tokenizer.encode(text, add_special_tokens=False)
            if len(encoded) == 1 and encoded[0] not in tokenizer.all_special_ids:
                ids.add(encoded[0])
        if not ids:
            raise ValueError(f"No usable single-token representation of answer {letter}")
        candidates.append(ids)
    if len(set.union(*candidates)) != sum(map(len, candidates)):
        raise ValueError("The tokenizer assigned an answer token to multiple options")
    return [sorted(ids) for ids in candidates]


def score_choices(torch, engine, inputs, count, ids, seed, pad):
    # One decoding step supplies logits for each allowed answer token.
    result = engine.generate(**inputs, max_new_tokens=1, do_sample=False, pad_token_id=pad,
                             output_logits=True, return_dict_in_generate=True)
    logits = result.logits[0].float()
    choices = torch.stack([torch.logsumexp(logits[:, choice], dim=1) for choice in ids[:count]], dim=1)
    probabilities = choices.softmax(dim=1)
    selected = torch.multinomial(probabilities, 1).squeeze(1) if seed else probabilities.argmax(dim=1)
    return [(chr(65 + i), score) for i, score in zip(
        selected.tolist(), probabilities.gather(1, selected[:, None]).ravel().tolist(), strict=True)]


def build_onnx_predictor(model):
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from onnx_scoring import choice_probabilities, open_choice_session, run_choice_session

    checkpoint = model["checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    if not config.is_encoder_decoder:
        tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    session = open_choice_session(model["choice_onnx"])
    projection = {token: i for i, token in enumerate(model.get("choice_onnx_tokens", ()))}
    if projection and session.get_outputs()[0].shape[-1] != len(projection):
        raise ValueError("The ONNX answer graph does not match its projected vocabulary")
    by_count = {}

    def predict(rows, seed):
        count = len(rows[0]["options"])
        if any(row["kind"] != "mcq" or len(row["options"]) != count for row in rows):
            raise ValueError("ONNX choice scoring requires an MCQ batch with a shared number of choices")
        if count not in by_count:
            tokens = choice_token_ids(tokenizer, count)
            by_count[count] = [[projection[token] for token in group] for group in tokens] if projection else tokens
        limit = int(model.get("max_context", 1536))
        chat = model.get("chat_template", False)
        if model.get("preserve_prompt_frame", False):
            choice_limit = int(model.get("max_choice_context", limit))
            max_positions = getattr(config, "max_position_embeddings", None)
            if max_positions is not None:
                choice_limit = min(choice_limit, max_positions)
            ids = [fit_prompt_ids(tokenizer, row, chat, limit, choice_limit) for row in rows]
            if len(rows) > 1 and any(len(item) > limit for item in ids):
                return [predict([row], seed)[0] for row in rows]
            inputs = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="np")
        else:
            prompts = [render_prompt(tokenizer, row, chat) for row in rows]
            inputs = tokenizer(prompts, return_tensors="np", truncation=True, padding=True,
                               add_special_tokens=not chat, max_length=limit)
        probabilities = choice_probabilities(run_choice_session(session, inputs), by_count[count])
        if seed:
            generator = torch.Generator().manual_seed(seed)
            picks = torch.multinomial(torch.from_numpy(probabilities), 1, generator=generator).ravel().tolist()
        else:
            picks = probabilities.argmax(axis=1).tolist()
        return [(chr(65 + pick), float(probabilities[i, pick])) for i, pick in enumerate(picks)]

    return predict


def build_onnx_generation_predictor(model):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from onnx_generation import open_generation_sessions, select_causal_ort, select_ort
    from onnx_scoring import open_choice_session

    checkpoint = model["checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    if not config.is_encoder_decoder:
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        shape = config.num_hidden_layers, config.num_key_value_heads, config.hidden_size // config.num_attention_heads
        generation = GenerationConfig.from_pretrained(checkpoint, local_files_only=True)
        eos = generation.eos_token_id
        repetition_penalty = generation.repetition_penalty
    sessions = None
    sampled = None

    def predict(rows, seed):
        nonlocal sessions, sampled
        if seed:
            if sampled is None:
                sampled = build_predictor({key: value for key, value in model.items() if key != "generation_onnx"})
            return sampled(rows, seed)
        if any(row["kind"] != "generation" for row in rows):
            raise ValueError("The ONNX generation model requires text generation rows")
        context_limit = int(model.get("max_context", 1536))
        limit = int(model.get("max_new_tokens", 24))
        if config.is_encoder_decoder:
            if sessions is None:
                sessions = open_generation_sessions(model["generation_onnx"])
            inputs = tokenizer([prompt_for(row) for row in rows], return_tensors="np", truncation=True,
                               padding=True, max_length=context_limit)
            outputs = select_ort([inputs], sessions, config.decoder_start_token_id, config.eos_token_id,
                                 config.pad_token_id, limit)
        else:
            if sessions is None:
                sessions = open_choice_session(model["generation_onnx"])
            ids = [fit_prompt_ids(tokenizer, row, model.get("chat_template", False), context_limit, context_limit)
                   for row in rows]
            inputs = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="np")
            outputs = select_causal_ort(inputs, sessions, shape, eos, tokenizer.pad_token_id, limit,
                                        repetition_penalty=repetition_penalty)
        return [(tokenizer.decode(tokens, skip_special_tokens=True).strip(), confidence)
                for tokens, confidence in outputs]

    return predict


def build_predictor(model):
    if "checkpoint" not in model:
        return lambda rows, seed: [lexical_predict(row, model["name"], seed) for row in rows]
    if model.get("choice_onnx"):
        return build_onnx_predictor(model)
    if model.get("generation_onnx"):
        return build_onnx_generation_predictor(model)
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    checkpoint = model["checkpoint"]
    options = {"revision": model.get("revision"), "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, **options)
    config = AutoConfig.from_pretrained(checkpoint, **options)
    cls = AutoModelForSeq2SeqLM if config.is_encoder_decoder else AutoModelForCausalLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = cls.from_pretrained(checkpoint, torch_dtype=model.get("dtype", "auto"), **options).to(device).eval()
    if not config.is_encoder_decoder:
        tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    answer_tokens = {}

    def predict(rows, seed):
        context_limit = int(model.get("max_context", 1536))
        chat = model.get("chat_template", False)
        if model.get("preserve_prompt_frame", False):
            max_choice_context = int(model.get("max_choice_context", context_limit))
            architecture_limit = getattr(config, "max_position_embeddings", None)
            if architecture_limit is not None:
                max_choice_context = min(max_choice_context, architecture_limit)
            ids = [fit_prompt_ids(tokenizer, row, chat, context_limit, max_choice_context) for row in rows]
            if len(rows) > 1 and any(len(item) > context_limit for item in ids):
                return [predict([row], seed)[0] for row in rows]
            inputs = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(device)
        else:
            prompts = [render_prompt(tokenizer, row, chat) for row in rows]
            inputs = tokenizer(prompts, return_tensors="pt", truncation=True, padding=True,
                               add_special_tokens=not chat, max_length=context_limit).to(device)
        if seed:
            torch.manual_seed(seed)
        limit = int(model.get("max_new_tokens", 8 if rows[0]["kind"] == "mcq" else 24))
        sampling = {"temperature": .8, "top_p": .95} if seed else {}
        with torch.inference_mode():
            pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            if rows[0]["kind"] == "mcq" and model.get("choice_logits"):
                count = len(rows[0]["options"])
                if any(len(row["options"]) != count for row in rows):
                    raise ValueError("A multiple-choice inference batch must use one choice count")
                if count not in answer_tokens:
                    answer_tokens[count] = choice_token_ids(tokenizer, count)
                return score_choices(torch, engine, inputs, count, answer_tokens[count], seed, pad)
            result = engine.generate(**inputs, max_new_tokens=limit, do_sample=bool(seed), pad_token_id=pad,
                                     output_scores=True, return_dict_in_generate=True, **sampling)
            scores = engine.compute_transition_scores(result.sequences, result.scores, normalize_logits=True)
        tokens = result.sequences[:, -len(result.scores):]
        active = torch.ones_like(tokens, dtype=torch.bool)
        eos = engine.generation_config.eos_token_id
        if eos is not None and tokens.shape[1] > 1:
            stops = torch.as_tensor([eos] if isinstance(eos, int) else eos, device=tokens.device)
            active[:, 1:] = ~torch.isin(tokens[:, :-1], stops).cumsum(1).bool()
        confidence = (scores.masked_fill(~active, 0).sum(1) / active.sum(1)).exp().tolist()
        outputs = [(answer.strip(), score) for answer, score in
                   zip(tokenizer.batch_decode(tokens, skip_special_tokens=True), confidence, strict=True)]
        for index, (row, (_, score)) in enumerate(zip(rows, outputs, strict=True)):
            if 0 <= score <= 1:
                continue
            if len(rows) == 1:
                raise RuntimeError(f"Invalid generation confidence for {row['id']} from {model['name']}")
            # Retry invalid results without the left padding from the original batch.
            outputs[index] = predict([row], seed)[0]
        return outputs

    return predict


def parse_output(row, raw):
    if row["kind"] == "generation":
        return normalize(raw)
    value = raw.strip()
    match = re.match(r"^(?:answer\s*:\s*)?\(?([A-Z])\b", value, re.I)
    if match:
        index = ord(match[1].upper()) - 65
        if index < len(row["options"]):
            return index
    matches = [i for i, text in enumerate(row["options"]) if normalize(value) == normalize(text)]
    return matches[0] if len(matches) == 1 else -1


def cache_origin(connection, checkpoint_root):
    connection.execute("CREATE TABLE IF NOT EXISTS cache_origin (id INTEGER PRIMARY KEY, checkpoint_root TEXT NOT NULL)")
    connection.execute("INSERT OR IGNORE INTO cache_origin VALUES (1, ?)", (str(checkpoint_root),))
    connection.commit()
    root = connection.execute("SELECT checkpoint_root FROM cache_origin WHERE id=1").fetchone()[0]
    windows = PureWindowsPath(root)
    return windows if windows.is_absolute() else PurePosixPath(root)


def cache_model_options(model, local_checkpoint_root, original_checkpoint_root):
    runtime = {"choice_onnx", "choice_onnx_tokens", "generation_onnx"}
    options = {key: value for key, value in model.items() if key not in runtime}
    if model.get("checkpoint_revision") and model.get("checkpoint"):
        checkpoint = Path(model["checkpoint"])
        if checkpoint.parent == local_checkpoint_root:
            # Keep legacy keys valid when both the checkpoint and SQLite database move.
            options["checkpoint"] = str(original_checkpoint_root / checkpoint.name)
    return options


def collect(rows, models, path, draws, repeats=None, existing=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {} if existing is None else existing
    with closing(sqlite3.connect(path, timeout=60)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS output (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        local_checkpoint_root = (path.parent / "checkpoints").resolve()
        original_checkpoint_root = cache_origin(conn, local_checkpoint_root)
        for model in models:
            cache_model = cache_model_options(model, local_checkpoint_root, original_checkpoint_root)
            predict = None
            pending = []
            for row in rows:
                for draw in range(draws):
                    identity = row["id"], model["name"], draw
                    if identity in data or (draw and repeats is not None and
                                            (row["cluster"], model["name"]) not in repeats):
                        continue
                    seed = 0 if draw == 0 else 1 + int(digest([row["id"], draw])[:7], 16)
                    revision = "inference-v4" if "checkpoint" in model else "inference-v3"
                    key = digest([revision, cache_model, prompt_for(row), seed])
                    entry = conn.execute("SELECT payload FROM output WHERE key=?", (key,)).fetchone()
                    if entry is None:
                        pending.append((identity, key, row, seed))
                    else:
                        data[identity] = json.loads(entry[0])
            if not pending:
                continue
            stage = "primary" if draws == 1 else "self-consistency"
            started = perf_counter()
            required = sum(draws if repeats is None or (row["cluster"], model["name"]) in repeats else 1
                           for row in rows)
            print(f"{model['name']}: {required - len(pending)} saved, {len(pending)} uncached {stage} calls", flush=True)
            # Clear predictor cycles left by a failed inference before allocating new weights.
            gc.collect()
            predict = build_predictor(model)
            completed = 0
            next_update = 250
            for batch in inference_batches(pending, int(model.get("batch_size", 8))):
                start = perf_counter()
                outputs = predict([entry[2] for entry in batch], batch[0][3])
                seconds = (perf_counter() - start) / len(batch)
                entries = []
                for (identity, key, _, seed), (raw, confidence) in zip(batch, outputs, strict=True):
                    item = dict(raw=raw, confidence=confidence, seconds=seconds)
                    if model.get("choice_onnx_tokens"):
                        item["backend"] = "onnx-fp32-reduced"
                    elif model.get("choice_onnx") or (model.get("generation_onnx") and not seed):
                        item["backend"] = "onnx-fp32"
                    data[identity] = item
                    entries.append((key, json.dumps(item)))
                conn.executemany("INSERT OR IGNORE INTO output VALUES (?,?)", entries)
                conn.commit()
                completed += len(entries)
                if completed >= next_update or completed == len(pending):
                    rate = completed / (perf_counter() - started)
                    print(f"{model['name']}: {completed}/{len(pending)} {stage} calls ({rate:.2f}/s)", flush=True)
                    next_update = (completed // 250 + 1) * 250
            # Release the model weights held by the predictor's retry closure.
            del predict
            gc.collect()
    return data


def inference_batches(pending, batch_size):
    # Preserve independent per-item seeds for sampled self-consistency draws.
    if batch_size < 1:
        raise ValueError("Inference batch size must be positive")
    from itertools import groupby

    def shape(entry):
        return entry[2]["kind"], len(entry[2].get("options", ()))

    greedy = sorted((entry for entry in pending if entry[3] == 0),
                    key=lambda entry: (shape(entry), len(prompt_for(entry[2])), entry[0]))
    for _, entries in groupby(greedy, key=shape):
        group = list(entries)
        for start in range(0, len(group), batch_size):
            yield group[start:start + batch_size]
    for entry in pending:
        if entry[3]:
            yield [entry]


def matrices(rows, models, data, draws):
    shape = (len(rows), len(models), draws)
    answers = np.full(shape, -1, dtype=np.int32)
    confidence = np.zeros(shape)
    correct = np.zeros(shape, dtype=np.uint8)
    labels = np.empty(len(rows), dtype=np.int32)
    for i, row in enumerate(rows):
        keys = {}
        references = {normalize(ref) for ref in row.get("references", [])} - {""}
        labels[i] = row["label"] if row["kind"] == "mcq" else -1
        for j, model in enumerate(models):
            for k in range(draws):
                item = data.get((row["id"], model["name"], k))
                if item is None and k:
                    continue
                if item is None:
                    raise ValueError(f"No primary model answer for {row['id']}: {model['name']}")
                answer = parse_output(row, item["raw"])
                confidence[i, j, k] = item["confidence"]
                if row["kind"] == "mcq":
                    answers[i, j, k] = answer
                    correct[i, j, k] = answer == labels[i]
                elif answer:
                    answers[i, j, k] = keys.setdefault(answer, len(keys))
                    correct[i, j, k] = answer in references
    return answers, confidence, correct, labels
