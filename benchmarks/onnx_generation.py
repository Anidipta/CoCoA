from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from onnx_scoring import open_choice_session


GRAPH_FILES = ("encoder.onnx", "decoder_initial.onnx", "decoder_cached.onnx")


def open_generation_sessions(directory):
    return [open_choice_session(Path(directory) / name) for name in GRAPH_FILES]


def ort_run(session, fields):
    return session.run(None, {arg.name: fields[arg.name] for arg in session.get_inputs()})


def select_ort(batches, sessions, start, eos, pad, limit=24):
    if limit < 1:
        raise ValueError("Generation must allow at least one token")
    outputs = []
    for batch in batches:
        fields = {key: np.asarray(batch[key], dtype=np.int64) for key in ("input_ids", "attention_mask")}
        (fields["memory"],) = ort_run(sessions[0], fields)
        count = len(fields["input_ids"])
        selected = [[] for _ in range(count)]
        scores = [[] for _ in range(count)]
        alive = np.ones(count, dtype=bool)
        fields["token"] = np.full((count, 1), start, dtype=np.int64)
        cache = []
        for step in range(limit):
            fields["position"] = np.asarray([step], dtype=np.int64)
            fields.update({f"past_{i}": item for i, item in enumerate(cache)})
            logits, *updated = ort_run(sessions[1 if step == 0 else 2], fields)
            if step == 0:
                cache = updated
            else:
                # Update the growing self-attention state and reuse the fixed cross-attention state.
                positions = [i for i in range(len(cache)) if i % 4 < 2]
                for i, item in zip(positions, updated, strict=True):
                    cache[i] = item
            picks = logits.argmax(1)
            log_probs = logits[np.arange(count), picks] - logsumexp(logits, axis=1)
            for i in np.flatnonzero(alive):
                selected[i].append(int(picks[i]))
                scores[i].append(float(log_probs[i]))
            alive &= picks != eos
            if not alive.any():
                break
            fields["token"] = np.where(alive, picks, pad).astype(np.int64)[:, None]
        outputs.extend((tokens, float(np.exp(np.mean(lp)))) for tokens, lp in zip(selected, scores, strict=True))
    return outputs


def select_causal_ort(batch, session, shape, eos, pad, limit=24, repetition_penalty=1.0):
    if limit < 1:
        raise ValueError("Generation must allow at least one token")
    id_type = next(field.type for field in session.get_inputs() if field.name == "input_ids")
    id_dtype = {"tensor(int32)": np.int32, "tensor(int64)": np.int64}[id_type]
    ids = np.asarray(batch["input_ids"], dtype=id_dtype)
    history = ids
    attention = np.asarray(batch["attention_mask"], dtype=np.int64)
    count = len(ids)
    row_indices = np.arange(count)
    layers, heads, head_size = shape
    past = [np.empty((count, heads, 0, head_size), dtype=np.float32) for _ in range(2 * layers)]
    alive = np.ones(count, dtype=bool)
    selected = [[] for _ in range(count)]
    scores = [[] for _ in range(count)]
    for _ in range(limit):
        fields = {"input_ids": ids, "attention_mask": attention}
        fields.update({f"past_{i}": state for i, state in enumerate(past)})
        logits, *past = session.run(None, fields)
        if repetition_penalty != 1.0:
            # Penalize every token already present in the prompt or generated prefix.
            seen = logits[row_indices[:, None], history]
            logits[row_indices[:, None], history] = np.where(seen < 0, seen * repetition_penalty,
                                                            seen / repetition_penalty)
        picks = logits.argmax(axis=1)
        probabilities = logits[row_indices, picks] - logsumexp(logits, axis=1)
        for index in np.flatnonzero(alive):
            selected[index].append(int(picks[index]))
            scores[index].append(float(probabilities[index]))
        alive &= ~np.isin(picks, eos)
        if not alive.any():
            break
        # Feed one token per row once the prompt is in the attention cache.
        ids = np.where(alive, picks, pad).astype(id_dtype)[:, None]
        attention = np.column_stack((attention, np.ones(count, dtype=np.int64)))
        if repetition_penalty != 1.0:
            history = np.column_stack((history, ids))
    return [(tokens, float(np.exp(np.mean(lp)))) for tokens, lp in zip(selected, scores, strict=True)]
