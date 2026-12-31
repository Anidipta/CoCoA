import numpy as np
from scipy.special import logsumexp, softmax


def choice_probabilities(logits, tokens):
    scores = np.stack([logsumexp(logits[:, indices], axis=1) for indices in tokens], axis=1)
    return softmax(scores, axis=1)


def open_choice_session(graph):
    import onnxruntime as ort

    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1
    settings.inter_op_num_threads = 1
    return ort.InferenceSession(str(graph), sess_options=settings, providers=["CPUExecutionProvider"])


def run_choice_session(session, inputs):
    feed = {key: np.asarray(inputs[key], dtype=np.int64) for key in ("input_ids", "attention_mask")}
    return session.run(None, feed)[0]
