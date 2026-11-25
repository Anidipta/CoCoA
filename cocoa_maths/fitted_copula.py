import numpy as np


def augment_correlation(correlation, archetypes, clone_retention):
    if not 0 <= clone_retention < 1:
        raise ValueError("Clone retention must be in [0, 1)")
    expanded = clone_retention * correlation[np.ix_(archetypes, archetypes)]
    np.fill_diagonal(expanded, 1.0)
    return expanded


def simulated_scores(correct, calibration_correct, calibration_scores, archetypes, rng):
    scores = np.empty(correct.shape, dtype=float)
    for column, archetype in enumerate(archetypes):
        observed = calibration_scores[:, archetype]
        for outcome in (0, 1):
            mask = correct[:, column] == outcome
            pool = observed[calibration_correct[:, archetype] == outcome]
            scores[mask, column] = rng.choice(pool if len(pool) else observed, size=int(mask.sum()))
    return scores
