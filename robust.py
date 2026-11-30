"""Malicious hospitals and robust aggregation for PrivaMed.

Attacks a malicious hospital can run:
- label_flip:  trains on flipped diagnoses (sick <-> healthy), like a hospital
               with corrupted or deliberately poisoned records
- sign_flip:   model poisoning: sends its update reversed and scaled up, to
               push the shared model in the wrong direction

Aggregation rules (the server-side defence). Plain FedAvg takes a weighted
mean, so one bad update can drag it anywhere. The robust rules below match
Flower's FedMedian, FedTrimmedAvg and Krum strategies; these numpy versions
are used by experiments.py, the Flower versions by server.py.
"""

import numpy as np

ATTACKS = ("none", "label_flip", "sign_flip")
AGGREGATIONS = ("mean", "median", "trimmed", "krum")
SIGN_FLIP_SCALE = 5.0
TRIM_BETA = 0.2


def poison_labels(y, attack):
    return 1.0 - np.asarray(y) if attack == "label_flip" else y


def poison_update(global_weights, local_weights, attack, scale=SIGN_FLIP_SCALE):
    """Model poisoning: send global - scale * (local - global)."""
    if attack != "sign_flip":
        return local_weights
    return [g - scale * (w - g) for g, w in zip(global_weights, local_weights)]


def _flatten(update):
    return np.concatenate([np.ravel(w) for w in update])


def aggregate(updates, sizes, rule, num_malicious=1, beta=TRIM_BETA):
    """Combine hospital updates (lists of arrays) with the given rule."""
    sizes = np.asarray(sizes, dtype="float64")
    layers = list(zip(*updates))
    if rule == "mean":
        weights = sizes / sizes.sum()
        return [sum(w * u for w, u in zip(weights, layer)) for layer in layers]
    if rule == "median":
        return [np.median(np.stack(layer), axis=0) for layer in layers]
    if rule == "trimmed":
        n = len(updates)
        cut = int(np.floor(beta * n))
        out = []
        for layer in layers:
            stacked = np.sort(np.stack(layer), axis=0)
            out.append(stacked[cut:n - cut].mean(axis=0))
        return out
    if rule == "krum":
        # pick the update closest to its n - f - 2 nearest neighbours
        flat = np.stack([_flatten(u) for u in updates])
        n = len(updates)
        k = max(1, n - num_malicious - 2)
        dists = ((flat[:, None, :] - flat[None, :, :]) ** 2).sum(axis=2)
        scores = [np.sort(np.delete(dists[i], i))[:k].sum() for i in range(n)]
        return [np.array(w, copy=True) for w in updates[int(np.argmin(scores))]]
    raise ValueError(f"Unknown aggregation rule: {rule}")
