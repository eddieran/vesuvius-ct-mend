"""One native PHerc.139 window and its nine-window context control."""

import numpy as np


def _window():
    import torch

    hann = torch.hann_window(128, periodic=False, dtype=torch.float32)
    weights = torch.outer(hann, hann)
    return (weights / weights.max()).clamp_min(0.001).numpy()


def predict(stack, state):
    """Return unmodified center scores and the same crop after 64-pixel overlap."""
    if stack.shape != (28, 256, 256) or stack.dtype != np.uint8:
        raise ValueError("Expected a 28x256x256 uint8 ZYX stack")

    from roundtrip import patch_score

    window = _window()
    scores = np.zeros((256, 256), dtype=np.float32)
    weights = np.zeros_like(scores)
    # Use a separate single forward pass per patch, in ink.predict accumulation order.
    # patch_score normalizes just the local 17 native slices, including for blank tiles.
    for y in (0, 64, 128):
        for x in (0, 64, 128):
            tile = np.s_[y : y + 128, x : x + 128]
            value = patch_score(state, stack[:, *tile])
            if (
                value.shape != (128, 128)
                or value.dtype != np.float32
                or not np.isfinite(value).all()
                or value.min() < 0
                or value.max() > 1
            ):
                raise ValueError("Invalid patch scores")
            if x == y == 64:
                center = value.copy()
            scores[tile] += value * window
            weights[tile] += window
    core = np.s_[64:192, 64:192]
    return center, scores[core] / weights[core]
