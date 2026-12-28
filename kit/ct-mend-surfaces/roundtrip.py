import numpy as np
import torch
from ink import forward, normalize


def patch_score(state, stack):
    if stack.shape != (28, 128, 128) or stack.dtype != np.uint8:
        raise ValueError("Expected one native depth stack")
    patch = torch.from_numpy(normalize(stack[6:23]))[None, None]
    with torch.inference_mode():
        scores = forward(state, patch)[0].numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite response")
    return scores
