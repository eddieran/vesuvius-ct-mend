"""CPU inference adapter for exactly one released ink_9um checkpoint.

Architecture and normalization references are pinned in docs/protocol.md.
No training framework, dynamic imports from the checkpoint, labels or OCR.
"""
import numpy as np
import torch
import torch.nn.functional as F

from sources import MODEL_SHA, sha


def load_model(path):
    if sha(path) != MODEL_SHA:
        raise ValueError("Unrecognized weights")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint["model"]


def forward(state, x):
    """BCZYX -> BYX scores. Read canonical weights once, ignoring alias keys."""
    def pair(name):
        return state[name + ".weight"], state.get(name + ".bias")

    def norm(x, name):
        return F.instance_norm(x, weight=state[name + ".weight"], bias=state[name + ".bias"])

    def conv_norm(x, name, stride=1):
        w, b = pair(name + ".conv")
        return norm(F.conv2d(x, w, b, stride, w.shape[-1] // 2), name + ".norm")

    for i in (0, 3):
        x = F.conv3d(x, *pair(f"depth_fusion.features.{i}"), padding=1)
        x = F.leaky_relu(norm(x, f"depth_fusion.features.{i + 1}"))
    attention = F.conv3d(x, *pair("depth_fusion.attention_logits")).softmax(dim=2)
    x = torch.cat(((x * attention).sum(dim=2), x.amax(dim=2)), dim=1)

    enc = "network.shared_encoder"
    x = F.leaky_relu(conv_norm(x, enc + ".stem.convs.0"))
    skips = []
    for stage, count in enumerate((1, 3, 4, 6, 6, 6)):
        for block in range(count):
            name = f"{enc}.stages.{stage}.blocks.{block}"
            down = stage > 0 and block == 0
            residual = F.avg_pool2d(x, 2) if down else x
            if down and stage < 5:  # final stage keeps 320 channels
                residual = conv_norm(residual, name + ".skip.1")
            x = F.leaky_relu(conv_norm(x, name + ".conv1", 2 if down else 1))
            x = F.leaky_relu(residual + conv_norm(x, name + ".conv2"))
        skips.append(x)

    dec = "network.shared_decoder"
    for i, skip in enumerate(reversed(skips[:-1])):
        x = F.conv_transpose2d(x, *pair(f"{dec}.transpconvs.{i}"), stride=2)
        x = torch.cat((x, skip), dim=1)
        x = F.leaky_relu(conv_norm(x, f"{dec}.stages.{i}.convs.0"))
    return F.conv2d(x, *pair("network.task_heads.ink")).sigmoid()[:, 0]


def normalize(patch):
    lo, hi = np.percentile(patch, (1, 99))
    clipped = np.clip(patch, lo, hi)
    centered = clipped - np.median(clipped)
    scale = 1.4826 * np.median(np.abs(centered))
    if scale < 1e-6:
        scale = np.std(patch)
    if scale < 1e-6:
        scale = (hi - lo) / 2
    return (centered / (scale if scale >= 1e-6 else 1)).astype(np.float32)


@torch.inference_mode()
def predict(volume, state):
    """Compare the same physical samples in both orders, with matched XY windows."""
    if volume.shape != (28, 1024, 1024) or volume.dtype != np.uint8:
        raise ValueError("Expected w035 ROI in ZYX order")
    scores = np.zeros((2, 1024, 1024), dtype=np.float32)
    weights = np.zeros(scores.shape[1:], dtype=np.float32)
    hann = torch.hann_window(128, periodic=False)
    window = torch.outer(hann, hann)
    window = (window / window.max()).clamp_min(.001).numpy()
    n = 0
    for y in range(0, 897, 64):
        for x in range(0, 897, 64):
            tile = np.s_[y:y+128, x:x+128]
            patch = volume[6:23, *tile]
            if not patch.any():
                continue
            a = normalize(patch)
            batch = torch.from_numpy(np.stack((a, a[::-1]))).unsqueeze(1)
            scores[:, *tile] += forward(state, batch).numpy() * window
            weights[tile] += window
            n += 1
        print(f"Inferred {n} paired patches through row {y + 128}", flush=True)
    if np.any(weights <= 0) or not np.isfinite(scores).all():
        raise ValueError("Uncovered pixels or non-finite scores")
    return scores / weights
