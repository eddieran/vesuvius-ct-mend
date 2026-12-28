"""Write and freeze unscaled scores before the optional annotation audit."""
import json

import numpy as np
import torch

from ink import load_model, predict
from sources import CACHE, ROOT, ROI, SURFACE, digest_list, inputs, prepare, read_volume, sha

SCORE_NAMES = ("forward.npy", "reverse.npy")
PREDICT_FILES = ("inputs.sha256", "sources.py", "predict.py", "ink.py", "requirements.txt")


def run(out, online=False):
    seal = out / "predictions.sha256"
    if seal.exists():
        raise FileExistsError(f"Already sealed: {out}")
    prepare(inputs(), ROOT / "inputs.sha256", online)
    torch.set_num_threads(4)
    surface = read_volume(SURFACE, 0, (slice(None), *ROI))
    scores = predict(surface, load_model(CACHE / "seed42.pth"))
    for name, a in zip(SCORE_NAMES, scores, strict=True):
        np.save(out / name, a, allow_pickle=False)
    info = dict(torch=torch.__version__, numpy=np.__version__, device="cpu", threads=4,
                source_hashes={p: sha(ROOT / p) for p in PREDICT_FILES})
    (out / "inference.json").write_text(json.dumps(info, indent=2) + "\n")
    seal.write_text(digest_list(out, [*SCORE_NAMES, "inference.json"]))
    print(seal.read_text(), flush=True)
