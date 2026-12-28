"""Post-hoc pixel agreement only. No transcriptions or IR photos."""
import json

import numpy as np
import zarr

from sources import ANNOTATIONS, CACHE, ROI, ROOT, digest_list, prepare, sha, supervision


def verify_seal(out):
    names = ("forward.npy", "reverse.npy", "inference.json")
    if digest_list(out, names) != (out / "predictions.sha256").read_text():
        raise ValueError("Predictions changed after inference")
    frozen = json.loads((out / "inference.json").read_text())["source_hashes"]
    for path in ("inputs.sha256", "ink.py", "predict.py", "sources.py", "requirements.txt"):
        if sha(ROOT / path) != frozen[path]:
            raise ValueError(f"{path} changed since inference. Use a new run.")


def agreement(scores, ink, mask):
    if scores.shape != ink.shape or ink.shape != mask.shape:
        raise ValueError("Annotation grid mismatch")
    truth = ink[mask]
    pred = scores[mask] >= .5
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    tn = int(np.sum(~pred & ~truth))

    def ratio(a, b):
        return a / b if b else None

    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f05=ratio(5 * tp, 5 * tp + 4 * fp + fn))


def audit(out, online=False):
    verify_seal(out)
    prepare(supervision(), ROOT / "audit.sha256", online)

    def binary(key):
        a = zarr.open_array(CACHE / ANNOTATIONS / f"{key}.zarr/0", mode="r")
        data = a[ROI]
        if a.shape != (5820, 5240) or not np.isin(data, [0, 255]).all():
            raise ValueError(f"Unexpected annotation format: {key}")
        return data == 255

    mask = binary("supervision")
    ink = binary("inklabels")
    result = dict(source=ANNOTATIONS, threshold=.5, supervised=int(mask.sum()),
                  positive=int((mask & ink).sum()), excluded=int((~mask).sum()),
                  ink_outside_supervision=int((ink & ~mask).sum()))
    for name in ("forward", "reverse"):
        scores = np.load(out / f"{name}.npy", allow_pickle=False)
        result[name] = agreement(scores, ink, mask)
    return result
