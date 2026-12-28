"""Supplementary direction checks on already frozen predictions. No reference data."""

import json
import sys
from pathlib import Path

import numpy as np

from prize_sites import ROOT, digest, safe


def gate():
    base = Path(__file__).resolve().parent
    sys.path.insert(
        0,
        str(
            base.parent / "risk"
            if (base.parent / "risk/prize_risk.py").exists()
            else base
        ),
    )
    import prize_risk

    h = digest(prize_risk.__file__)
    if h != "56b1f6a42b5c722b50977038660aa4c673e3df2f3c046d114a53c771c157e69d":
        raise ValueError("new risk implementation")
    directory = ROOT / "job"
    out = []
    for i, j in enumerate(json.loads((directory / "jobs.json").read_text())):
        path = directory / f"pred/{i:04}.json"
        xyz = json.loads(path.read_text())["xyz"]
        cut = np.load(directory / j["mask"], allow_pickle=False)
        m = cut[..., 0] < 0
        cut = cut.astype(float)
        cut[~m] *= 10
        info = {
            "input": digest(path),
            "mask": digest(directory / j["mask"]),
            "hold": True,
        }
        if "mend" in xyz:
            r = (int(m.sum() ** 0.5) - 1) // 2
            x, _ = prize_risk.directional(
                cut[4 - r : 9 + r, 4 - r : 9 + r], np.array(xyz["mend"]) * 10
            )
            info.update(hold=bool(x["hold"]), peak=x["peak"])
        out.append(info)
    if len(out) != 600:
        raise ValueError("incomplete")
    safe(ROOT / "gate.json", dict(solver=h, gate=digest(__file__), rows=out))
    print("Direction flags locked", digest(ROOT / "gate.json"))


if __name__ == "__main__":
    gate()
