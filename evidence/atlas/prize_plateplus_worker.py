"""Apply fixed residuals inside the masked-input job. No reference coordinates."""

import json
from pathlib import Path

import numpy as np

from prize_plateplus import design, improve


def main():
    params = json.loads(Path("correction.json").read_text())
    out = []
    for i, job in enumerate(json.loads(Path("jobs.json").read_text())):
        cut = np.load(job["mask"], allow_pickle=False)
        proposals = json.loads(Path(f"pred/{i:04}.json").read_text())["xyz"]
        tile = np.memmap(job["tile"], mode="r", dtype="u1", shape=(128,) * 3)
        x = design(cut, proposals, tile, job["origin"])
        out.append(
            {
                k: improve(proposals["plate"], x, params[k]).tolist()
                for k in ["plus", "geom"]
            }
        )
    result = json.dumps(out, allow_nan=False, sort_keys=True).encode()
    p = Path("plus.json")
    if not p.exists():
        with p.open("xb") as stream:
            stream.write(result)
    elif p.read_bytes() != result:
        raise ValueError("replay mismatch")


if __name__ == "__main__":
    main()
