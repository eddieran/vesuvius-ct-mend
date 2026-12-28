"""Additional review precaution for *unchanged* 2.1 geometry, independent of CT scores."""

import argparse
from pathlib import Path

import numpy as np

import fold_mend
import grid_mend as gm
import strain_mend


def assess(surface, mask):
    """One elastic cross-check from 2.2. No contrast adjustment or reclassification."""
    shrink = strain_mend.compression(surface, mask)
    if not np.isfinite(shrink):
        raise ValueError("Nonfinite compression")
    result = {"compression": shrink, "converged": None, "peak": None, "warn": False}
    if shrink > 0.01:
        cut = surface.copy()
        cut[mask] = -1
        seed = fold_mend.direction_prior(cut).astype("f")
        other, ok = strain_mend.relaxed(seed, mask)
        peak = float(np.linalg.norm((other - surface)[mask], axis=1).max())
        if not np.isfinite(peak):
            raise ValueError("Nonfinite elastic comparison")
        result.update(converged=ok, peak=peak, warn=not ok or peak > 10.0)
    return result


def export(src, volume, review, dest, ids):
    """Check each sealed proposal, then let the original composer reproduce it."""
    report = gm.verify(review)
    grid, _, stamp, *_ = gm.inspect(src, volume)
    if report["input"] != stamp:
        raise ValueError("Changed input")
    for i in ids:
        if not 1 <= i <= len(report["rows"]):
            raise ValueError("Bad review ID")
        row = report["rows"][i - 1]
        if row["id"] != i or not row["accepted"]:
            raise ValueError(f"Site {i} was refused")
        sl, mask = gm.mend.select(grid, row["at"])
        patch = grid[sl].copy()
        proposal = np.load(review / f"proposal-{i:03d}.npy", allow_pickle=False)
        if (
            proposal.shape != (int(mask.sum()), 3)
            or proposal.dtype != np.dtype("<f4")
            or gm.digest(proposal.tobytes()) != row["proposal_sha256"]
        ):
            raise ValueError("Changed coordinates")
        patch[mask] = proposal
        if assess(patch, mask)["warn"]:
            raise ValueError(f"Site {i} on elastic hold")
    if gm.verify(review) != report:
        raise ValueError("Changed review")
    return gm.compose(src, volume, review, dest, ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("src", "volume", "review", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--take", dest="ids", nargs="+", type=int, required=True)
    print(export(**vars(parser.parse_args())))
