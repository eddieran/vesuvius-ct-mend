"""Replay in a fresh copy of kit/ct-mend-surfaces/ct-mend-ink-evidence."""

import argparse
import json
from pathlib import Path


def replay(online):
    import gapfill_reference
    import ink
    import ink_bridge_run
    import numpy as np
    import torch
    from ink_bridge_control import retrieve
    from prize_ink import check, evaluate
    from prize_ink_run import WORK, run
    from prize_ink_worker import score
    from sources import CACHE, ROOT, prepare, sha, supervision

    if WORK.exists():
        raise FileExistsError("Preserve earlier outputs and use a fresh working copy")
    reference = json.loads((ROOT / "docs/prize/ink.json").read_bytes())
    check(reference)
    ink_bridge_run.registered(online)
    gapfill_reference.sources(online)
    run()
    # Only after the isolated worker exits and its predictions have been sealed.
    torch.set_num_threads(4)
    intact, empty = score(retrieve(False, online), ink.load_model(CACHE / "seed42.pth"))
    if empty:
        raise ValueError("Missing support in the intact stack")
    control = WORK / "intact.npy"
    np.save(control, intact, allow_pickle=False)
    prepare(supervision(), ROOT / "audit.sha256", online)
    measured = evaluate(control)
    check(measured)
    (WORK / "replay.json").write_text(json.dumps(measured, allow_nan=False)+"\n")
    same = measured == reference
    print("Intact control SHA-256", sha(control))
    print("Identical per-site counts", measured["sites"] == reference["sites"])
    print("Identical full record", same)
    if not same:
        raise SystemExit("Different run. Inspect outputs/qa/prize-ink01/replay.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online", action="store_true",
                   help="Download missing checksummed public inputs")
    replay(p.parse_args().online)
