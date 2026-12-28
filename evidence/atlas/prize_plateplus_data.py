"""Fetch five additional evaluation families. Preserve the earlier caches."""

import shutil
from pathlib import Path

import prize_transfer as t

ROOT = Path(__file__).resolve().parent / "outputs/qa/plateplus01"
BATCH = {0: ["0009B"], 5: ["0306B"], 7: ["0800"], 10: ["0814"], 12: ["0841"]}


def main():
    import prize_source

    ROOT.mkdir(exist_ok=True, parents=True)
    for k in ["catalog.json", "idx", "shards.json"]:
        src = t.FIRST / k
        dst = ROOT / k
        if not dst.exists():
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copyfile(src, dst)
    prize_source.ROOT = t.FIRST = t.ROOT = ROOT
    t.BATCH = BATCH
    t.inputs()


if __name__ == "__main__":
    main()
