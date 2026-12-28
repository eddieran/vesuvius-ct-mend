"""Offline by default. Rebuild the three w035 runs in a clean unpacked directory."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OLD, T2, CORRECTED = [OUT / ("ink-bridge-" + key) for key in ("139", "t2", "centered")]


def seal(folder):
    from repair_bench import manifest

    target = folder / "manifest.sha256"
    actual = manifest(folder)
    if target.exists() and target.read_text() != actual:
        raise ValueError("Changed sealed batch")
    if not target.exists():
        with target.open("x") as f:
            f.write(actual)


def execute(name, *args):
    subprocess.run(
        [sys.executable, "-B", str(ROOT / name), *args], cwd=ROOT, check=True
    )


def replay(online):
    from audit import verify_seal
    from sources import sha

    net = ["--online"] if online else []
    original = OUT / "pherc139-v1"
    for folder, script, flags in [
        (OLD, "ink_bridge_run.py", []),
        (T2, "ink_t2_run.py", ["--t2"]),
    ]:
        if not (folder / "reports/predictions.sha256").exists():
            execute(script, folder, *net)
        if folder == OLD:
            if not original.exists():
                from predict import run

                original.mkdir()
                run(original, online)
            verify_seal(original)
        if not (folder / "reports/control.sha256").exists():
            execute("ink_bridge_control.py", folder, *flags, *net)
        check = ["--verify"] if (folder / "reports/metrics.json").exists() else []
        execute("ink_bridge_score.py", folder, *flags, *net, *check)
        seal(folder)

    import ink_center_audit
    import ink_center_run
    from ink_bridge_control import check

    lock = check(T2, True)
    matched = lock == ink_center_run.LOCK
    print("Matches reference predictions:", matched, lock, flush=True)
    # The historical scripts keep their original locks. This process binds its
    # own verified run to both passes and explicitly distinguishes reruns.
    with (
        patch.object(ink_center_run, "LOCK", lock),
        patch.object(ink_center_audit, "LOCK", lock),
    ):
        if not (CORRECTED / "reports/predictions.sha256").exists():
            ink_center_run.run(T2, CORRECTED)
        ink_center_audit.run(CORRECTED, T2, (CORRECTED / "manifest.sha256").exists())

    comparison = {}
    for path in (OLD, T2, CORRECTED):
        measured = path / "reports/metrics.json"
        reference = ROOT / "evidence" / path.name / "metrics.json"
        comparison[path.name] = {
            "manifest": sha(path / "manifest.sha256"),
            "report": sha(measured),
            "report_exact": sha(measured) == sha(reference),
            "reference": sha(reference),
        }
    print(json.dumps(comparison, indent=2))
    result = {
        "matches_t2_predictions": matched,
        "t2_predictions": lock,
        "runs": comparison,
    }
    report = OUT / "comparison.json"
    if report.exists() and json.loads(report.read_text()) != result:
        raise ValueError("Conflicting comparison")
    if not report.exists():
        report.write_text(json.dumps(result, indent=2) + "\n")
    if not matched or not all(info["report_exact"] for info in comparison.values()):
        raise SystemExit(
            "Different run. Inspect outputs/comparison.json and per-site reports."
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--online", action="store_true", help="Fetch missing pinned inputs"
    )
    replay(cli.parse_args().online)
