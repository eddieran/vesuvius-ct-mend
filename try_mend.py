"""Replay the PHerc. 814 review example without changing an existing result."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CACHE = Path("kit/ct-mend-surfaces/ct-mend-grid/outputs/cache/PHerc0814")
MESH = CACHE / "segments/20250926165636-auto_trace_20250926165636789/mesh/20250926165636-on-20250804134230-9.362um.tifxyz"
VOLUME = CACHE / "volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr"


def run(*args, expected=0):
    result = subprocess.run([sys.executable, "-I", "-B", *args], cwd=ROOT,
                            text=True, capture_output=True)
    if result.returncode != expected:
        raise RuntimeError(f"{args[0]} exited {result.returncode}\n"
                           + (result.stdout + result.stderr)[-1800:])
    return (result.stdout or result.stderr).strip()


def validate(status, created):
    if created or status.get("ok") is not False or len(status.get("sections", [])) != 1:
        raise ValueError("The demonstration did not withhold the single patch")
    row = status["sections"][0]
    if (row.get("id") != 1 or row.get("gapfill") != "pass"
            or row.get("blocked_by") != ["directional", "xy"]
            or row.get("planes") != 144 or row.get("above_limit_z") != [3157, 3158, 3159]
            or row.get("focus_xyz") != [4317, 2985, 3159]
            or not math.isclose(row.get("max_xy", -1), 23.54102, abs_tol=0.001)):
        raise ValueError("The review signals differ from the PHerc. 814 example")
    return row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--online", action="store_true", help="Allow fetching public example inputs")
    args = cli.parse_args()
    parent = ROOT / "outputs"
    parent.mkdir(exist_ok=True)
    trial = Path(tempfile.mkdtemp(prefix="trial-", dir=parent))
    viewer, handoff = trial / "inspect-25", trial / "withheld"
    print("PHerc. 814, gap 25 •", trial.relative_to(ROOT), flush=True)
    run("sections/prize_natural.py", viewer, "--demo", *(["--online"] if args.online else []))
    print(run("sections/test_prize_natural.py", "--atlas", viewer))
    result = json.loads(run("vcsection.py", MESH, VOLUME, viewer / "review-814", handoff,
                            "--take", "1", "--volume-id", "20250804134230", expected=1))
    row = validate(result, handoff.exists() or handoff.is_symlink())
    if not (viewer / "index.html").is_file():
        raise ValueError("The review page is missing")
    (trial / "decision.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Expected stop confirmed. No export. Peak difference {row['max_xy']:.2f} voxels.")
    print("Inspect Z 3157–3159 near X 4317, Y 2985. These checks cannot identify the correct sheet.")
    print((viewer / "index.html").as_uri() + "#814-25")


if __name__ == "__main__":
    main()
