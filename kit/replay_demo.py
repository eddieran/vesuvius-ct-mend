"""Run one public-input demonstration. Use prepare_demo.py for downloads."""

import argparse
import hashlib
import io
import json
import platform
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import prepare_demo

KIT = ROOT / "ct-mend-surfaces"
GRID = KIT / "ct-mend-grid"
PIN = "2c68ebac1ca528afe507e8bfc8f096c2e523891f928dc38211e9749fee3f74a0"
PLAN = "2f88e4621cad8e7b3d5dacd97e5df583bfda5dd04bd5aa5acd1b8410793a14c0"
PLATFORMS = {
    ("Darwin", "arm64"): "mac-arm64",
    ("Linux", "aarch64"): "linux-arm64",
    ("Linux", "x86_64"): "linux-amd64",
}


def checked_json(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Changed reference " + path.name)
    return json.loads(raw)


def plan_for(record, plan, key):
    """Choose all five recorded signatures together, before computing any candidates."""
    if key not in PLATFORMS.values():
        raise ValueError("Unverified paired runtime. Try the tiny demonstration.")
    reference = record["platforms"]["mac-arm64"]["sites"]
    sigs = record["platforms"][key]["sites"]
    names = [f"{s['name']}-{job['id']:02d}" for s in plan for job in s["sites"]]
    if len(names) != 5 or set(names) != set(sigs) or set(sigs) != set(reference):
        raise ValueError("Unexpected case list")
    for spec in plan:
        for job in spec["sites"]:
            name = f"{spec['name']}-{job['id']:02d}"
            variant = sigs[name]
            if (
                job["gf_sha256"] != reference[name]["sha256"]
                or job["nodes"] != variant["n"]
                or not 0 <= variant["max_vox"] <= 0.005
            ):
                raise ValueError("Unexpected registration " + name)
            job["gf_sha256"] = variant["sha256"]
    return plan


def paired(dest):
    import surface_demo as demo

    key = PLATFORMS.get((platform.system(), platform.machine().lower()))
    spec = plan_for(
        checked_json(ROOT / "coordinates.json", PIN),
        checked_json(demo.DOC / "replay.json", PLAN),
        key,
    )
    print("Fixed five-hole reference", key)
    template = (demo.HERE / "entry/compare-surfaces.html").read_text()
    demo.require(template.count("@@DATA@@") == 1, "Template")
    ref = demo.gf.sources(False)
    modules = [demo.gf._module(k, ref) for k in ("geometry", "volume")]
    dest.mkdir()
    # panel performs the original exact checks of both methods, alerts and CT inputs.
    data = [
        demo.panel(w, dest / f"{i:02}", modules, False) for i, w in enumerate(spec, 1)
    ]
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    (dest / "index.html").write_text(template.replace("@@DATA@@", payload))
    (dest / "runtime.json").write_text(
        json.dumps({"profile": key, "reference_sha256": PIN}, indent=2) + "\n"
    )


def run(group, out):
    out = out.resolve() if not out.is_symlink() else out
    if out.exists() or out.is_symlink() or out.is_relative_to(ROOT):
        raise ValueError("Choose a fresh output directory outside the unpacked kit")
    inventory = prepare_demo.prepare(KIT, group)
    if not inventory["ready"]:
        raise ValueError(f"Missing or damaged inputs. Check prepare_demo.py {group}")
    sys.path[:0] = [str(KIT), str(GRID)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".trial-") as tmp:
        stage = Path(tmp) / "case"
        view = Path("index.html")
        log = io.StringIO()
        with redirect_stdout(log):
            if group == "tiny":
                import registered_demo

                registered_demo.demo(stage)
                view = Path("inspect/index.html")
            elif group == "elastic":
                import spring_demo

                spring_demo.demo(stage)
            else:
                paired(stage)
        if not (stage / view).is_file() or out.is_symlink() or out.exists():
            raise ValueError("Incomplete demo or busy destination")
        stage.rename(out)
    print(log.getvalue().replace(str(stage), str(out)), end="")
    print("Final gallery", out / view)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("group", choices=("tiny", "elastic", "paired"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    try:
        run(**vars(args))
    except (OSError, ValueError, RuntimeError) as e:
        parser.error(str(e))
