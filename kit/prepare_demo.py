"""Verify frozen demonstration inputs. Only --from-cache or --fetch adds files."""

import argparse
import hashlib
import http.client
import json
import os
import re
import stat
import tempfile
from pathlib import Path

# A reviewer can invoke ../prepare_demo.py from ct-mend-surfaces/. Normalize
# the launcher only. Manifest names and cache arguments stay subject to safe().
ROOT = Path(os.path.abspath(__file__)).parent / "ct-mend-surfaces"
GRID = "ct-mend-grid/"
BUCKET = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
REV = "be7ac6cc0cbceb7043df73731e21bee76b9fc764"
REF = "refs/tifxyz-gapfill-" + REV + "/"
REFERENCE = {
    "LICENSE": "f54b8ee4676a2499f20458a44ba7eff69b8c9b9607320a4d223b60d62615f376",
    "geometry.py": "9af0f02e7acf5cc5283530f5cf9988c45b30f4c5187c3d85b6986aee8bbfc953",
    "volume.py": "7536cec58b2a993cb8912fabc03231b779107244d0926883fbc85d7ce1c45d69",
}
# Pins independent of the extracted manifests. Do not import or run a solver.
TINY = GRID + "docs/registered/demo"
ELASTIC = "docs/profiles/demo"
GROUPS = {"all": ("tiny", "paired"), "bundle": ("tiny", "paired", "elastic")}
LOCKS = {
    "tiny": [
        (
            TINY + ".sha256",
            46,
            "85bda48661fb80b92f0e7a354e854a4f1e2fc69c575a5983cbaf850daf2d75d4",
        )
    ],
    "elastic": [
        (
            ELASTIC + ".sha256",
            78,
            "43d551e33a2e5086c748d5969990c0c0066e22e3bfb6a17edb6a2970d08af77c",
        )
    ],
    "paired": [
        (
            "docs/fiber/814.sha256",
            123,
            "e0c6ce7e2e49d34e571d582e9634a1f1e4dd002a66f73a834d2fb80b2e0db1f9",
        ),
        (
            "docs/fiber/1447.sha256",
            125,
            "81cfba794c65fbcebbabf4c4a91ef5c00b47560268e7ad77c9c609866a90b35c",
        ),
    ],
}
PLANS = {
    "tiny": [
        (
            TINY + ".json",
            "1c99384734af61785e242e8b9dce99b5af0a94517919579fc560cd0452c48f18",
        )
    ],
    "elastic": [
        (
            ELASTIC + ".json",
            "466a8893ab75b79567dcbd303d741b5cf54b5194545e9f3133eb249ebca14bed",
        )
    ],
    "paired": [
        (
            "docs/fiber/replay.json",
            "2f88e4621cad8e7b3d5dacd97e5df583bfda5dd04bd5aa5acd1b8410793a14c0",
        ),
        (
            GRID + "gapfill_reference.py",
            "07c233b3b57861c4e1751be0951c5add76b1f5af8b44b933b093468cea5c658c",
        ),
    ],
}


def safe(path):
    """Check existing components, including broken links, before using a path."""
    if ".." in path.parts:
        raise ValueError("Parent traversal is not permitted")
    path = path.absolute()
    for part in (*reversed(path.parents), path):
        try:
            mode = part.lstat().st_mode
        except FileNotFoundError:
            break
        if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError(f"Unsafe path component: {part.name}")
    return path


def pinned(root, key, digest):
    data = safe(root / key).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Changed package input: " + key)
    return data


def inventory(root, group):
    for key, digest in PLANS[group]:
        pinned(root, key, digest)
    result = {}
    for key, count, digest in LOCKS[group]:
        lines = pinned(root, key, digest).decode("ascii").splitlines()
        if len(lines) != count:
            raise ValueError("Wrong manifest length")
        for line in lines:
            match = re.fullmatch(
                r"([a-f0-9]{64})  (PHerc(?:0814|1447)/[A-Za-z0-9._/-]+)", line
            )
            if not match or any(s in ("", ".", "..") for s in match[2].split("/")):
                raise ValueError("Invalid manifest entry")
            name = "cache/" + match[2]
            if name in result:
                raise ValueError("Duplicate key")
            result[name] = match[1]
    if group == "paired":
        result.update({REF + name: value for name, value in REFERENCE.items()})
    return result


def limit(key):
    return 32768 if key.startswith(REF) else 2**21


def status(path, key, digest):
    path = safe(path)
    if not path.exists():
        return "missing"
    if not path.is_file() or path.stat().st_size > limit(key):
        return "damaged"
    with path.open("rb") as stream:
        valid = hashlib.file_digest(stream, "sha256").hexdigest() == digest
    return "verified" if valid else "damaged"


def download(key):
    if key.startswith(REF):
        host = "raw.githubusercontent.com"
        path = f"/ARaggedyHeart/tifxyz-gapfill/{REV}/" + key[len(REF) :]
    else:
        host, path = BUCKET, "/" + key.removeprefix("cache/")
    conn = http.client.HTTPSConnection(host, timeout=60)
    try:
        conn.request("GET", path)
        with conn.getresponse() as response:
            if response.status != 200:
                raise OSError(f"HTTP {response.status}")
            return response.read(limit(key) + 1)
    finally:
        conn.close()


def install(dest, key, digest, data):
    if len(data) > limit(key) or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unexpected input bytes: " + key)
    safe(dest).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.close()
            if status(name, key, digest) != "verified":
                raise OSError("Temporary file verification failed")
            # Atomic create-if-absent. A concurrent writer always keeps its file.
            os.link(name, safe(dest))
        finally:
            name.unlink(missing_ok=True)


def prepare(root, selection="all", from_cache=None, fetch=False):
    groups = GROUPS.get(selection, (selection,))
    dest = safe(root / GRID / "outputs")
    if from_cache is not None:
        from_cache = safe(from_cache)
        if not from_cache.is_dir() or not any(
            safe(from_cache / k).is_dir() for k in ("cache", "refs")
        ):
            raise ValueError(
                "--from-cache expects the outputs directory containing cache/ or refs/"
            )
    plans = {g: inventory(root, g) for g in groups}
    wanted = {}
    for plan in plans.values():
        for key, digest in plan.items():
            if wanted.setdefault(key, digest) != digest:
                raise ValueError("Conflicting hashes")
            safe(dest / key)
            if from_cache is not None:
                safe(from_cache / key)
    states = {}
    copied = fetched = 0
    issues = []
    for key, digest in wanted.items():
        path = dest / key
        state = status(path, key, digest)
        reason = None
        if state == "missing":
            try:
                if from_cache is not None:
                    source = from_cache / key
                    available = status(source, key, digest)
                    if available == "verified":
                        install(path, key, digest, source.read_bytes())
                        copied += 1
                    elif available == "damaged":
                        reason = "source checksum or size mismatch"
                if fetch and not path.exists():
                    install(path, key, digest, download(key))
                    fetched += 1
            except (OSError, http.client.HTTPException, ValueError) as exc:
                reason = str(exc)
            state = status(path, key, digest)
        states[key] = state
        if state != "verified":
            issues.append(
                {"key": key, "sha256": digest, "state": state, "reason": reason}
            )

    def counts(keys):
        return {
            "total": len(keys),
            **{
                s: sum(states[k] == s for k in keys)
                for s in ("verified", "missing", "damaged")
            },
        }

    return {
        "ready": not issues,
        "groups": {g: counts(plan) for g, plan in plans.items()},
        "unique": counts(wanted),
        "copied": copied,
        "fetched": fetched,
        "issues": issues,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument(
        "group",
        choices=(*LOCKS, *GROUPS),
        nargs="?",
        default="all",
        help="all (default) covers tiny + paired. bundle also includes elastic.",
    )
    cli.add_argument(
        "--from-cache",
        type=Path,
        help="Copy verified missing inputs from an outputs/ directory",
    )
    cli.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch remaining absent files over anonymous HTTPS",
    )
    args = cli.parse_args()
    try:
        result = prepare(ROOT, args.group, args.from_cache, args.fetch)
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
