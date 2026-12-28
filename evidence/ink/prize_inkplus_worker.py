"""Independent masked tiles. Load only one input chart variant per worker."""

import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

MODELS = ("mend", "vc", "plate", "mix", "median")
NATIVE = "9b008f5acadac6029f38d47f51ff5713fd9d7b14d55eccd91d8f35597fc43e68"


def axis():
    return np.float32(5) + (np.arange(128, dtype=np.float32) - 63.5) / 20


def interrupted():
    a = axis()
    k = (a + 0.5).astype(int)
    support = np.zeros((11, 11), bool)
    support[3:8, 3:8] = True
    broken = np.zeros((128, 128), bool)
    for i, j in np.ndindex(2, 2):
        broken |= support[np.ix_(a.astype(int) + i, a.astype(int) + j)]
    for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        broken |= support[np.ix_(k + i, k + j)]
    return broken


def check_binary(binary):
    """Only a caller with an independently trusted local build may pin a new digest."""
    from sources import sha

    expected = os.environ.get("CT_MEND_LOCAL_INPAINT_SHA256", NATIVE)
    if not re.fullmatch("[0-9a-f]{64}", expected) or sha(binary) != expected:
        raise ValueError(
            "Unknown native executable. Verify your local source and build before supplying its SHA-256."
        )
    return expected


def native(cuts, binary):
    check_binary(binary)
    frames = b"".join(
        struct.pack("<III", 9, 9, 0) + a.astype("<f4").tobytes() for a in cuts
    )
    stream = subprocess.check_output([binary], input=frames, timeout=180)
    n = cuts[0].nbytes + 4
    if len(stream) != n * len(cuts):
        raise ValueError("Unexpected native result size")
    out = []
    for j, a in enumerate(cuts):
        count = struct.unpack_from("<I", stream, j * n)[0]
        b = np.frombuffer(stream, dtype="<f4", count=a.size, offset=j * n + 4).reshape(
            a.shape
        )
        vis = a[..., 0] >= 0
        if count != 25 or not np.array_equal(a[vis], b[vis]) or (b < 0).any():
            raise ValueError("Incorrect native fill")
        out.append(b)
    return out


def raster(chart, data, lo):
    import archive_render as ar

    p, n = ar.linear_frame(chart, axis(), axis(), emulate=True)
    xyz = ar.fma32(n, ar.OFFSETS[6:23], p)[..., ::-1]
    return ar.sample32(data, xyz - lo.astype(np.float32))


def propose(chart, vc, data, lo):
    import ct_mend
    import sheet_repair

    cut = chart[1:-1, 1:-1].copy()
    mask = cut[..., 0] < 0
    if not (mask.sum() == 25 and (cut[2:7, 2:7] == -1).all()):
        raise ValueError("Invalid input mask")
    status = ct_mend.preflight(cut)
    if status["reason"]:
        raise ValueError(status)
    mend, info, _ = ct_mend.solve(cut, data, lo)
    plate = sheet_repair.thin_plate(cut)
    stack = {}
    vertices = {}
    broken = interrupted()
    for name, repaired in zip(
        MODELS[:-1], (mend, vc, plate, 0.9 * plate + 0.1 * mend), strict=True
    ):
        a = chart.copy()
        a[1:-1, 1:-1][mask] = repaired[mask]
        if (a < 0).any() or not np.isfinite(a).all():
            raise ValueError("Invalid prediction")
        vertices[name] = a[3:8, 3:8]
        stack[name] = raster(a, data, lo)
        if not np.array_equal(stack["mend"][:, ~broken], stack[name][:, ~broken]):
            raise ValueError("Changed noninterrupted ray")
    control = stack["mend"].copy()
    control[:, broken] = np.median(control[:, ~broken], axis=1)[:, None]
    stack["median"] = control
    return stack, vertices, bool(info["accepted"])


def predict(out, binary, control):
    import torch

    import ink
    import mend
    from sources import CACHE, CT, sha

    check_binary(binary)
    torch.set_num_threads(4)
    charts = np.load("charts.npy", allow_pickle=False)
    if charts.dtype != np.float32 or charts.shape[1:] != (11, 11, 3):
        raise ValueError("Unexpected chart shape")
    if control and (charts < 0).any():
        raise ValueError("Control requires complete charts")
    if not control:
        vc = native(charts[:, 1:-1, 1:-1], binary)
    state = ink.load_model(CACHE / "seed42.pth")
    out.mkdir()
    with torch.inference_mode():
        for i, chart in enumerate(charts):
            visible = chart.copy()
            visible[3:8, 3:8] = -1
            lo, hi = mend.bounds(visible)
            data = mend.read_ct(CACHE / CT, lo, hi)
            if control:
                stacks = {"intact": raster(chart, data, lo)}
                vertices = {}
                accepted = True
            else:
                stacks, vertices, accepted = propose(chart, vc[i], data, lo)
            scores = {}
            for name, stack in stacks.items():
                t = torch.from_numpy(ink.normalize(stack))[None, None]
                scores[name] = ink.forward(state, t)[0, 14:114, 14:114].numpy().copy()
            if not all(
                np.isfinite(a).all()
                and a.shape == (100, 100)
                and a.min() >= 0
                and a.max() <= 1
                for a in scores.values()
            ):
                raise ValueError("Invalid score map")
            np.savez(
                out / f"{i:03}.npz",
                **scores,
                accepted=accepted,
                **{"xyz_" + k: v for k, v in vertices.items()},
            )
            if i % 10 == 0:
                print(
                    "intact" if control else "masked",
                    i + 1,
                    "/",
                    len(charts),
                    flush=True,
                )
    (out / "versions.json").write_text(
        json.dumps(
            {
                "torch": torch.__version__,
                "numpy": np.__version__,
                "chart_sha": sha(Path("charts.npy")),
                "binary_sha": check_binary(binary),
                "threads": torch.get_num_threads(),
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    predict(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "control")
