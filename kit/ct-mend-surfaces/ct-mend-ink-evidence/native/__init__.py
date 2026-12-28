"""Run pinned VC3D surface repair solvers in one isolated Linux process per batch."""
import os
import struct
import subprocess

import numpy as np

IMAGE = "vesuvius-local/inpaint:9adb258-2182494"
METHODS = {"upstream": (0, 1), "koiter": (1, 1), "linear": (2, 1),
           "koiter_scaled": (1, 10), "linear_scaled": (2, 10)}
RUN = ("run", "--rm", "--pull=never", "--network=none", "--read-only",
       "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=128")


def local_docker():
    """Pin the runtime to a local Docker socket before sending any mesh data."""
    host = os.environ.get("DOCKER_HOST")
    if not host or os.environ.get("DOCKER_CONTEXT"):
        host = subprocess.check_output(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
            text=True, timeout=15,
        ).strip()
    if not host.startswith(("unix:///", "npipe:////./pipe/")):
        raise ValueError("Native comparisons require a local Docker socket")
    return ["docker", "--host", host]


def binary_sha256():
    """Hash the executable inside the local image. Never pull an image at runtime."""
    cmd = [*local_docker(), *RUN, "--entrypoint=/usr/bin/sha256sum", IMAGE, "/usr/local/bin/inpaint"]
    return subprocess.check_output(cmd, timeout=60, text=True).split()[0]


def _missing(grid):
    return (grid[..., 0] == -1) | ~np.isfinite(grid).all(axis=2)


def _encode(grid, divisor):
    data = np.array(grid, dtype="<f4", order="C", copy=True)
    if data.ndim != 3 or data.shape[-1] != 3 or not all(0 < n <= 1024 for n in data.shape[:2]):
        raise ValueError("Expected H x W x 3 XYZ grid up to 1024²")
    if divisor != 1:
        valid = ~_missing(data)
        if (data[valid] < 0).any():
            raise ValueError("Scaling requires nonnegative fixed coordinates")
        data[valid] /= divisor
    return data


def inpaint_batch(grids, methods=("upstream", "koiter", "koiter_scaled")):
    """Return {method: [XYZ grid, ...]}. Unfilled holes retain the input sentinel.

    _scaled methods divide observed XYZ by 10 before repair and restore repaired
    XYZ afterwards. This adapts a 20-voxel grid to the PR's 2-voxel input scale.
    """
    grids = list(grids)
    methods = tuple(methods)
    if not grids or not methods or len(set(methods)) != len(methods):
        raise ValueError("Supply grids and non-repeated methods")
    frames = bytearray()
    for grid in grids:
        for key in methods:
            mode, divisor = METHODS[key]
            data = _encode(grid, divisor)
            frames.extend(struct.pack("<III", *data.shape[:2], mode))
            frames.extend(data.tobytes())

    stream = subprocess.check_output([*local_docker(), *RUN, "-i", IMAGE], input=frames, timeout=900)
    offset = 0
    output = {key: [] for key in methods}
    for grid in grids:
        initial = _encode(grid, 1)
        for key in methods:
            _, divisor = METHODS[key]
            data = _encode(initial, divisor)
            n, = struct.unpack_from("<I", stream, offset)
            offset += 4
            result = np.frombuffer(stream, "<f4", data.size, offset).reshape(data.shape)
            offset += data.nbytes
            unknown = _missing(data)
            repaired = unknown & ~_missing(result)
            if n != int(repaired.sum()) or not np.array_equal(data[~unknown], result[~unknown]):
                raise ValueError("Native repair changed fixed points or returned an invalid count")
            original_units = initial.copy()
            original_units[repaired] = result[repaired] * divisor
            output[key].append(original_units)
    if offset != len(stream):
        raise ValueError("Unexpected native output length")
    return output
