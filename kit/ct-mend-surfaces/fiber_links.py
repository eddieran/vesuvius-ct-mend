"""Link every visible XY crossing to the corresponding line in the flat chart."""

from collections import Counter
from itertools import pairwise

import numpy as np

from fiber_surface import PITCH, RADIUS


def triangles(tags):
    height, width = tags.shape
    idx = np.arange(tags.size).reshape(height, width)
    a, b, c, d = (idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:])
    tri = np.concatenate(
        [np.stack(rows, axis=-1).reshape(-1, 3) for rows in ((a, b, c), (d, c, b))]
    )
    labels = tags.ravel()[tri]
    which = labels.max(axis=1)
    if np.any((labels != 0) & (labels != which[:, None])):
        raise ValueError("Different gaps touch in one triangle")
    xy = np.stack([idx.ravel() % width, idx.ravel() // width], axis=1) * PITCH
    return tri, which, xy


def boundaries(tags):
    tri, which, uv = triangles(tags)
    paths = {}
    for k in set(which) - {0}:
        counts = Counter(
            tuple(sorted([int(a), int(b)]))
            for t in tri[which == k]
            for a, b in zip(t, np.roll(t, -1), strict=True)
        )
        paths[str(k)] = [
            uv[list(edge)].ravel().tolist()
            for edge, count in counts.items()
            if count == 1
        ]
    return paths


def clip(a, b, size=2 * RADIUS + 1):
    """Clip a linked (x,y,u,v) segment in XY using a shared affine parameter."""
    delta = b - a
    start, stop = 0.0, 1.0
    for point, d in zip(a[:2], delta[:2], strict=True):
        if abs(d) < 1e-12:
            if point < 0 or point > size:
                return None
        else:
            low, high = sorted((-point / d, (size - point) / d))
            start = max(start, low)
            stop = min(stop, high)
    if start >= stop or np.max(np.abs(delta[:2])) < 1e-10:
        return None
    return np.concatenate([a + start * delta, a + stop * delta])


def lines(grid, tags, center, offset):
    tri, which, uv = triangles(tags)
    z = center[2] + offset
    pts = np.column_stack((grid.reshape(-1, 3), uv)).astype(float)
    pts[:, :2] -= np.array(center[:2], float) - RADIUS - 0.5
    signs = pts[:, 2][tri] - z
    use = (signs.min(1) <= 0) & (signs.max(1) >= 0)
    output = []
    for t, idx in zip(tri[use], which[use], strict=True):
        addresses = pts[t]
        hits = []
        for a, b in zip(addresses, np.roll(addresses, -1, axis=0), strict=True):
            if a[2] == z:
                hits.append(a)
            if (a[2] - z) * (b[2] - z) < 0:
                hits.append(a + (b - a) * ((z - a[2]) / (b[2] - a[2])))
        if len(hits) == 3:
            hits.append(hits[0])
        for a, b in pairwise(hits):
            result = clip(a[[0, 1, 3, 4]], b[[0, 1, 3, 4]])
            if result is not None:
                output.append([int(idx), *result.round(5).tolist()])
    return output
