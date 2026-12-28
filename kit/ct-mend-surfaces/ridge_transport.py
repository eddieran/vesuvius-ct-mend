"""Continue visible fold directions through holes in a nominal 20-unit XYZ chart.

Extend an unsigned tensor of normal curvature from observed three-by-three
stencils. The tensor defines an anisotropic bending energy on the unknowns.
Relax that estimate against the first two moments of observed mesh edge lengths,
including diagonals for shear. All boundary coordinates stay fixed.

The continuity assumption can fail for folds that turn or end within the gap.
This geometry-only proposal has no CT evidence or export decision of its own.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

_EDGES = ((0, 1), (1, 0), (1, 1), (1, -1))


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _bending(ids, width, count):
    """Stack material xx, xy, yy stencils, with a centered mixed derivative."""
    offsets = np.array(
        [
            [-1, 0, 1, 0],
            [-width - 1, -width + 1, width - 1, width + 1],
            [-width, 0, width, 0],
        ]
    )
    coefficients = np.array([[1, -2, 1, 0], [0.25, -0.25, -0.25, 0.25], [1, -2, 1, 0]])
    cols = (ids[None, :, None] + offsets[:, None, :]).ravel()
    vals = np.repeat(coefficients, len(ids), axis=0).ravel()
    op = sparse.csr_matrix(
        (vals, cols, np.arange(0, len(vals) + 1, 4)), shape=(3 * len(ids), count)
    )
    op.eliminate_zeros()
    return op


def _extend(measured, observed):
    """Screened diffusion on complete stencils, harmonic extension in the gap."""
    ids = np.arange(observed.size).reshape(observed.shape)
    pairs = np.vstack(
        [np.c_[a[:, :-1].ravel(), a[:, 1:].ravel()] for a in (ids, ids.T)]
    )
    graph = sparse.csr_matrix(
        (np.ones(len(pairs)), pairs.T), shape=(ids.size, ids.size)
    )
    graph += graph.T
    keep = observed.ravel().astype(float)
    system = sparse.diags(np.asarray(graph.sum(axis=1)).ravel() + keep) - graph
    return spsolve(system.tocsc(), measured * keep[:, None])


def _material(xyz, mask, centers, derivative):
    """Infer the unsigned bend axis and the first two moments of each edge length."""
    width = mask.shape[1]
    observed = ~np.lib.stride_tricks.sliding_window_view(mask, (3, 3)).any(
        axis=(-2, -1)
    )
    u = xyz[centers + 1] - xyz[centers - 1]
    v = xyz[centers + width] - xyz[centers - width]
    normal = np.cross(u, v)
    normal /= np.maximum(_norm(normal)[:, None], 1e-12)
    hessian = (derivative @ xyz).reshape(3, len(centers), 3)
    xx, xy, yy = np.einsum("ijk,jk->ij", hessian, normal)
    # B^2 is invariant to normal sign. Dividing by the Frobenius norm limits
    # the influence of a single sharp turn without averaging opposite signs.
    tensor = np.c_[xx * xx + xy * xy, xy * (xx + yy), yy * yy + xy * xy]
    tensor /= np.sqrt(1 + tensor[:, 0] + tensor[:, 2])[:, None]
    steps = np.array([dr * width + dc for dr, dc in _EDGES])
    forward = _norm(xyz[centers[:, None] + steps] - xyz[centers, None])
    backward = _norm(xyz[centers[:, None] - steps] - xyz[centers, None])
    lengths = (forward + backward) / 2
    second = (forward**2 + backward**2) / 2
    fields = _extend(np.c_[tensor, lengths, second], observed)
    return fields[:, :3], fields[:, 3:7], fields[:, 7:]


def _plate(xyz, mask, derivative, tensor):
    """Minimize tr(T H T H) per XYZ channel, favoring continuation along folds."""
    a, b, c = tensor.T
    # Invert the normalized bend tensor with a one-unit isotropic noise floor.
    # Normalize determinant to prevent an overall stiffness bias.
    xx, xy, yy = 1 + c, -b, 1 + a
    det = xx * yy - xy**2

    def diag(values):
        return sparse.diags(values / det)

    weights = sparse.bmat(
        [
            [diag(xx**2), diag(2 * xx * xy), diag(xy**2)],
            [diag(2 * xx * xy), diag(2 * (xx * yy + xy**2)), diag(2 * xy * yy)],
            [diag(xy**2), diag(2 * xy * yy), diag(yy**2)],
        ],
        format="csr",
    )
    cols = derivative[:, mask.ravel()]
    left = cols.T @ weights
    stiffness = (left @ cols).tocsc()
    start = spsolve(stiffness, -left @ (derivative @ xyz))
    return start, stiffness


def _edges(xyz, mask, centers, mean, second):
    """Prefer local pitch where measured lengths agree. Diagonals get 1/4 stiffness."""
    ids = np.arange(len(centers)).reshape(mask.shape[0] - 2, mask.shape[1] - 2)
    pairs, rest, weights = [], [], []
    for k, (dr, dc) in enumerate(_EDGES):
        first = ids[: ids.shape[0] - dr, max(0, -dc) : ids.shape[1] - max(0, dc)]
        i = first.ravel()
        j = i + dr * ids.shape[1] + dc
        keep = mask.ravel()[centers[i]] | mask.ravel()[centers[j]]
        i, j = i[keep], j[keep]
        pairs.append(np.c_[centers[i], centers[j]])
        length = (mean[i, k] + mean[j, k]) / 2
        rest.append(length)
        variance = np.maximum((second[i, k] + second[j, k]) / 2 - length**2, 0)
        weights.append((12.0 if k < 2 else 3.0) / (1 + variance))
    edges = np.vstack(pairs)
    op = sparse.csr_matrix(
        (
            np.tile([-1.0, 1.0], len(edges)),
            edges.ravel(),
            np.arange(0, edges.size + 1, 2),
        ),
        shape=(len(edges), mask.size),
    )
    return op[:, mask.ravel()], op @ xyz, np.concatenate(rest), np.concatenate(weights)


def _relax(start, stiffness, edges):
    """Damped Gauss-Newton updates for local rest lengths and shear."""
    op, fixed, target, weight = edges
    reg = sparse.kron(stiffness, sparse.eye(3), format="csr")
    points = start.copy()

    def energy(x):
        step = (x - start).ravel()
        diff = _norm(op @ x + fixed) - target
        return step @ (reg @ step) + weight @ (diff**2)

    for _ in range(6):
        vec = op @ points + fixed
        length = np.maximum(_norm(vec), 1e-12)
        tangent = vec / length[:, None]
        # Assemble one block per coordinate, then interleave to match XYZ vectors.
        jac = sparse.hstack(
            [op.multiply(tangent[:, i, None]) for i in range(3)], format="csr"
        )
        jac = jac[:, np.arange(3 * len(points)).reshape(3, -1).T.ravel()]
        lhs = jac.T.multiply(weight)
        grad = reg @ (points - start).ravel() + lhs @ (length - target)
        step = spsolve((reg + lhs @ jac).tocsc(), -grad).reshape(-1, 3)
        before = energy(points)
        for _ in range(16):
            if _norm(step).max() <= 1e-5:
                return points
            if energy(points + step) < before:
                points += step
                break
            step *= 0.5
        else:
            break
    return points


def transport(big):
    """Fill only (-1,-1,-1) entries of a four-ring chart. Return float64 XYZ."""
    grid = np.asarray(big)
    if (
        grid.ndim != 3
        or grid.shape[2] != 3
        or grid.dtype.kind not in "fiu"
        or not np.isfinite(grid).all()
    ):
        raise ValueError("Expected finite XYZ coordinates")
    missing = (grid == -1).all(axis=2)
    if (grid[~missing] < 0).any():
        raise ValueError("Expected nonnegative XYZ or a complete missing triple")
    if missing.sum() != missing[4:-4, 4:-4].sum():
        raise ValueError("Expected four intact rings")
    completed = grid.astype(float)
    if not missing.any():
        return completed

    centers = np.arange(missing.size).reshape(missing.shape)[1:-1, 1:-1].ravel()
    xyz = completed.reshape(-1, 3).copy()
    offset = xyz[centers[0]].copy()
    xyz -= offset
    xyz[missing.ravel()] = 0
    derivative = _bending(centers, grid.shape[1], missing.size)
    tensor, mean, second = _material(xyz, missing, centers, derivative)
    start, stiffness = _plate(xyz, missing, derivative, tensor)
    edges = _edges(xyz, missing, centers, mean, second)
    completed[missing] = _relax(start, stiffness, edges) + offset
    if not np.isfinite(completed).all():
        raise ValueError("Nonfinite reconstruction")
    return completed
