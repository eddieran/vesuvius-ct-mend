"""Post-hoc triage model. Fit with old cross-fitted errors and masked features only."""

from pathlib import Path

import numpy as np

from prize_plateplus import design, maps
from prize_plateplus_fit import BASE, DEV, OUT, TEST, checked, read, tile
from prize_sites import digest, safe

ROOT = OUT.with_name("platewarn01")
DOC = BASE / "docs/prize" if (BASE / "docs/prize").exists() else BASE
TARGETS = (90, 95)
BASELINES = ("elastic", "disagreement", "bend", "direction")


def features(mask, xyz, diag, bend, ct, origin):
    """Visible collar and original masked proposals. No absolute position or family."""
    side = int(np.count_nonzero(mask[..., 0] < 0) ** 0.5)
    x = design(mask, xyz, ct, origin)
    grid = mask.astype(float)
    m = grid[..., 0] < 0
    grid[m] = np.asarray(xyz["plate"])
    _, cubic = maps(side)
    b = (13 - side) // 2 - 2
    inner = grid[b:-b, b:-b]

    def rows(g):
        return np.einsum("ij,kjl->kil", cubic, g[2:-2, [0, 1, -2, -1]])

    gap = rows(inner) - rows(inner.transpose(1, 0, 2)).transpose(1, 0, 2)
    curve = np.vstack([np.diff(inner, n=2, axis=k).reshape(-1, 3) for k in (0, 1)])
    baseline = dict(
        elastic=diag["elastic"],
        disagreement=float(np.linalg.norm(grid[m] - xyz["mend"], axis=-1).max()),
        bend=float(bend),
        direction=float(np.linalg.norm(gap, axis=-1).max()),
    )
    d = np.linalg.norm(x, axis=1)
    values = np.r_[
        side,
        list(baseline.values()),
        np.linalg.norm(curve, axis=1).max(),
        np.sqrt(np.mean(curve**2)),
        d.max(0),
        np.sqrt(np.mean(d**2, axis=0)),
    ]
    if not np.isfinite(values).all() or values.min() < 0:
        raise ValueError("invalid risk input")
    return np.log(0.01 + values), baseline


def extract(root):
    for r, j, raw in checked(root):
        try:
            f, b = features(
                np.load(root / "job" / j["mask"], allow_pickle=False),
                raw["xyz"],
                raw["info"],
                r["bend"],
                tile(root / "job" / j["tile"]),
                j["origin"],
            )
        except (ValueError, KeyError, FloatingPointError, np.linalg.LinAlgError):
            f, b = None, dict.fromkeys(BASELINES)
        yield (r["scroll"], r["id"]), f, b


def ridge(x, peak):
    y = np.log(0.01 + peak)
    mu = x.mean(0)
    scale = np.maximum(x.std(0), 1e-8)
    a = (x - mu) / scale
    h = a.T @ a + len(x) * 0.05 * np.eye(x.shape[1])
    coef = np.linalg.solve(h, a.T @ (y - y.mean())) / scale
    return coef, float(y.mean() - mu @ coef)


def fit():
    labels = read(OUT / "development.json")["rows"]
    if len(labels) != 900:
        raise ValueError("expected 900 prior placements")
    answers = {(r["scroll"], r["id"]): r["peak"]["plus"] / r["um"] for r in labels}
    if len(answers) != 900 or {k[0][:9] for k in answers} & {name[:9] for name in TEST}:
        raise ValueError("unexpected training group")
    X, Y = [], []
    for root in DEV:
        for key, x, _ in extract(root):
            y = answers.pop(key)
            if x is not None:
                X.append(x)
                Y.append(y)
    if answers:
        raise ValueError("missing input")
    x = np.stack(X)
    beta, b = ridge(x, np.array(Y))
    risk = np.sort(x @ beta + b)
    thresholds = {}
    for goal in TARGETS:
        n = goal * 900 // 100
        if n >= len(risk):
            raise ValueError("too few valid development inputs")
        thresholds[str(goal)] = float((risk[n - 1] + risk[n]) / 2)
    return dict(
        beta=beta.tolist(),
        offset=b,
        thresholds=thresholds,
        fit_size=len(Y),
        retained={k: int((risk < t).sum()) for k, t in thresholds.items()},
    )


def lock():
    return {
        p.name: digest(p)
        for p in [
            Path(__file__),
            DOC / "platewarn-plan.md",
            BASE / "prize_platewarn_check.py",
            BASE / "prize_plateplus_fit.py",
            BASE / "prize_plateplus.py",
            BASE / "prize_plateplus_curve.py",
            OUT / "development.json",
            OUT / "freeze.json",
            OUT / "sites.json",
            ROOT / "fit.json",
        ]
    }


def predict():
    ROOT.mkdir(parents=True, exist_ok=True)
    model = fit()
    safe(ROOT / "fit.json", model)
    safe(ROOT / "lock.json", lock())
    rows = []
    for i, ((family, idx), x, baseline) in enumerate(extract(OUT), 1):
        if family not in TEST or idx != i:
            raise ValueError("unexpected evaluation order")
        value = None if x is None else float(x @ model["beta"] + model["offset"])
        rows.append(dict(id=idx, score=dict(model=value, **baseline)))
    if len(rows) != 300:
        raise ValueError("missing test jobs")
    safe(ROOT / "ranks.json", rows)
    safe(ROOT / "lock.json", lock())
    safe(
        ROOT / "freeze.json", {k: digest(ROOT / k) for k in ("lock.json", "ranks.json")}
    )
    print("score seal", digest(ROOT / "freeze.json"))


if __name__ == "__main__":
    predict()
