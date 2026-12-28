# Review both grid directions and CT sections before a VC3D handoff

Use `vcsection.py` as the default handoff command for small holes on registered, 20-voxel-pitch grids. It applies the elastic check, estimates each missing vertex along the two grid directions, and compares XY sections through every touched triangle. It recomputes the CT Mend patch and the independent Gapfill estimate from the original damaged mesh and local CT before calling the bridge. It reads no saved atlas scores or screenshots. A rejected selection creates no handoff directory.

## Reproduce a stop and a successful handoff

Run from the **public repository root** with Python 3.11 and the kit's locked environment. Use unused output directories. The README example stores each trial under outputs/ so these instructions also work after that trial. If you already created inspect-25 manually, use a new directory or reuse the matching plan and skip the generator below. The setup downloads only the public examples and the pinned Gapfill modules with their license. The handoff commands themselves are offline.

```sh
python3.11 -m venv mend-env
P=mend-env/bin/python
"$P" -I -m pip install --only-binary :all: -r kit/repair.lock
"$P" -I -B test_vcsection.py
"$P" -I -B sections/prize_natural.py inspect-25 --online --demo
G=kit/ct-mend-surfaces/ct-mend-grid
C="$G/outputs/cache/PHerc0814"
M="$C/segments/20250926165636-auto_trace_20250926165636789/mesh/20250926165636-on-20250804134230-9.362um.tifxyz"
V="$C/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr"
"$P" -I -B vcsection.py "$M" "$V" inspect-25/review-814 withheld --take 1 --volume-id 20250804134230
```

**Expected exit code 1.** Full-grid hole 25 is ID 1 in this single-site plan. Both patch solvers passed their own checks. Their largest corresponding vertex difference was 5.55345 voxels. The additional row and column continuations disagreed by 28.77937 voxels at mesh row 153, column 898. The response lists both `directional` and `xy` under `blocked_by`. Across 144 XY sections the peak sampled contour distance was 23.54102 voxels. Inspect Z 3157–3159 in `inspect-25/index.html`, especially around X 4317, Y 2985 at Z 3159.

For the second example, keep the same shell variables. Inspect `first-look/inspect/index.html` before selecting the candidate. ID 3 here corresponds to hole 10 in the full grid. The first example has already prepared the Gapfill source cache.

```sh
"$P" -I -B -S kit/prepare_demo.py tiny --fetch
"$P" -I -B kit/replay_demo.py tiny first-look
"$P" -I -B vcsection.py "$M" "$V" first-look/review handoff --take 3 --volume-id 20250804134230
(cd handoff && shasum -a 256 -c SHA256SUMS)
```

**Expected exit code 0.** The second example adds 30 vertices and compares 146 planes. Its largest directional disagreement is 6.83918 voxels between the row estimate and the proposed CT point. Its peak sampled contour distance is 3.80782 voxels. The handoff includes `section-check.json` with the plan digest, method revision, measured peaks and CT input hashes. Import the single surface under `handoff/surfaces/` into a disposable VC3D project on the matching volume. Use the vertex coordinates in `review.json` and the peak-disagreement location in `section-check.json` for different views of the same patch. Check nearby slices before retaining any repair.

## Coverage, failure cases and limits

We regenerated both full plans from the original meshes and local CT. The columns show how many holes remain after each check when counted in this order. A hole rejected earlier is counted only once.

| Scroll | Located | CT Mend accepted | Elastic passed | Direction passed | Gapfill passed | XY passed | Vertices exported |
|---|---:|---:|---:|---:|---:|---:|---:|
| PHerc. 814 | 34 | 23 | 18 | 14 | 14 | 14 | 754 |
| PHerc. 1447 | 8 | 8 | 7 | 7 | 4 | 4 | 122 |
| Total | 42 | 31 | 25 | 21 | 18 | 18 | 876 |

Of the initial 11 exclusions, two were unsupported and nine were solver refusals. Six more raised an elastic alert. The CLI reports overlapping signals for the remaining 25 so a reviewer can see why each selection stopped.

| Signal after the elastic check | PHerc. 814 full-plan IDs | PHerc. 1447 full-plan IDs |
|---|---|---|
| Row or column disagreement | 14, 18, 25, 31 | None |
| Gapfill unavailable or refused | 14, 18, 31 | 1, 4, 8 |
| XY distance over 10 voxels | 25 | None |

Of the 31 CT Mend candidates, seven triggered the directional rule in the standalone review. Three already had elastic alerts (814 holes 11 and 16, 1447 hole 5). All four additional holds overlapped another check. **Adding direction to the previous contour workflow left the final 18 holes unchanged on these two meshes.** An analytic test separately verifies that a directional hold blocks the handoff even when the peer and CT Mend surfaces agree.

Across the 25 elastic passes, 19 had accepted Gapfill comparisons with 3,024 XY planes. We exported the 18 surviving holes as two surfaces and used the upstream C++ TIFXYZ reader to verify their XYZ bytes, valid masks, scales and UUIDs. All existing vertices were unchanged. The 30-vertex example is a subset of the first row. A mixed selection of holes 10 and 25 withheld both.

To repeat the two exports, first run `sections/prize_natural.py atlas --online` with the same interpreter. This larger demonstration uses about 1.09 GB of public inputs. Review the full atlas before selecting holes. Numbers below are local to these full plans.

```sh
"$P" -I -B vcsection.py "$M" "$V" atlas/review-814 reviewed-814 \
  --volume-id 20250804134230 --take 7 8 9 10 20 24 26 27 28 29 30 32 33 34
C2="$G/outputs/cache/PHerc1447"
M2="$C2/segments/20250703034159-auto_grown_20250703034159599/mesh/intermediate/tifxyz_original"
V2="$C2/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"
"$P" -I -B vcsection.py "$M2" "$V2" atlas/review-1447 reviewed-1447 \
  --volume-id 20250521151220 --take 2 3 6 7
```

The directional rule in `evidence/risk/prize_risk.py` fits cubics along the rows and columns of the damaged grid, using visible points and exterior slopes. Intervals separated by a single visible point retain that point as a spline knot. A missing outer anchor or any pairwise separation over 20 solver units between the two fits and the proposed CT point stops the whole handoff. At this grid pitch the coordinates are base voxels.

The XY rule compares the two triangulated patches at every shared integer Z, sampling line endpoints and midpoints in both directions against the nearest segment of the opposite contour. It uses the same five-decimal rounding as the section atlas. Any value above 10 voxels, an absent or rejected peer, missing geometry on either side, or a failed elastic or source check blocks the entire selection. Pass `--review-sha256` with a trusted plan digest when available. The optional `--vc-bin` flag uses the bridge's native store commands only after the section check. The earlier standalone exporters remain available, each with fewer checks. Use this entry point to run all the checks together.

These tests used cached public inputs and known examples. A grazing plane can amplify a modest displacement. Both methods can select the wrong layer. The threshold was explored on these data and has no established sensitivity or specificity. The tests do not verify desktop import, a native object store, improved ink readability or correct sheet identity. No new text is claimed.

CT and mesh credit to Giorgio Angelotti et al. and the [Vesuvius Challenge](https://scrollprize.org/data). The [Gapfill baseline](https://github.com/ARaggedyHeart/tifxyz-gapfill/tree/be7ac6cc0cbceb7043df73731e21bee76b9fc764) is by the Recordline contributors, MIT.
