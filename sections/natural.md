# Check a natural repair one CT section at a time

Two solvers passed PHerc. 814 gap 25. Their largest disagreement at corresponding mesh vertices was 5.55 voxels. But on three adjacent XY sections the contours differed by more than 10 voxels. Inspect Z 3157–3159. At Z 3159 the measured separation reaches **23.54 voxels (220.39 µm)** near X 4317, Y 2985. Grazing cuts can amplify small surface displacements. Inspect both renderings and the original scan before deciding whether either proposal follows the sheet.

## Try the 20.7 MB example

Use Python 3.11 with the kit's repair.lock environment. Run these commands in the directory containing prize_natural.py. In the public layout this directory sits beside kit/. The first run fetches 14 [public objects](natural-demo.sha256), 20,717,178 bytes in total, plus the pinned upstream Gapfill modules and license. The program checks file hashes and refuses to replace an output directory. Use a fresh path for every run.

```sh
python -I -B test_prize_natural.py
python -I -B prize_natural.py ../section-example --online --demo
python -I -B test_prize_natural.py --atlas ../section-example
```

Open ../section-example/index.html. The white outline encloses the repair. The green and amber curves show how the unfolded charts intersect the same XY plane. The moving crop tracks the largest measured separation. Use the left and right arrow keys to inspect adjacent planes. Turn off traces to check each CT slice without overlays. Select a bar to inspect a different plane. No mesh is exported. Gap 25 is the full mesh index. It is local proposal 1 in this single-site run.

For all 42 sites omit --demo. The [full public input list](natural-inputs.sha256) covers 528 objects (1,086,693,945 bytes). Omit --online to reuse cached data. Running --inventory on a different cache is exploratory and may change coverage. The desktop and narrow-screen browser checks are optional and require Node, Playwright and Chrome.

```sh
python -I -B prize_natural.py ../section-atlas --online
python -I -B test_prize_natural.py --atlas ../section-atlas
node prize_natural_check.cjs ../section-atlas
```

## What the comparison found

The two previously studied full-resolution meshes span PHerc. 814 (9.362 µm voxels) and PHerc. 1447 (8.640 µm). We re-ran CT Mend 2.1 and tifxyz-gapfill from the same original damaged grid at each site. The default locator finds enclosed eight-connected holes with at least four missing vertices and two complete support rings, subject to size limits. The 42 sites include every candidate it found on these two grids. This is a diagnostic reanalysis of known examples. There is no intact reference inside a natural gap.

| Population | Paired holes | Vertices | XY planes | Full CT crops | Planes above 10 voxels | Holes above 10 voxels |
|---|---:|---:|---:|---:|---:|---:|
| PHerc. 814, all numeric pairs | 25 | 1,232 | 5,159 | 5,002 | 496 | 5 |
| PHerc. 1447, all numeric pairs | 5 | 259 | 846 | 846 | 0 | 0 |
| Both scrolls, all numeric pairs | 30 | 1,491 | 6,005 | 5,848 | 496 | 5 |
| Subset passing both methods and the elastic check | 19 | 917 | 3,024 | 2,889 | 3 | 1 |

- CT Mend found 25 cases with no elastic alert, 6 alerts, 9 solver refusals and 2 unsupported sites. Gapfill passed 22 of 42. One comparison lacked a required CT block. The [numerical report](natural-report.json) retains every decision. The 30 numeric pairs include flagged and rejected proposals solely for diagnosis.
- PHerc. 814 gaps 11, 19, 21, 23 and 25 exceeded the guide on 59, 141, 106, 187 and 3 XY sections, respectively. Only 25 passed all prior checks. The 10-voxel guide is a review prompt, with no known sensitivity or specificity.
- CT Mend triangles touching these 30 repairs span 84.878 mm² including the rim. Gapfill triangles span 85.680 mm². The both-clear subset spans 41.186 and 41.446 mm². We reject overlaps by source triangle index. These areas include boundary triangles and cannot be counted as newly recovered papyrus.
- The input cache did not support 157 complete CT crops and four full unfolded pairs. The viewer labels unavailable images explicitly. Geometry uses every intersecting plane regardless of CT display coverage. Neighboring slices and holes from the same mesh are correlated.

## Methods and checks

**Contours.** Split each cell along the anti-diagonal. Intersect every touched triangle with every integer Z plane in its range. For both directions sample each nonzero line segment at its endpoints and midpoint. Measure each sample's Euclidean distance to the nearest segment on the other contour in that plane. Use the maximum in either direction. This sampled distance can miss extrema or associate the wrong nearby branch. One-sided planes have no numerical separation. All 6,005 planes in this run were two-sided. The 67 × 67 raw XY crop is centered between the maximizing point and its projection. The metric uses the full contour before cropping.

**Seam texture.** Sample the central layer at 20 × 20 pixel centers per mesh cell by trilinear interpolation. The touched region comprises triangles with a missing vertex. At each horizontal or vertical boundary crossing compare two centers 17 image pixels apart, retaining only pairs whose 17 × 17 filter supports lie entirely on their respective sides. Form the doubled-angle vector from the two gradient-square differences and cross term, (Gx² − Gy², 2 Gx Gy), using Gaussian derivative σ 1 (radius 3) and Gaussian smoothing σ 2 (radius 5). D equals twice the sum of inner products divided by the sum of squared vector norms. The score depends on contrast and orientation. It measures local directional similarity, without tracing individual fibers.

**Negative result.** On the 26 complete chart pairs, mean D over holes was 0.142 for CT Mend and 0.179 for Gapfill. CT Mend scored higher on 4 of 26. On the 17 complete both-clear charts the means were 0.115 and 0.154. Seam similarity favored Gapfill in this test. The statistic cannot establish physical layer identity or readability.

**Verification.** The local offline repeat reproduced the numerical report and per-plane records byte for byte. The verifier checks file hashes, each original fixed vertex in both local crops, 29,240 direct raw CT bytes (corners and center on each complete crop), and re-intersects the peak plane at each of the 30 paired sites with a separate triangle iterator. Those checks cover display and arithmetic. No new letters have been verified. These runs reused a local cache. An end-to-end fresh online download of this complete set has not been tested.

CT and meshes courtesy of Giorgio Angelotti et al. and the [Vesuvius Challenge](https://scrollprize.org/data), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Local crops, overlays and interpolated surfaces are derivatives. [tifxyz-gapfill](https://github.com/ARaggedyHeart/tifxyz-gapfill/tree/be7ac6cc0cbceb7043df73731e21bee76b9fc764) is by the Recordline contributors, MIT. Only code, public input checksums and numerical summaries are distributed here.

## Recheck the plotted example

The [numerical chart](trace.svg) uses only [144 Z and distance pairs](trace.json). Run `python3.11 -I -S -B prize_plot.py` from the directory containing the chart to check the rendered trace. With only the single-scroll demonstration cached, the atlas verifier reads just the PHerc. 814 grid. It compares 720 raw CT bytes and independently recomputes the peak intersection. It does not require PHerc. 1447.
