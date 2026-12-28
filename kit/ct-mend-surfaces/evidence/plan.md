# Profile and bending experiment · 27 December 2026

The December submission candidate is immutable. This experiment tests whether a geometry change can correct two known failure modes without making new predictions worse. It is a local research branch. No CT, geometry or results are shared.

## Development

The 14 PHerc. 500P2 and nine PHerc. 139 T2 masks were already scored. Use the same masked inputs and check every 2.1 result against its existing prediction. Two positions lack CT. Informal development explored bending boundary weights, increasing CT strength, more iterations, multiple filter sizes, directional, elastic and robust bending priors and their mixtures. The two failures shaped the design. Report all sites, including the worst. There is no confirmatory evidence in this group.

## Fixed method for further tests

Keep the two 25-sample normal profiles at each point from the original 2.1 fold passes. Sharing the baseline sampling process gives the same CT keys. Compare four estimates at the exact same masked vertices.

1. The sealed 2.1 estimator, replayed without changes.
2. Weight ablation. A zero anywhere along either profile disables the vote at that location. Taper nearby weights by the square of the valid fraction smoothed with a four-sample Gaussian in the surface chart. This conservative heuristic is specific to the observed masked scans. Missing files remain fatal to an estimate. Zero-valued pixels are actual data.
3. Geometry ablation. Use a 50/50 mixture of the existing relaxed spring surface and an iteratively reweighted plate. Ten updates, inverse hypotenuse of curvature magnitude and the median entirely observed second-difference length, floor 0.001. Project the prior difference onto the original normal and subtract its slope from the observed slope. Solve the residual at unchanged 2.1 strength, then restore the prior offset. Use the original CT weights.
4. Trial. Apply both changes. Keep all 2.1 refusals. Escalate to review for any wholly zero profile, failed spring optimization, spring disagreement with 2.1 above ten voxels even below 1% shortening, or failures of the existing risk_mend.check_change geometry limits including a change above four voxels. An estimate is still scored even when withheld. No manual corrections or exports during the experiment.

Recompute the original result from the captured measurements as a byte-level control. The prediction process receives only two visible rings with a missing interior and local CT identifiers. It may not read reference meshes, target coordinates, previous methods' answers or labels. Freeze code and plan before scoring either new cohort. Seal the complete predictions before scoring. Use exact equality on the unchanged rim.

## Spatial test and stress test

Use five already studied objects (PHerc. 211, 841, 800, 9B and Paris 4), distinct from development objects. This is a new spatial evaluation on familiar objects. Physical objects, scan blocks and coordinate transforms have appeared in earlier studies. Do not call this an independent blind test of new scrolls. Separate the 2.4 µm results. Treat the released mesh as a geometric reference.

* Cached spatial test. Reserve the previous 66 planned holes including two rings. Take disjoint square masks with radii 3, 2 and 1, largest first, with entire padded CT coverage inside the pinned historical cache. Order by deterministic center-block and position hashes. Distinct center blocks and mutually nonintersecting new CT boxes. For multiple grids exclude historical overlaps in CT. Selection uses validity, outer support and the old block inventory.
* Stress test. Exclude previous sites and the cached test, including support and padded CT boxes. Aim for four large masks per object. For radii 6 and 5 use the 97th and 70th percentiles of variation of outer-ring normals, determined separately by object and size. Save actual available counts, preflight exclusions and missing samples. No replacement after observing CT availability. Limit additional anonymous public S3 reads to 1,000 MiB. Use sparse accesses and no artificial fill.

The primary measure is pooled XYZ RMSE on the same set of original 2.1 passes before any new hold. Count peaks strictly over ten voxels, coverage and all failures separately. Secondary measures include per-object and per-hole results, peak and symmetric surface RMSE, numerical cases including refusals, and the paired subset remaining eligible. No pooling of 2.4 and 8–10 µm to infer physical accuracy. Require lower RMSE without more over-ten holes on both new panels at original coverage for a general upgrade. Show small-sample and per-object limitations even if that test passes. No new reading claims. Keep 2.1 unless this test and downstream checks support a replacement.

Work directories are outputs/qa/profile-lab (exploratory), outputs/qa/profile-spatial (selection, CT inventory and download journal), and outputs/profile-study (combined archive with separate dev, spatial and large panels). A separate isolated process will run all estimates before scores are computed. Omit no selected sites. A missing public object is unavailable, not a zero-valued block. Do not include any of the new results in the original review ZIP.

## Locked inventory before scoring

The 92 windows in sites.json include 23 historical development locations, 52 new small square masks (1,308 nodes) and 17 new large ones (2,441 nodes). The latter comprise eight radius-6 and nine radius-5 windows. PHerc. 800 admitted only one non-overlapping large site. Its closest feasible rank is near the 9.7th percentile despite a requested 97th. Retain it. The target percentiles are requests, never actual curvature labels. Large-box coverage would require 741 extra blocks. The on-demand discovery began with 240. All comparisons will use the code hashes in protocol.sha256. The independent local checker does not participate in prediction.

For the four ablations use the same per-site support. Score over initially accepted sites, including sites newly held. Count a peak failure at strictly greater than 10. Measure squared Euclidean error summed over points and take its pooled root mean. Summarize the symmetric mesh measure separately. The two spatial cohorts each have separate resolution strata. Do not use any score to change the frozen candidate.
