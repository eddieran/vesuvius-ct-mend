# 69 sites on five objects · matched XYZ errors

27 December 2026 · [Plan](comparison-plan.md) · [Prediction freeze](comparison-freeze.json) · [Scoring correction](comparison-correction.json)

On 47 masks with a CT Mend 2.1 pass, a tifxyz-gapfill pass and a complete native VC3D InpaintSurface fill, CT Mend had lower per-hole XYZ RMSE than Gapfill in 47 cases and lower than VC3D in 40. **43 of the 47 are small holes.** These are repeated measurements on five known objects. They do not demonstrate accuracy on unseen objects. The error is distance to the previously available grid. It does not establish the identity of a papyrus layer.

## Same points for each method

Spacing is in micrometres per native voxel. Small masks are 3, 5 or 7 mesh nodes on a side, large masks 11 or 13. Each RMSE below is the square root of total squared XYZ distance divided by hidden node count in that row, in native voxels. A peak failure means a hole with at least one distance strictly over ten voxels. Order throughout is CT Mend 2.1, tifxyz-gapfill, VC3D.

| Size and spacing | Tried | Joint passes | Nodes | CT Mend | Gapfill | VC3D | Peak failures | Wins vs GF / VC |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Small 8–10 |29|25|497|0.907|1.843|2.051|0 / 0 / 0|25 / 22|
| Small 2.4 |23|18|538|1.465|2.735|2.699|0 / 0 / 1|18 / 14|
| Large 8–10 |13|3|459|2.444|3.479|5.834|1 / 1 / 2|3 / 3|
| Large 2.4 |4|1|121|2.716|3.253|4.442|0 / 0 / 0|1 / 1|

The common cohort contains 1,615 of 3,749 target vertices. At PHerc. 211 large #02, all three methods produced a result, yet maximum distances were 10.849, 11.912 and 26.327 voxels. The 2.4 µm group consists only of Paris 4. Do not infer resolution effects from this comparison.

## All common estimates, including quality refusals

| Size and spacing | Numeric holes | Nodes | CT Mend | Gapfill | VC3D | Peak failures | Wins vs GF / VC |
|---|---:|---:|---:|---:|---:|---|---|
| Small 8–10 |28|564|1.056|1.930|2.448|0 / 0 / 1|28 / 24|
| Small 2.4 |23|719|2.120|3.136|3.537|0 / 1 / 3|23 / 17|
| Large 8–10 |11|1,619|4.046|5.499|6.843|5 / 7 / 8|10 / 11|
| Large 2.4 |4|580|4.453|4.560|8.217|2 / 1 / 2|2 / 3|

In this set CT Mend led on 63/66 versus Gapfill and 55/66 versus VC3D. Gapfill led on large #05 (PHerc. 841) and #15 and #16 (Paris 4). At #16 CT Mend had RMSE 7.165 and a 21.162 voxel peak versus Gapfill 3.871 and 9.590. Both declined that estimate. Including these failures changes the picture for large masks. Three separate attempts had incomplete four-ring support for Gapfill and no Gapfill value, small #25 and large #08 and #09.

## Each method's own coverage

Each cell gives accepted or filled holes, nodes and RMSE. These columns use different populations. VC3D has no equivalent refusal rule here.

| Size and spacing | CT Mend | Gapfill | VC3D |
|---|---|---|---|
| Small 8–10 |28 · 580 · 1.088|26 · 506 · 1.864|29 · 589 · 2.401|
| Small 2.4 |23 · 719 · 2.120|18 · 538 · 2.735|23 · 719 · 3.537|
| Large 8–10 |9 · 1,281 · 2.555|3 · 459 · 3.479|13 · 1,861 · 7.053|
| Large 2.4 |1 · 121 · 2.716|1 · 121 · 3.253|4 · 580 · 8.217|

CT Mend accepted 61/69, Gapfill 48/69, VC3D filled 69/69. Gapfill declined 13 numerical estimates for excessive correction and five for orientation. Gapfill alone accepted small #18 on PHerc. 841 among the two methods with a quality gate. CT Mend accepted 14 holes outside the intersection.

## How to audit

The first study already had 2.1 and native VC3D results on these sites. We preserved the exact predictions and original decision flags. For the retrospective comparison we extended each masked two-ring input with two outer strips on each side, excluding every target. An isolated worker ran the unmodified [Gapfill implementation](https://github.com/ARaggedyHeart/tifxyz-gapfill/tree/be7ac6cc0cbceb7043df73731e21bee76b9fc764) against 534 pinned CT chunks. The four new chunks totaled 8 MiB. The worker kept double precision proposals before the upstream quality check. No coordinate input from the intact hole was exposed. Every method was scored in float64 using its recorded output precision. The site list was already known and no parameter was refit.

The first scoring run stopped because the trial's refusal reasons were being attached to original decisions. That field disagreed for three original passes and included extra reasons on eight original refusals. We used the original reasons for all sites, preserving the frozen acceptance flags, predictions, cohorts and formula. A second implementation read the TIFXYZ grids, reconstructed all masked inputs and verified per-site results and all 14 groups.

In the lab use `make check-fiber69`. The local `outputs/fiber69/manifest.sha256` digest is `9db99725ee39e2c719fbdc3de8a9fc697e7a5ca850d9a4eab1474fbae419309a`. In the review distribution run `python3 -I -S -B check_matched.py` for a numerical audit of the provided records alone. Public scan data by Giorgio Angelotti et al., Vesuvius Challenge, CC BY-NC 4.0.
