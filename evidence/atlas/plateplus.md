# Correcting a thin plate on dense ATLAS traces

**In a five-family test, the correction reduced point-weighted XYZ error from 2.514 to 2.252 µm (10.4%).** We evaluated all 300 artificial holes including rejected proposals. The maximum error fell from 30.37 to 25.98 µm. Two extra holes exceeded a one-voxel peak error, so this experiment keeps the export workflow unchanged.

[Initial plan](plateplus-plan.md) · [Frozen method](plateplus-freeze.md) · [Supplementary VC3D protocol](plateplus-vc-plan.md) · [Per-hole numbers and input hashes](plateplus.json)

![Per-hole comparison for 300 masks, with both axes on a log scale](plateplus.svg)

## What changed

A thin plate treats all directions alike. A bent sheet often has a straighter direction. We estimate that direction from a local curvature tensor and penalize extra bending along it. A second correction estimates changes in grid edge length relative to visible edges. We separate these and other local displacement estimates into normal and tangential components. Additional predictors compare the expected and observed CT intensity profiles near the hole. One regularized linear fit combines the components. Each point moves at most half a CT voxel from the thin plate.

The geometry feature subset accounts for most of the improvement. Adding CT features lowered pooled error by a further 1.0% and improved 154 of 300 holes relative to this subset. This small difference does not establish general superiority of CT features. The geometry ablation uses a third-order estimate recovered algebraically from the original masked worker outputs. This comparison measures the effect of feature removal. Both runs used the original masked worker.

## Held-out dense masks

The 15 previously measured ATLAS families became development data for this study. The five evaluation families were excluded by object number, grouping letter suffixes. Several had appeared in earlier studies of coarser grids. This is a fresh set of dense masks, with internal separation between training, prediction and scoring.

We used 15 candidate ATLAS patches and 35 original level-zero CT blocks. We drew 60 artificial holes per family using the [original site protocol](atlas-plan.md), 20 per local bend band. The small patches cluster in CT space. There are 160 holes of size 3×3 and 140 of size 5×5. The same 4,940 withheld points were compared for every method. No training used these five objects in this experiment. Predictions were sealed before the scorer accessed the withheld positions. We added the previously built [VC3D baseline](vc-native.md) after scoring the other methods, without changing predictions or masks.

| Estimate | XYZ RMSE (µm) | Worst point (µm) | Holes with a peak over one voxel |
| --- | ---: | ---: | ---: |
| Corrected plate | **2.252** | **25.979** | 13 |
| Geometry feature subset | 2.275 | 26.115 | 12 |
| 90% plate and 10% CT Mend | 2.451 | 29.030 | 11 |
| CT Mend | 2.495 | 28.179 | 14 |
| Clamped thin plate | 2.514 | 30.372 | 11 |
| tifxyz-gapfill | 2.766 | 30.411 | 13 |
| VC3D InpaintSurface, supplementary | 4.901 | 55.704 | 14 |

The correction beat the plate on 185 holes, CT Mend on 230, the fixed blend on 182, Gapfill on 231 and VC3D on 267. A lower pooled RMSE can coexist with fewer individual wins. On PHerc. 800 the corrected plate won only 27 of 60 holes even though its pooled error decreased. Omitting any one family left a 9.45–11.12% pooled improvement over the plate. This sensitivity range is descriptive. Five objects are too few to characterize all scrolls.

| Group | Points | Plate (µm) | Corrected (µm) |
| --- | ---: | ---: | ---: |
| PHerc. 9B | 1,020 | 3.246 | 2.847 |
| PHerc. 306B | 940 | 1.405 | 1.407 |
| PHerc. 800 | 1,004 | 0.861 | 0.828 |
| PHerc. 814 | 1,020 | 3.150 | 2.786 |
| PHerc. 841 | 956 | 2.848 | 2.571 |
| Low bend | 1,684 | 1.208 | 1.058 |
| Middle bend | 1,604 | 1.248 | 1.108 |
| High bend | 1,652 | 3.987 | 3.583 |

**Failure cases.** The 306B aggregate worsened slightly. On 9B site 56 the peak increased from 8.21 to 8.95 µm, crossing the 8.64 µm threshold. On 814 site 230 it increased from 9.22 to 11.26 µm, crossing 9.36 µm. The original 11 plate exceedances remained above threshold. These tests measure agreement with a trace at two-voxel grid spacing. They cannot establish the correct physical layer, safety at 20-voxel pitch, or a gain in text legibility.

## Development history

We selected the feature set using the previous 900 masks, then froze a 16-coefficient fit on these 15 families. The following numbers used 15 leave-one-family-out fits on the development pool. They are exploratory because they informed feature selection. The corrected plate had lower error in 14 of 15 families, with a regression on 125. Each development split below also draws training data from the other development split.

| Subset | Holes | Thin plate (µm) | 90/10 (µm) | Corrected (µm) |
| --- | ---: | ---: | ---: | ---: |
| First ten families | 600 | 3.571 | 3.549 | 3.376 |
| Next five families | 300 | 2.623 | 2.590 | 2.484 |
| Combined development | 900 | 3.282 | 3.257 | 3.105 |

## Verification

The summary and figure checks need only Python 3.11. Run in the directory containing the scripts.

```sh
python3.11 -I -S -B prize_plateplus_check.py
python3.11 -I -S -B prize_plateplus_plot.py
```

For the full replay, complete the [first two ATLAS runs](atlas.md) and [native build](vc-native.md) in the same workspace. Use a fresh output directory in a separate checkout when changing platforms or binaries. Set P to the absolute Python executable of the locked environment and INPAINT to the native executable. The downloader uses the pinned public ATLAS index and requests only range prefixes and CT tiles. Raw inputs, coefficients and repaired coordinates stay local. Run the following from the scripts directory.

```sh
"$P" -B prize_plateplus_data.py
"$P" -B prize_plateplus_base.py
"$P" -B prize_plateplus_fit.py
"$P" -B prize_plateplus_run.py predict
"$P" -B prize_plateplus_run.py score
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1 \
  "$P" -B prize_plateplus_vc.py "$INPAINT"
"$P" -B prize_plateplus_check.py --local
"$P" -B -m unittest -q test_prize_plateplus
```

The scorer checks the frozen prediction digest and the input ledgers before loading each target. The local numerical check independently reads the held-out chart crops, recalculates Euclidean errors for all seven methods and writes outputs/qa/plateplus01/numeric.json. This matched the published numerical file byte for byte on the same machine. Other toolchains can differ in floating point, executable digests and file serialization. Compare numerical totals in that case. An independent external reproduction is still pending.

ATLAS traces by Samir Lerognon, [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f), MIT. CT credit to Giorgio Angelotti et al., [Vesuvius Challenge](https://scrollprize.org/data), CC BY-NC 4.0. We cropped CT, masked traces, scaled the CT Mend pitch and evaluated reconstructed points. [Gapfill](https://github.com/ARaggedyHeart/tifxyz-gapfill/tree/be7ac6cc0cbceb7043df73731e21bee76b9fc764) by Recordline contributors, MIT.
