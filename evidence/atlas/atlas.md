# Small gaps in dense traced meshes

On the first ten scrolls, a simple thin plate gave the lowest pooled error. In the follow-up on five additional objects, a weak CT correction helped the average, but increased the largest deviation. Keep the 20-voxel repair workflow separate from these two-voxel experiments.

[Protocol](atlas-plan.md) · [Follow-up](transfer-plan.md) · [Per-site results](atlas.json) · [Input digests](atlas-inputs.json)

## Primary test

We froze predictions across 600 artificial holes on original level-zero CT scans before reading withheld XYZ for scoring. The input directory contained broken windows, block origins, tiles and local IDs. This separation was implemented in the program, without an independent test administrator. There were 316 holes of size 3×3 and 284 of size 5×5. We sampled 27 of the 30 candidate patches on ten scrolls. Each scroll contributed 20 sites per local band of visible normal variation. We favoured windows in densely occupied CT chunks. These neighbouring sites are correlated.

The pinned VC3D container engine failed. We first scored the other methods, then ran the same pinned upstream function with a native build on the already fixed masks. The [supplementary run](vc-native.md) completed all 600 cases. Gapfill required samples outside the available tile at sites 48 and 547. The remaining 598 include numerical results refused by quality checks. Each entry is the square root of the sum of squared 3D errors divided by the number of vertices, in micrometres.

| Group | Holes | CT Mend | Thin plate | Third-order variant | Gapfill | VC3D (late) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All available pairs | 598 | 3.735 | 3.572 | 4.026 | 3.824 | 6.451 |
| Low bend | 199 | 1.585 | 1.473 | 1.714 | 1.824 | 2.267 |
| Middle | 200 | 2.233 | 1.899 | 2.098 | 2.329 | 2.623 |
| High bend | 199 | 5.862 | 5.700 | 6.425 | 5.928 | 10.620 |
| CT Mend and Gapfill both accepted | 446 | 2.024 | 1.829 | 2.043 | 2.163 | 2.795 |

CT Mend beat Gapfill on 321 of the 598 holes and on seven of ten scrolls. The plate beat CT Mend on nine scrolls. Over all 9,944 withheld vertices, the RMSE of CT Mend was 3.733 µm and the plate reached 3.571 µm. The third-order method was worse than the base on every scroll.

For an exploratory warning test we defined a large discrepancy as a peak above one CT voxel (half the grid pitch). Of the 491 proposals accepted by the base solver, 13 exceeded this limit. Elastic review retained 490 with 12 exceedances. The added directional check retained 487 with 11. All 11 must be counted as misses for this particular criterion. A criterion based on deviation from a chart cannot certify a physical sheet crossing.

## Follow-up

We kept the same site rules, selected 12 of 15 candidate patches from five additional families and froze a 90% thin plate, 10% CT Mend combination. No model was trained. The 300 sites had 5,052 withheld vertices. Their results were kept separate from the first test.

| Method | XYZ RMSE (µm) | Largest error (µm) |
| --- | ---: | ---: |
| CT Mend | 2.644 | 26.601 |
| Thin plate | 2.623 | 29.366 |
| Combination | **2.590** | 28.888 |
| Gapfill | 3.009 | 30.513 |

The combination reduced pooled RMSE relative to the plate on five of five families and relative to CT Mend on three of five. It did not improve the worst deviation over CT Mend. This experiment does not change the exported coordinates. These metrics measure agreement with ATLAS traces, without testing ink, reading accuracy or the correctness of a natural repair.

## Reproduce

Run the fast arithmetic check with only Python 3.11 from the repository root.

```sh
python3.11 -I -S -B evidence/atlas/prize_report.py
```

For a full replay of the reported numbers, start from a clean copy, use the locked repair environment described in the [handoff guide](../../docs/prize/vcsection.md), and install PyArrow in that environment. Use a POSIX system with curl, at least 2 GB of free space, and sufficient memory for a decoded Parquet column. Several gigabytes may be transferred. This replay uses public URLs without credentials. All raw inputs and any resulting meshes must stay local. The scripts refuse to overwrite changed records. Use a separate copy to rerun from scratch.

```sh
mend-env/bin/python -m pip install --only-binary :all: pyarrow==19.0.1
mend-env/bin/python -B kit/ct-mend-surfaces/ct-mend-grid/gapfill_reference.py --online
P="$PWD/mend-env/bin/python"
cd evidence/atlas || exit 1
"$P" -B prize_source.py
"$P" -B prize_charts.py
"$P" -B prize_sites.py prepare
"$P" -B prize_sites.py fetch
"$P" -B prize_run.py solve
"$P" -B prize_gate.py
"$P" -B prize_score.py --without-vc
"$P" -B prize_transfer.py
"$P" -B prize_followup.py solve
"$P" -B prize_followup.py score
"$P" -B test_prize_atlas.py
```

The range reader requests enough complete Parquet pages for the specified rows, then stops. The unused tail of its in-memory column buffer is invalid padding. The selected grids pass shape, bounds and validity checks. Compare their hashes and the CT tile hashes to atlas-inputs.json. The two output ledgers are outputs/qa/atlas01/partial.json and outputs/qa/atlas02/scores.json. Floating point results may differ by platform. The 900 cases were rerun in a separate copy with the same cached inputs on the same computer. An independent calculation from saved predictions and reference coordinates verified both sets of scores.

Surface reference by Samir Lerognon, [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/fabd0c5496d5584a5f4c5783ee60d471198e182f), MIT. CT credit to Giorgio Angelotti et al., [Vesuvius Challenge](https://scrollprize.org/data), CC BY-NC 4.0. We cropped CT and masked the traced meshes, scaled the solver grid and compared repaired sites. [Gapfill](https://github.com/ARaggedyHeart/tifxyz-gapfill/tree/be7ac6cc0cbceb7043df73731e21bee76b9fc764) by Recordline contributors, MIT. The repository distributes numerical evidence and code only.
