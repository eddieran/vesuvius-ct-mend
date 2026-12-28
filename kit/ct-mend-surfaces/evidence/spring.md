# Optional elastic review of unchanged 2.1 proposals

27 December 2026 · This read-only script removes the 1% compression shortcut from the earlier review. Every original pass receives a second fit from the visible rim, initialized independently of the CT estimate. Flag it for inspection on optimizer non-convergence or a peak Euclidean discrepancy strictly above ten native voxels. A discrepancy compares two estimates. Only a masked test with a reference can measure reconstruction error.

## Use

Keep `spring_review.py` beside the extracted `ct-mend-grid/` directory. Use the original repair environment with Python 3.11. After running a plan, supply the **input mesh with gaps** and **review directory from that same plan**. Pass an independently retained `--review-sha256` digest of the review manifest when available. The digest makes it possible to detect replacement of the entire folder.

```sh
ct-mend-grid/.venv/bin/python -I -B spring_review.py "$MESH" "$REVIEW" > alerts.json
```

Each result includes every original plan ID. Leave refused and unsupported cases out of any export. Inspect every alert on neighboring CT sections. A `no_alert` result still needs sheet verification. The script cannot write a mesh and does not read scans or ground truth. **Original selection and export commands do not enforce this extra screen.** Keep all alerts out of a selection unless independently resolved. The 1% shortcut is still active inside the old gallery.

## Retrospective evaluation

Across 92 attempted masked sites, 82 passed 2.1. Ten original refusals or misses stay out. A large reference error is a peak above ten voxels on the unchanged 2.1 coordinates. Numbers below use fixed original passes before warnings.

| Mask group | 2.1 passes | Large errors | Legacy flags / caught | All fits flags / caught |
|---|---:|---:|---:|---:|
| Development 500P2 | 12 | 2 | 0 / 0 | 1 / 1 |
| Development 139 | 9 | 0 | 0 / 0 | 0 / 0 |
| Small, 8–10 µm | 28 | 0 | 0 / 0 | 0 / 0 |
| Small, 2.4 µm | 23 | 0 | 0 / 0 | 0 / 0 |
| Large, 8–10 µm | 9 | 2 | 2 / 1 | 3 / 2 |
| Large, 2.4 µm | 1 | 0 | 0 / 0 | 0 / 0 |

Of four large errors, the old screen caught one and the added screen caught three. Both flagged PHerc. 9B #10 below the error threshold. PHerc. 500P2 #01 still escaped with 10.114 voxels of error and only 4.694 of disagreement. New flags cover 500P2 #05 (12.194 disagreement at 0.905% compression) and PHerc. 211 #02 (non-convergence at 0.315%). The all-fit rule was included in the pre-scoring trial. Its standalone evaluation on unchanged geometry is retrospective and includes the failure that motivated it. Four positives are too few for a transferable estimate of sensitivity.

## Natural gaps

Of 42 natural gaps in two original plans, 31 passed 2.1. Old warnings covered PHerc. 814 #06, #12 and #17 and PHerc. 1447 #05. The new screen retains these and adds #11 and #16 on 814. Their estimated edges lengthen on average, skipping the original check. Peak disagreement reaches 13.574 and 36.162 voxels. Neither outcome is a known error. There is no hidden reference on these gaps.

The 23 development masks also appear in the original four-grid plans. Do not count them twice. See the recorded per-site measurements in `spring.json`. The full lab check is `make check-spring`. In the review packet, use its top-level verification commands for summary checks.
