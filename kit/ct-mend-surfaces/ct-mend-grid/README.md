# CT Mend · review and repair small papyrus surface gaps

Local review copy. Start with three gaps in a real PHerc. 814 grid. The demo reconstructs coordinates from the visible rim and local CT, then produces a bilingual offline gallery. It leaves the input mesh untouched. The archive contains source and numeric results. [Sources and terms](NOTICE.md) cover the separate public inputs.

## Try it

Use a fresh folder with Python 3.11 and curl. Run the following from the extracted ct-mend-grid directory. The first demo fetches exactly 46 public objects from the Vesuvius Challenge S3 bucket, totaling 87,826,042 bytes on an empty cache. Each must match [the input hashes](docs/registered/demo.sha256). Omit `--online` to use a complete local cache. Network access is unnecessary for the tests.

```sh
shasum -a 256 -c SHA256SUMS
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-repair.txt
.venv/bin/python -m unittest test_registered_grid test_tile_support test_grid_mend test_grid_gallery test_grid_review
.venv/bin/python registered_demo.py example --online
```

Open `example/inspect/index.html`. Choose **English** and try toggling the colored intersections. Teal indicates intact triangles. Orange indicates triangles touching a proposed vertex. Purple hatching marks unavailable CT. Each view is one unaveraged section through the selected vertex, rounded to the nearest voxel. Check neighboring sections in a volume viewer before accepting a candidate. The web page displays a selection argument and cannot write a mesh.

| Demo ID | Original 814 ID | Missing vertices | Expected |
|---:|---:|---:|---|
| 1 | 01 | 46 | Refused by the 2.1 checks |
| 2 | 06 | 37 | Passes 2.1. Withheld because the alternative differs by 13.136 voxels |
| 3 | 10 | 30 | Available for review |

These examples were selected for a small download and to illustrate the workflow. They have no hidden ground truth. To test a disposable export for demo 3 only, run `.venv/bin/python registered_demo.py example2 --example-export` after the download. The original 814 IDs apply only to the full plan. The optional native reader test skips when its external binary is absent. A different numerical platform may change the exact prediction hashes. A mismatch stops the demo.

## Inspect another registered grid

Set MESH to a TIFXYZ directory with only meta.json and the three single-channel float32 TIFFs. Keep all masks and exclusions intact. Choose a compatible input if these channels are present. Specify its matching Zarr v2 root as VOLUME. This reader expects uncompressed C-order uint8 level zero in ZYX order. The three tested nominal scales are 0.05, 0.048780741975823265 and 0.05421589066481353. Registration and layer identity require separate verification.

```sh
.venv/bin/python grid_mend.py plan "$MESH" "$VOLUME" review
.venv/bin/python grid_gallery.py "$MESH" "$VOLUME" review inspect
```

Use a new directory for every output. A plan considers interior gaps of at least four vertices with two intact surrounding rings. Pass `--at ROW COL` repeatedly to limit the list. Missing CT stops the affected estimate. Review review/review.json before obtaining more data. An initial failure may hide later CT requirements.

After inspection use `.venv/bin/python grid_review.py "$MESH" "$VOLUME" review selected` followed by the exact `--take` argument from this plan. It rechecks each choice, solves from the same untouched source and writes a single new TIFXYZ copy. The older grid_mend.py compose path reproduces the original 2.1 evaluation and omits the extra elastic hold. Use grid_review.py for reviewed exports.

## Evidence and limits

See [65 site measurements](evidence/metrics.json) and [extra checks](evidence/cautions.json). These are numeric records of the larger experiment. The small demo reproduces three sites. Rebuilding the full comparison requires additional data and upstream software outside this package.

* Of 42 natural gaps and 23 artificial masks across four previously studied grids, 61 yielded estimates. 52 passed the original 2.1 checks. The samples touched 670 distinct native blocks against 2,057 in the corresponding padded boxes. This is a logical footprint. Transfers and runtime depend on storage and caching.
* For 10 shared accepted masks on PHerc. 500P2 T2, pooled vertex RMSE was 2.358, 3.239 and 5.097 voxels for CT Mend, tifxyz-gapfill and native VC3D respectively. The methods covered different subsets of the 14 attempted masks. CT Mend passed 12, Gapfill 10, VC3D filled 14. Two CT Mend passes had peak errors above 10 voxels. On one of those, Gapfill refused and VC3D had lower peak error.
* The added screen compares the unchanged estimate with an elastic fit when average edge shortening exceeds 1%. Non-convergence or a peak difference above 10 voxels blocks selection. This post hoc precaution holds three of 23 passed natural gaps on 814 and one of eight on 1447. It misses both large 500P2 errors. See [per-site values](evidence/cautions.json).

A short section cannot establish that a repair stays on the same sheet throughout. No claim is made for recovered words, new unwrapped area or independently confirmed layer identity.
