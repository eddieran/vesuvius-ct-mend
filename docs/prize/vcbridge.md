# Take a CT Mend repair into VC3D

VC3D's object store expects a canonical surface UUID or a namespace to derive one. CT Mend's historical export uses the directory name as its identity. This bridge gives a screened copy a reproducible UUID, declares its level-zero coordinate frame and tells the reviewer where to look. It creates a new local directory and never opens an existing object store for writing.

## Try the PHerc. 814 example

Run the tiny demonstration from the repository's `kit/README.md`, including the review step. Inspect the sections. Then run these commands **from the repository root**, with the same Python 3.11 environment. Use an unused destination. The tiny plan's ID 3 is specific to that plan.

```sh
P=mend-env/bin/python
G=kit/ct-mend-surfaces/ct-mend-grid
C="$G/outputs/cache/PHerc0814"
M="$C/segments/20250926165636-auto_trace_20250926165636789/mesh/20250926165636-on-20250804134230-9.362um.tifxyz"
V="$C/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr"
"$P" -I -B test_vcbridge.py
"$P" -I -B vcbridge.py "$M" "$V" first-look/review handoff --take 3 --volume-id 20250804134230
(cd handoff && shasum -a 256 -c SHA256SUMS)
```

- Open the same PHerc. 814 volume in a disposable VC3D project and use **Import from Folder** for the surface in `handoff/surfaces/`. Select this directory alone. The sibling `checked/` preserves CT Mend's exact original export and provenance.
- Use `handoff/review.json` to find the surface UUID and `sites[].focus_xyz` in level-zero voxels. Each focus is an actual proposed vertex nearest the patch centroid. The bounding box helps locate neighboring slices. Compare the flattened fibers and adjacent XY and YZ sections against the CT before accepting any edits. A low elastic disagreement cannot establish sheet identity.
- Each plan has its own IDs. Provide all chosen IDs together with `--take`. A refusal or an elastic alert rejects the whole selection. Supply a trusted `--review-sha256` to pin the plan. Do not ingest the same surface twice into one store.

## Optional native store round trip

On a machine with both official executables, set `VC_BIN` to the trusted directory containing `vc_object_ingest` and `vc_object_export`, then run:

```sh
"$P" -I -B vcbridge.py "$M" "$V" first-look/review local-store \
  --take 3 --volume-id 20250804134230 --vc-bin "${VC_BIN:?set VC_BIN}"
```

This requests a fresh `local-store/review.vcobj` with one surface tagged `ct-mend-review`. The bridge checks the ingest report, exports by UUID, and compares XYZ, shape, UUID, scale and frame on readback before publishing the directory. The store contains a surface and no CT. Keep outputs local. Native object provenance can include local paths.

## Scope and checks

The bridge takes registered geometry-only meshes without masks or coordinate bindings. Supply the **volume ID** from the public catalog, distinct from the sample or acquisition ID. Only 14-digit IDs with the corresponding named Zarr are supported. The operator must verify registration. A matching name does not prove it. Stored XYZ uses one unit per base voxel. Grid spacing is separate. A conflicting source declaration stops the handoff.

The checked exporter re-solves against the CT. The bridge independently verifies every proposed point and compares every byte outside the selected holes. It derives a UUID v5 from the volume ID, array shape, grid scale and XYZ digest. Repeated exports of identical geometry in the same frame yield the same ID.

On PHerc. 814 the standard tiny and elastic demonstrations produced two independent candidates with 30 and 35 new vertices. Six other selections were blocked. The official C++ TIFXYZ reader reproduced each packaged XYZ grid and validity mask, with existing vertices preserved. Unit tests simulate the optional object commands. The native object-store executables and the VC3D desktop import have not been exercised in this environment. The tests establish no new reading of text.

The interface follows the pinned upstream [ingestion rules](https://github.com/ScrollPrize/villa/blob/9adb258d71716921549a73e20a0c6a15cc195cf9/vc_object_store/docs/ingestion.md), [coordinate contract](https://github.com/ScrollPrize/villa/blob/9adb258d71716921549a73e20a0c6a15cc195cf9/vc_object_store/docs/transforms.md) and [export flags](https://github.com/ScrollPrize/villa/blob/9adb258d71716921549a73e20a0c6a15cc195cf9/vc_object_store/apps/vc_object_export.cpp). See the [VC3D tutorial](https://scrollprize.org/tutorial_VC3D) for visual checks. Data credit goes to Giorgio Angelotti et al. and the Vesuvius Challenge. See the [data terms](https://scrollprize.org/data).
