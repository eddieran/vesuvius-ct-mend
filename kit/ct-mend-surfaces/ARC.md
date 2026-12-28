# Arc · optional local adjustment for CT Mend 2.1

Private research copy. Keep the original surface package and its checksums.
Extract `ct-mend-surfaces.zip` into a fresh parent directory. Verify the main
package there, then extract `ct-mend-arc.zip` into **the same parent**. Both
archives use the `ct-mend-surfaces/` prefix. The extension adds this guide,
`arc_edit.py`, `arc_adjust.py`, `ridge_transport.py` and `test_arc_edit.py`.
Stop if extraction asks to replace existing files. The main package's
`SHA256SUMS` covers only the original files. Check the separate extension
archive digest before extraction.

## Check the installation

Run from `ct-mend-surfaces/` with the Python 3.11 environment described in the
[grid guide](ct-mend-grid/README.md). The extension uses the same dependencies.
The tests create synthetic meshes and small local scan blocks.

```sh
PY=ct-mend-grid/.venv/bin/python
"$PY" -I -B test_arc_edit.py -v
```

## Inspect a local plan

Use a geometry-only TIFXYZ mesh with a symmetric scale of 0.05, nominally
20 voxels per edge, and its registered L0 scan. The scan must be a local,
uncompressed Zarr v2 uint8 array in ZYX order. Preserve the original mesh,
scan and review directory. No data are included in this extension.

Set `MESH` and `VOLUME` to the input paths. For an existing CT Mend 2.1 plan,
set `REVIEW` to its directory and skip the first two lines.

```sh
REVIEW=review
"$PY" -B ct-mend-grid/grid_mend.py plan "$MESH" "$VOLUME" "$REVIEW"
"$PY" -I -B arc_edit.py eligible "$MESH" "$REVIEW"
```

The list keeps original passes with four intact rings and no elastic review
warning. IDs belong to the specific plan. Check the source geometry, sheet
continuity and adjacent scan sections before choosing an ID. An empty list
means there is nothing to export.

## Make a separate candidate

Set `ID` to a reviewed number from the list. Give a fresh destination outside
the input directories. Multiple IDs may follow `--take`, separated by spaces.

```sh
"$PY" -I -B arc_edit.py compose "$MESH" "$VOLUME" "$REVIEW" candidate.tifxyz --take "$ID"
```

The command reproduces each original repair and checks the scan blocks.
It uses visible bends and local edge lengths to adjust the selected vertices.
Every hole uses the original gapped mesh. A failed safety check can leave
the original 2.1 proposal in place. Check `fallback_ids` in `repair.json`.
The reported `max_move` measures displacement from the original proposal in
L0 voxels. It cannot measure accuracy at a natural gap.

Use this copy for comparison. Reinspect both candidates against the scan.
Fold continuity can fail where a crease turns or ends inside a gap. Some
lower-curvature checks worsened during development. Neither sheet identity
nor text recovery is established. The original [data and code notices](ct-mend-grid/NOTICE.md)
still apply.
