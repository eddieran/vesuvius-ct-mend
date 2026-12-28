# CT Mend | Private December review

The proposed contribution is a small-hole repair tool for registered papyrus meshes. All files from the original base kit and both extensions are already here. Skip any further archive extraction steps in individual guides. Publication and licensing remain undecided. Begin with the [draft contribution](progress-draft.md).

## Check the evidence locally

From this directory on a system with Python 3.11, run the commands below. They use the standard library and no Internet connection. The combined checksum list covers every bundled file apart from itself. Verify the ZIP digest separately before extraction. The original SHA256SUMS files cover their original components.

```sh
python3.11 -I -B check_windows.py
python3.11 -I -B check_entry.py
python3.11 -I -B check_matched.py
```

## Try the workflow

1. Start with the [surface demonstration](README.md). Use PHerc. 814 gap 27 and the warning on 1447 gap 05. Inspect the same line on flattened CT and XY. The demo uses public scan data obtained separately. Keep the new output directory outside this package.
2. For your own registered geometry-only TIFXYZ and uncompressed Zarr v2 L0, follow the [repair guide](ct-mend-grid/README.md). Inspect the original scan before selecting a proposal. The original coordinate reference may itself be inaccurate. No method here establishes sheet identity.
3. [Arc](ARC.md) is optional. Try it separately on a supported 0.05 grid. A smoother result alone cannot justify accepting a repair.
4. [Local ink windows](INK-WINDOW.md) includes a 20-file public input list for PHerc. 139 and the exact model identifier. Start with that intact example. On a completed mesh, choose an interior origin and supply its own registered scan. Review the full stack, the single patch and the overlapping response. The model can both add spurious responses and miss ink.

The two trial JSON files are numerical evidence. The 24 masked locations and the 36 windows from one other region have different conditions. Window IDs start at 1 within each set. Do not pool these windows or infer a reading from agreement with the intact mesh. The package contains no CT blocks, derived scan images, weights, personal contact details or repository history.
