# Local ink windows for CT Mend

Check a proposed papyrus patch against its registered CT before exporting a larger area. The command samples the sheet along its normals and produces a 28-layer surface volume, a 128 × 128 ink-response map in local mesh coordinates and a second map showing what an isolated patch would have produced. It uses the released ink_9um model. No training, labels, remote requests or modification of meshes occur during inference.

## Install

Verify the original `ct-mend-surfaces.zip` (SHA-256 `de6b1de4601ce46e6044b840c483d1f8c854b1c336d8aa60339dc15314483c8f`). Extract it to a fresh directory. Verify its SHA256SUMS before extracting this optional ZIP into the same parent directory. Stop on any filename collision. The optional Arc tool can be installed alongside it. No images, model weights or CT blocks are included here.

From the resulting `ct-mend-surfaces/` directory, use the same Python 3.11 environment for both dependency lists.

```sh
python3.11 -m venv .window-env
PY=.window-env/bin/python
"$PY" -m pip install -r ct-mend-grid/requirements-repair.txt -r ct-mend-ink-evidence/requirements.txt
"$PY" -I -B test_ink_window.py
```

## Reproduce the intact w035 example

Observe the [Vesuvius Challenge data terms](https://scrollprize.org/data) and [model card](https://huggingface.co/scrollprize/ink_9um) before obtaining files. The following optional commands need network access, curl and shasum. They use a new local data directory. The list includes the four geometry files, two Zarr headers and exactly 14 L0 blocks. The reader does not silently substitute zero for a missing block.

```sh
(
 set -eu
 mkdir window-example
 cd window-example
 root=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
 while read -r digest key; do
   curl --create-dirs --fail --location --retry 3 -o "$key" "$root/$key"
 done < ../w035-public.sha256
 shasum -a 256 -c ../w035-public.sha256
 curl --fail --location --retry 3 -o seed42.pth https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-020000.pth
 echo 'c72023e13ea466fe1e579ed012eb209b909d79b501b7e1839a27c58ee6f5c6e4  seed42.pth' | shasum -a 256 -c -
)
```

Set `MESH` and `VOLUME` as below. Keep the original directory names. Use a fresh output directory outside the inputs.

```sh
MESH=window-example/PHerc0139/segments/20260317000000-w035_2026031718/mesh/20260317000000-on-20250728140407-9.362um.tifxyz
VOLUME=window-example/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr
"$PY" -I -B ink_window.py "$MESH" "$VOLUME" window-example/seed42.pth result --yx 2432 512
(cd result && shasum -a 256 -c manifest.sha256)
```

In our reference CPU run, 8,070 pixels crossed the 0.5 threshold in isolation and 8,283 in the overlap result. Of the 16,384 positions, 2,079 lost and 2,292 gained a positive decision. These full-window counts are separate from the smaller scoring masks in the studies below.

Use the same command on a CT Mend export with its own registered scan and interior Y X origin. Both coordinates are multiples of 128 in the local surface raster. The mesh must have scale 0.05 in both axes and all 17 × 17 surrounding nodes must be valid. The CT must be a registered uint8 ZYX Zarr v2 L0 with uncompressed, slash-separated 128-cube blocks. Compatible headers alone cannot establish alignment. Check registration and the original XY sections first. A mesh targeting another scan or a changed block shared with a repair record causes an error when detected.

## Read the output

- `stack.npy` is uint8 [28,256,256] including a 64-pixel halo. Normal offsets range from −13.5 to +13.5 L0 voxels. The score maps start at the specified origin. Layers 6 through 22 inclusive are used in their stored order.
- `blend.npy` and `single.npy` are float32 [128,128]. Use the arrays for thresholds. The PNGs round scores to the nearest level on a 0–255 scale. Nine 128-square inferences at stride 64 contribute four scores to each central pixel. The symmetric Hann product is normalized to unit peak and floored at 0.001. Per-patch normalization follows the [reference pipeline](https://github.com/ScrollPrize/villa/tree/9adb258d71716921549a73e20a0c6a15cc195cf9/vesuvius/src/vesuvius/ink_detection).
- `flips.png` uses 0, 127 and 255 for unchanged, lost and gained positives at 0.5 going from isolated to blended inference. `coverage.png` uses the same levels for neither, one or both positive. Neither file encodes certainty of ink. `report.json` records hashes, origin, counts and processing details. CPU kernels can differ between platforms.

## What was checked

In [24 PHerc. 139 windows](window-24.json), four methods filled the same 5 × 5 missing-node squares. With identical context for each repair and its intact reference, threshold differences covered 8.63% of the affected area for CT Mend 2.1, 7.70% for Arc, 8.40% for tifxyz-gapfill and 7.57% for VC3D InpaintSurface. Arc had the smallest mean absolute score change and coordinate RMSE, yet 68.92% of the central area still changed in window 20. These are stability comparisons. Only windows 6 and 7 had applicable binary annotation, and all 1,398 marked positives were in window 6.

The [second w035 region](window-36.json) contains 36 interior windows from an earlier 1024² trial. Local fusion reproduced the original sliding scores exactly for all four inputs. Only eight windows had any supervision. On the intact surface, recall rose from 73.17% to 91.19% while false positives rose from 1,024 to 1,382. Four adjacent windows held all positives. Excluding window 2 reduced the pooled F0.5 gain from 0.0354 to 0.00027. Gapfill had the highest pooled F0.5 in this region. This check is retrospective and overlaps the model's training family. It does not validate a new reading or identify the correct physical sheet.

Data credit goes to Giorgio Angelotti et al. and the Vesuvius Challenge (CC BY-NC 4.0). These numerical records describe local processing of released data. Private review copy.
