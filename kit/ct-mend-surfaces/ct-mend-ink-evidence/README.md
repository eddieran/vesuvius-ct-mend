# CT Mend · From a damaged grid to the ink response

Private review copy · 27 December 2026 · PHerc. 139 · 9.362 µm per voxel

This package tests whether a small local repair preserves an ink detector’s response. It also provides a short CT renderer check for another segment of the same scroll. No text is claimed. See NOTICE.md for attribution and separate terms. The author has not decided on a software license or public release.

## What changed

A fixed half-pixel origin silently shifts a raster when the number of grid nodes divided by the internal scale is fractional. The renderer now computes each axis from its grid center and integer canvas center. It matches the public T2 volumes on 64 interior w035 tiles and 12 w043 tiles, 34,865,152 bytes in total. Four w035 tiles informed this correction after the initial aggregate mismatch was known. The w043 test reused all twelve coordinates in the older curvature plan. Predictions were sealed before opening the new w043 reference pixels. Both segments belong to one physical scroll. We corrected our own sampler.

We then compared CT Mend, tifxyz-gapfill, the native VC3D InpaintSurface routine and a direction-only prior. Nine artificial holes covered 633 vertices per registration. Geometry was predicted on a jointly masked grid before scoring. The T2 adapter keeps the actual step and the original solver. The nested export CLI remains restricted to scale 0.05. The detector, threshold and evaluation masks stayed fixed across the two T2 renders.

| Method | T2 node RMSE in voxels | T2 threshold changes over 265,814 core pixels | Older grid stroke F0.5 |
|---|---:|---:|---:|
| CT Mend 2.1 | 1.581 | 17,223 | 0.9148 |
| tifxyz-gapfill | 2.345 | 27,359 | 0.9409 |
| VC3D | 4.512 | 35,852 | 0.8866 |
| Direction prior | 2.321 | 22,329 | 0.9055 |

Changes are relative to inference on the unmodified mesh. T2 has no aligned ink supervision here. On the old registration, supervised pixels occurred in only two holes and 8,280 of 8,304 positive pixels came from one hole. PHerc. 139 is in the detector training family. None of these counts establish a gain in reading accuracy. In a separate matched 12-hole comparison on MAN5 and MANBp, CT Mend had lower pooled RMSE than Gapfill but passed two holes with peak errors above ten voxels versus one for Gapfill.

## 1 · Check the numbers without any installation

Use Python 3.11 or later from this directory.

```sh
python3 -I -S -B check_ink_evidence.py
python3 -B -m unittest test_check_ink_evidence
```

This recomputes aggregates from numeric records and checks file hashes. The three w035 runs in evidence are the old registration, initial T2 and corrected T2. The w043 file contains per-tile counts. Supplementary MAN5, MANBp and earlier missing-chunk results are in peer-support-30 and support-backfill-21. The main numeric check covers the two PHerc. 139 segments. File lists under evidence describe original arrays, which are excluded. The unchanged previous toolkit ZIP is in outputs/ct-mend-sampling. Unpack that inner ZIP separately to review the original CT Mend CLI.

## 2 · Replay the w043 renderer without a model or Docker

Use Python 3.11, curl and an empty virtual environment. Only the explicit online option fetches pinned data during replay. The initial w043 cache needs about 208 MB. The run checks the original prediction hashes before opening the reference images. Repeating with the verify option uses temporary storage and the local cache.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-repair.txt
python replay_w043.py --online
python replay_w043.py --verify
```

Expect zero differences for the centered sampler and 4,272,293 differences for the fixed half-pixel control. The two methods share the surface interpolation, nearest-node normals, CT interpolation and quantization. Render a valid interior crop locally with replay_w043.render_tile. Pass a float32 XYZ grid, canvas height and width, grid scales in row and column order, a 128-aligned origin, and the root of a compatible raw CT Zarr volume. This function implements one archive convention. It rejects missing support and unsupported volume formats.

## 3 · Run the full w035 study

Use a local Docker engine, a filesystem with symlinks and a CPU build of PyTorch. The original run used Python 3.11 on Apple silicon with four inference threads. Build the pinned comparison image once. Building and installing dependencies require network access. To replay without network, provision the exact image, outputs/cache and outputs/refs first, then omit the online flag. Allow several GB for software, image, cache, arrays and temporary files.

```sh
python -m pip install -r requirements.txt -r requirements-repair.txt
python -m native.build
python -B -m unittest test_ink_bridge test_ink_center test_w035_sections
python -B replay_ink.py --online
python -B ink_bridge_gallery.py outputs/ink-bridge-view --extra-t2 outputs/ink-bridge-centered
python -B w035_sections.py outputs/w035-sections
```

The driver seals each run before opening controls. It verifies completed checkpoints when resumed. If interrupted mid-stage, preserve the partial run and start from a fresh extraction. The historical T2 scripts enforce the original prediction lock. The driver checks its own T2 prediction seal and binds both correction stages to that seal in memory. It records whether that seal equals the original and exits with an error on differences, including numerical differences across platforms. Inspect outputs/comparison.json. Docker build dependencies, library versions, CPU behavior and availability of superseded public objects may affect fresh replays. No independent cold installation is claimed.

Open outputs/w035-sections/index.html to compare surface texture and the CT slice through each gap. The top row averages layers 12 through 15, zero-based. The bottom row shows one native XY slice with intersections of the intact and repaired grids. A single slice cannot establish sheet identity. The generated ink gallery also opens offline. Links in archived lab notes refer to the original workspace or regenerated files. Use the numeric files in evidence for the recorded values. Neither CT, mesh images, pixel masks, model weights nor per-pixel predictions are distributed.

Data credit Giorgio Angelotti et al., [Vesuvius Challenge CT Scans of Herculaneum Papyri](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Changes include cropping, artificial holes, repair, rendering and measurement. The [official ink model](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1) and the upstream solvers retain their own terms. Renderer references are linked in docs/ink-bridge/centered.md.
