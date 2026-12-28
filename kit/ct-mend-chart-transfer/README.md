# CT Mend supplement | Reuse a TIFXYZ surface on another scan

Convert a geometry-only TIFXYZ chart from the fixed volume of a published registration to the moving volume. This can save tracing the same sheet again. Missing vertices stay missing. The converter does not fill holes, find ink or certify the physical layer. Inspect registration on the destination scan before using the result. This is an independent preprocessing tool. Check grid pitch before handing a transferred chart to any repair solver.

## Offline check

Unpack and enter the ct-mend-chart-transfer folder. The tested environment uses Python 3.11.18 and the versions in requirements.txt. Use a new virtual environment and run the following commands in a POSIX shell.

```sh
shasum -a 256 -c SHA256SUMS
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -I -B test_chart_transfer.py
```

The five synthetic tests require no scroll files. They exercise a known inverse field, empty vertices, identity checks, malformed models and registration direction. The tool runs offline after package installation. It reads no CT chunks.

## Reproduce the PHerc. 1667 w011 control

Use the [official open-data catalogue](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/) and check the [project's data terms](https://scrollprize.org/data) for permitted use. Place the following objects from the vesuvius-challenge-open-data bucket under a directory named data, preserving their keys. Set the three variables below for the corresponding directories and file. You need only meta.json, x.tif, y.tif and z.tif under the source, .zattrs and 0/.zarray under the destination volume, and the transform JSON itself. Keep hidden files. No CT voxels, surfaces or transformations are bundled.

```sh
src=data/PHerc1667/segments/20260108140509-w011_20260108140509268_flatboi/mesh/20260108140509-on-20231117161658-7.91um.tifxyz
vol=data/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr
fit=data/PHerc1667/transforms/20251217075048-to-20231117161658-r2/fit/transform.json
.venv/bin/python -I -B chart_transfer.py "$src" "$vol" "$fit" w011-new.tifxyz \
  --from-id 20231117161658 --to-id 20251217075048 \
  --source-um 7.91 --target-um 2.399 \
  --sha256 2936b1cbf903ad32ee555d578560222b3324a14cb35462c5468147760c715578
```

The JSON printed on success should report 109,132 valid vertices. Our control reproduced the published w011 T2 chart at all valid vertices and preserved the mask. The reference XYZ digest is `ccc413b5f468d3523e4fa3a056b12658ebbf12be73498030ce8c5aacd6ec7058`, computed over the full row-major H × W × 3 little-endian float32 array, including missing vertices. Different math libraries can round differently. Check pointwise differences if the digest disagrees. TIFF container checksums need not equal those of the public reference.

## Constraints and provenance

- Use a new .tifxyz path in an existing directory. Output contains a new UUID, updated bounding box, scale and XYZ planes. No attributes, labels or existing repair metadata are transferred. Keep only the original four files in the input directory. The planes must be single-channel float32 TIFFs with top-left orientation. Missing points must have three values of −1.
- Supply the SHA-256 for the precise revision from a trusted record. The directory name encodes the published moving-to-fixed direction. It must be preserved if the record omits moving_volume. Inputs go in the inverse direction. A renamed directory or a locally computed digest alone cannot establish provenance.
- Match the chart's declared scan ID with the catalogue. For unnamed old charts use --source-manifest with a trusted sha256sum list of the four source files and independently confirm that the list belongs to the correct scan. The optional --allow-unidentified-source bypasses missing identity only and marks the result unverified. It cannot override a conflicting ID.
- Supported input is schema 1.3.0, affine12 plus a stored inverse thin-plate spline with negative-distance kernel, and native ZYX uint8 uncompressed Zarr v2 headers with scale 1. In XYZ voxel coordinates apply the inverse matrix and add the inverse residual evaluated at normalized fixed points. Pixel scale is multiplied by target spacing divided by source spacing. There is no pyramid shift.
- The control tests implementation agreement with a published mapping. Both can have registration error. Check the same slice and nearby layers in the target CT. Data and registrations are credited to the Vesuvius Challenge contributors, including Giorgio Angelotti et al., and EduceLab-Scrolls, EduceLab at the University of Kentucky, [Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084). Follow the terms of each input separately.
