# From local surface repair to ink predictions on PHerc. 139

27 December 2026. Development study. This exact w035 area and the official model have been used previously. The annotations may reflect earlier ink models. The dated alignment has been superseded. This experiment measures the effect of a local repair under one fixed model and historical alignment. It cannot validate new text, generalization to another scroll, or overall legibility.

## Frozen inputs

Use the already defined w035 1024 × 1024 ROI in the 9.362 µm scan, rows [2432,3456), columns [2048,3072). The TIFXYZ and 28-layer archive target volume 20250728140407. Use knot rows 130, 147, 164 and columns 111, 128, 145. Cycle disc5, gap3, square3 using (row index + column index) mod 3. Nine jointly erased holes contain 633 vertices. The middle shape transfers the outline of a real gap. All nine holes here are artificial. The support rings never contain a hidden coordinate from another slot. No site may be replaced. Keep every site even on failure.

## Predictions

Verify the reviewed solver ZIP and pinned CT blocks. Materialize a scratch tree with only the masked grid, selected raw CT, fixed model, checksummed source and comparison code. Solver inputs exclude the original grid, official surface stack, any previous outputs and annotations. Run 2.1 without changing the export criteria. Compare its numerical predictions with native VC3D InpaintSurface on the entire masked ROI, original tifxyz-gapfill (four rings) and its own directional prior before using CT. Apply all nine predictions at once per method. If any method cannot produce a complete numerical set, stop that method before ink inference. Keep its availability record. Analyze refusals separately. A finite refused proposal is a diagnostic only.

Render 64 aligned 128 × 128 tiles with the same bilinear XYZ, nearest-vertex normal, fused float32 rasterization and intensity truncation used for the archived w035 reconstruction. No inpainting of absent CT. Predict on zero-based layers 6–22 with the original seed42 ink_9um model, normalization, stride 64 and Hann aggregation. Keep the forward order, with no rescaling of scores. Seal every prediction and decision before opening intact XYZ, the published stack, any previous ink output or the official supervision and ink layers.

## Scoring

The primary region consists of pixels whose nearest knot was removed, fixed geometrically before inference. Half-pixel centers map by (pixel+0.5) × 0.05. This gives 400 pixels per vertex. Report supervised counts, TP, FP, FN, TN and pooled F0.5 at threshold 0.5 on the gap cores common to the three tools' quality decisions. Also report every numerical core, own exports, each pairwise shared subset, each slot and the full ROI as a sensitivity check. The full ROI includes untouched pixels. Simultaneous gaps and overlapping inference tiles induce dependence. No per-pixel statistical tests. A missing denominator is undefined.

Compare the 28-layer unmasked reconstruction byte-for-byte with the official archive. Check the frozen original inference and separately measure absolute score change and threshold flips against that unmasked reference. A match to an ink detector is distinct from a match to the partial public annotations. A decrease in XYZ error need not imply a better stroke score. No adjustment of the masks, threshold, model, order or algorithm after reading the outcomes.

See [existing input and model protocol](../protocol.md). Data credit Giorgio Angelotti et al., [Vesuvius Challenge CT Scans of Herculaneum Papyri](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Cropped, masked, locally repaired and re-rendered for research. Model and reference licenses remain separate. No upload or publication.
