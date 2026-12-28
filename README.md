# CT Mend

A private research repository for CT-guided repair of small gaps in registered papyrus meshes. CT Mend proposes new coordinates using the surrounding sheet and nearby CT measurements. Inspect sections and compare with an independent elastic fit before saving any repair to a separate mesh.

[Start with the three-hole example](kit/README.md) · [Results on PHerc. 332](kit/holdout.md) · [Paired comparisons](kit/ct-mend-surfaces/evidence/matched.md) · [Transfer a chart between scans](kit/ct-mend-chart-transfer/README.md)

## Verify without downloads

From the repository root, run the following with Python 3.11. It checks the packaged files and recomputes the numerical summaries. It uses only the standard library.

```sh
python3.11 -I -B -S kit/check_delivery.py
```

For the real-data examples, change to `kit/` and follow [the setup and demo instructions](kit/README.md). The first example requires about 88 MB of separately downloaded public data. Use `kit/checked_export.py` for every selected export. Earlier scripts in the research snapshots do not enforce all the current checks.

## Evidence and limits

On one previously unused scroll, PHerc. 332, the primary comparison covered 31 of 32 small artificial holes. Pooled coordinate RMSE was 15.456 µm for CT Mend, 19.174 for tifxyz-gapfill and 25.818 for VC3D. Including the rejected estimate, the corresponding results were 21.724, 25.806 and 27.001 µm. The omitted hole had a CT Mend peak deviation of 199.662 µm and triggered an elastic warning. CT Mend accepted 9 of 16 large holes.

The experiment measures agreement with a transferred reference chart. It cannot establish the physical identity of a layer, the accuracy of a natural repair or the reading of new text.

## Distribution and credits

This repository is private. The [MIT license](LICENSE) applies to the original software in this repository. Data, models and third-party implementations remain subject to their own terms. See the [surface credits](kit/ct-mend-surfaces/ct-mend-grid/NOTICE.md) and [ink evidence credits](kit/ct-mend-surfaces/ct-mend-ink-evidence/NOTICE.md).

The `kit/` directory preserves the 223 files of the validated review build byte-for-byte. Historical references inside the snapshots to a pending license predate the repository license. The nested evidence archives are required by the offline checker. This repository contains no CT volumes, derived scan images, mesh arrays, trained weights or parent repository history.
