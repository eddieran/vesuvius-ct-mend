# Does the ink result survive a change of region?

PHerc. 139 · w035 · 28 December 2026 · [Axial plan](inkplus-plan.md) · [Diagonal extension](inkplus-corners-plan.md) · [Visual audit plan](inkplus-review-plan.md) · [Site counts and sensitivity](inkplus.json)

**On the annotated parts of two new regions, CT Mend scored above a thin plate on both pixel and run F0.5. Its ranking against VC3D changed by region.** The blend of 90% plate and 10% CT Mend had the lowest geometric RMSE across the eight regions, but lower ink scores than CT Mend alone.

## Results

All 264 new numerical repairs passed the base CT Mend checks. The eight new regions cover 2,640,000 core pixels. Only the north and northwest blocks had supervised sites, 21 in total with 13 containing ink. There were 137,426 supervised pixels, of which 48,189 were positive. The run test had 205,355 supervised runs, including 61,473 positive runs. All methods used the same support.

| Method | Pixel F0.5 | Run F0.5 | Pixels differing from intact out of 2,640,000 | XYZ RMSE in voxels |
|---|---:|---:|---:|---:|
| CT Mend 2.1 | 0.79488 | 0.75897 | 158,531 | 1.49959 |
| VC3D InpaintSurface | 0.79498 | 0.75433 | 171,384 | 1.83136 |
| Thin plate | 0.78248 | 0.73833 | 152,401 | 1.49260 |
| 90% plate, 10% CT Mend | 0.78253 | 0.73531 | 146,782 | 1.43974 |
| Median interruption | 0.05948 | 0.00000 | 462,222 | — |
| Intact control | 0.76662 | 0.72004 | — | — |

CT Mend recovered 37,324 supervised ink pixels with 9,323 false positives. VC3D recovered 35,492 with 8,267 false positives. The intact control had 37,930 true positives and 11,869 false positives. The higher F0.5 relative to the intact control partly reflects fewer false positives and cannot establish that a repair improves the physical chart. The geometric comparison uses all 6,600 missing vertices. The blend reduced geometric RMSE by 3.54% relative to the thin plate. The study used a 20-voxel native grid, separate from the dense ATLAS experiment.

| Subset | All sites | Labelled | Positive sites | Supervised pixels | CT Mend / VC3D / plate pixel F0.5 | CT Mend / VC3D / plate run F0.5 |
|---|---:|---:|---:|---:|---|---|
| Four axial blocks | 120 | 11 | 8 | 71,917 | 0.81821 / 0.84010 / 0.80616 | 0.80503 / 0.83122 / 0.78948 |
| Four diagonal blocks | 144 | 10 | 5 | 65,509 | 0.75843 / 0.73263 / 0.74522 | 0.68265 / 0.65035 / 0.65347 |
| Revisited centre only | 25 | 6 | 2 | 25,491 | 0.90241 / 0.89584 / 0.90487 | 0.84625 / 0.83705 / 0.85063 |

Six of eight new regions have no direct ink scores. Removing each new block in turn gave a CT Mend minus VC3D pixel F0.5 difference from −0.02189 to +0.02580 and a run difference from −0.02619 to +0.03231. Against the plate, the corresponding differences were +0.01205 to +0.01321 and +0.01556 to +0.02918. Two supervised regions are insufficient to establish consistent superiority.

## Scope

We sampled neighbouring parts of a known scroll in the detector's training family. There are four axial neighbours of a previously studied region, then four diagonals added while the first predictions were running. Both site lists were fixed before opening new annotation pixels. The old centre contributes a further 25 sites for comparison and is excluded from every new-region aggregate. The centre has a different hole pattern and context from the [original test](ink.md). These figures cannot be pooled with that test.

## Procedure

Take the historical w035 TIFXYZ grid on the original 9.362 µm CT volume 20250728140407. Centre a local 11 × 11 chart at each registered site. Hide its middle 5 × 5 points, retain two adjacent rings for all four solvers and keep the outer ring as context for CT sampling. Export no meshes. Measure geometric discrepancy against the withheld coordinates in native voxels. This tests agreement with a trace. It cannot identify a physical sheet.

Each method gets a fresh 128² tile on a grid centred at the sampled vertex. For this experiment only, calculate local raster coordinates as 5 + (pixel index − 63.5) / 20. Use the established bilinear frame, centred normals and 17 middle CT layers with the same frozen [seed42 model](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1). Each tile has a separate normalization and a single network pass. This small-window setting differs from the earlier Hann-blended sliding windows. The median comparison removes all 16,000 of 16,384 rays influenced by the mask or its normal stencil. Only 384 unaffected samples per layer remain. Such a severe interruption gives a weak control.

Predictions are sealed before recomputing intact control maps. The evaluation reads both cohorts only after verifying their prediction and intact-control archives. The official 20260918 inklabels and supervision rasters share the tested registration. Unknown pixels receive no negative credit. Tile cores cover 100² disjoint pixels nearest the erased vertices. Count TP, FP, FN and TN at a fixed threshold ≥ 0.5. Pool counts before evaluating F0.5 = 5TP / (5TP + 4FP + FN). A positive run requires all 21 pixels on a horizontal or vertical line to be positive. Require full supervision for each run. The run statistic weights thick, straight strokes and adjacent runs overlap. The threshold discrepancy diagnostic uses all new core pixels, even without annotations, and takes the intact detector prediction as a reference.

These are simulated mesh gaps in a real CT scan. Nearby sites are correlated. Scores measure detector response and annotation agreement. They cannot establish recovery of new letters, legibility of a passage or transfer to another scroll. The public w043 ink annotations found on S3 refer to the 2.399 µm scan, so no transfer of labels to the 9.362 µm chart was assumed.

## Visual audit

After replay, open `outputs/qa/inkplus01/review/index.html` inside the working copy. The page contains 120 pairs from the axial subset, including empty predictions. For each direction the method on side A is CT Mend in 15 cases and VC3D in 15. The page contains no method mapping, geographic identifier per tile or supervision. It accepts an exported partial JSON file to resume. After all 120 choices, save the file and open the answer page to compare preferences and annotated masks. The separate local answer document is available on disk. Blinding relies on the reviewer following the protocol. There is no human preference estimate yet.

## Check the reported counts

From the public repository root, run this command with Python 3.11. It needs only the standard library. It validates the site sequence, matched denominators, pooled scores and leave-one-block-out results.

```sh
python3.11 -B -I -S evidence/ink/prize_inkplus_score.py --check evidence/ink/inkplus.json
```

The reference experiment reproduced all 3,468 confusion matrices using a second implementation of the sliding windows. This calculation uses the private, locally computed predictions and the public labels. The command above checks arithmetic from released counts only.

## Prepare a fresh replay

The kit contains the registered w035 [ink workflow](ink.md), the grid solver and its dependencies. The instructions below copy the original modules into a fresh working directory to keep the public snapshot unchanged. Bash or zsh, Node.js for the interface tests, Python 3.11, curl with parallel transfer support, a C++ toolchain and several GB of free space are required. The C++ driver is the only extra compiled component. Follow the compiler step of the [native comparison](../atlas/vc-native.md) using the pinned source and dependencies. The ATLAS data run is unnecessary. Build your own trusted executable at `evidence/atlas/inpaint` with an absolute dependency prefix so it can be copied. If the build uses an executable-relative search path, preserve the matching dependency directory beside the copy.

```bash
set -e
repo="$PWD"
S=kit/ct-mend-surfaces
G="$S/ct-mend-grid"
L="$(mktemp -d)/lab"
cp -R "$S/ct-mend-ink-evidence" "$L"
cp "$G"/{ct_mend,strain_mend,grid_mend,grid_review,natural_sites,registered_grid,tile_support}.py "$L/"
cp "$S/spring_review.py" evidence/ink/prize_ink.py evidence/ink/prize_inkplus*.py evidence/ink/test_prize_inkplus.py "$L/"
mkdir -p "$L/docs/prize" "$L/outputs/qa/vcalt01"
cp evidence/ink/inkplus*plan.md "$L/docs/prize/"
cp evidence/atlas/inpaint "$L/outputs/qa/vcalt01/"
cd "$L"
python3.11 -m venv .venv
P=.venv/bin/python
"$P" -m pip install -r requirements.txt -r requirements-repair.txt
"$P" -B test_prize_inkplus.py
```

The worker defaults to the SHA-256 of the original macOS arm64 executable. A different compiler or host will normally produce different bytes. Only for a trusted driver built locally from the verified source, explicitly set `CT_MEND_LOCAL_INPAINT_SHA256` to its expected 64-character lowercase hexadecimal digest before inference. The worker checks the file against that value and records the actual digest in each stage’s versions.json. Leave the variable unset to enforce the original build. Never accept a digest supplied by an untrusted binary distributor.

The following commands continue in that same shell. The first command downloads the registered public CT subset, mesh, and detector checkpoint. Both subsequent data steps fetch any remaining raw chunks from the official S3 bucket. After the registered bootstrap, a clean cache needs 771 axial and 773 additional diagonal chunks at 2 MiB each. The original run already had more data cached and downloaded only 668 and 689. The replay checks both complete sets against the fixed SHA-256 values of the sampling plans and the CT ledgers. Keep the label download after both prediction stages.

```bash
"$P" -B -c 'import ink_bridge_run as b; b.registered(True)'
"$P" -B prize_inkplus_data.py
"$P" -B prize_inkplus_corners.py
"$P" -B prize_inkplus_run.py --pilot
"$P" -B prize_inkplus_run.py
"$P" -B prize_inkplus_diagonal.py
"$P" -B -c 'from sources import ROOT, prepare, supervision; prepare(supervision(), ROOT / "audit.sha256", True)'
"$P" -B prize_inkplus_score.py
"$P" -B test_prize_inkplus.py --archive
"$P" -B prize_inkplus_review.py
"$P" -B - "$repo/evidence/ink/inkplus.json" <<'CHECK'
import json, sys
from pathlib import Path
recorded = json.loads(Path(sys.argv[1]).read_text())
measured = json.loads(Path("docs/prize/inkplus.json").read_text())
for cohort in ("axial", "diagonal"):
    for scope in ("pixels", "runs21"):
        def counts(report):
            return [r[scope] for r in report[cohort]["rows"]]
        print(cohort, scope, "identical per-site counts", counts(measured) == counts(recorded))
CHECK
```

Keep the measurement destination empty before the first run. Existing sealed outputs are checked on repeat. For a fresh inference use a separate working copy. The public adapter changes the input checks, download budget and handling of local executable fingerprints. Its code seals will differ from the research copy. Machine and library differences can also change numerical predictions. We verified an isolated copy of the kit offline with the pre-existing public inputs, including the 12 unit tests, plan digests and both input ledgers. Both staged masked arrays matched the original fingerprints in a dry run stopped immediately before inference. We have not performed a clean network installation or repeated the full inference with the public adapter.

Public data credit to Giorgio Angelotti et al., [Vesuvius Challenge CT Scans of Herculaneum Papyri](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Cropped, masked and rendered locally for research. CT, meshes, model weights, annotation arrays and visual audit files stay local.
