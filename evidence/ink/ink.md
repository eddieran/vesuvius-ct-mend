# Does filling a mesh gap preserve predicted ink?

**Repair helped the detector recover annotated pixels in this crop.** The three geometric repairs scored well above both blank-raster controls. Their relative ordering is sensitive to the chosen holes. We cannot infer a gain in readable letters.

[Protocol](ink-plan.md) · [Counts, sensitivity and run fingerprints](ink.json)

## Results

PHerc. 139, w035, one 1024² region, 25 simultaneous artificial gaps on a real CT scan. All three methods filled every gap. The two solvers with quality checks accepted all 25. VC3D was counted when it filled a gap. Four cores had supervision, three contained annotated ink. Of 250,000 core pixels, 35,325 were supervised and 11,275 were positive. We evaluated 55,175 overlapping horizontal or vertical runs with full supervision, including 13,914 all-ink runs.

| Input | Pixel TP | FP | FN | Pixel F0.5 | Run F0.5 |
|---|---:|---:|---:|---:|---:|
| Missing rays set to zero | 30 | 0 | 11,245 | 0.0132 | 0.0000 |
| Missing rays set to layer median | 366 | 21 | 10,909 | 0.1427 | 0.0146 |
| CT Mend 2.1 | 9,348 | 1,338 | 1,927 | 0.8653 | 0.8285 |
| tifxyz-gapfill | 9,062 | 1,420 | 2,213 | 0.8516 | 0.8116 |
| VC3D InpaintSurface | 9,442 | 1,440 | 1,833 | 0.8614 | 0.8256 |
| Intact mesh | 9,388 | 1,718 | 1,887 | 0.8427 | 0.7988 |

CT Mend recovered 10,900 positive runs with 2,066 false positives. VC3D recovered more runs (11,024) and had more false positives (2,189). F0.5 weights precision more than recall. Dropping one supervised core at a time put CT Mend's pixel F0.5 difference against VC3D between −0.00349 and +0.00960. The difference against Gapfill ranged from +0.00144 to +0.02196. Including all 116,314 supervised pixels across the crop gave pixel F0.5 of 0.8620, 0.8608 and 0.8615 for CT Mend, Gapfill and VC3D. Whole-crop run F0.5 marginally favoured VC3D (0.83906 vs 0.83900 for CT Mend).

## Interpretation and method

The model saw this scroll family in training. The older alignment has been superseded. Public annotations may partly reflect previous models. We knew aggregate scores from prior experiments on this region. In a previous nine-gap test on the same region, Gapfill had the highest pixel F0.5. Scores above the intact baseline can result from changes in the balance between missed ink and false positives. These observations do not establish better geometry, generalisation to other scrolls, or reading accuracy.

1. Crop rows [2432,3456) and columns [2048,3072) on the historical w035 chart. Hide the 625 vertices specified in the protocol. Supply only the masked chart, pinned CT blocks, frozen model and code to the worker. Compute repairs without labels. Render each 28-layer stack from the raw CT.
2. Simulate two ways to handle an incomplete raster. Mark each ray touching a missing bilinear position or centred-difference normal. Replace its values across all layers with zero or each layer's median over the remaining rays. All three repairs agree byte-for-byte outside the 460,000 interrupted rays. These controls simulate data loss. They do not describe a particular editor's default behaviour.
3. Score layers 6 through 22 inclusive with the [official seed42 model](https://huggingface.co/scrollprize/ink_9um/tree/7109667e2607db1b90c37c8b09cb876ea7fe7bb1), 225 overlapping windows per input and threshold 0.5. Seal predictions before reading intact controls or labels. Evaluate the published supervision mask only.
4. Test individual pixels and straight runs of 21 pixels spanning one mesh pitch. A positive run needs 21 positives with no interruption. Use the same test on predictions and labels. Compute 5TP / (5TP + 4FP + FN). The JSON count order is TP, FP, FN, TN. Site IDs are one-based in row-major order. The decision flags refer to CT Mend, Gapfill and VC3D in that order. Each sensitivity triple gives the number of defined comparisons, minimum difference and maximum difference.

On the original machine, a fresh toolkit copy using the same offline cache reproduced all five prediction maps byte for byte, the intact control and the complete numerical record. A separate sliding-window implementation matched all 312 confusion matrices. This replay reused the same CPU, model and local Docker image. A cold network installation has not been tested.

## Reproduce

For the public distribution, run from the repository root. This first command checks arithmetic on the released counts using the standard library.

```sh
python3.11 -I -S -B evidence/ink/prize_ink.py --check evidence/ink/ink.json
```

For full inference, use a fresh copy of the earlier w035 toolkit with Python 3.11 and a local Docker engine. Installation, image build and cache population need network access. Reserve several GB. Remove the online flag to reuse a complete local cache and pre-built image. Use a new working copy for each run.

```sh
work=$(mktemp -d)
cp -R kit/ct-mend-surfaces/ct-mend-ink-evidence "$work/lab"
cp evidence/ink/*.py "$work/lab/"
mkdir -p "$work/lab/docs/prize"
cp evidence/ink/ink-plan.md evidence/ink/ink.json "$work/lab/docs/prize/"
cd "$work/lab" || exit 1
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-repair.txt
python -m native.build
python -B -m unittest test_prize_ink
python -B prize_ink_replay.py --online
```

The runner writes the measured record to `outputs/qa/prize-ink01/replay.json` and reports discrepancies, including differences in floating-point prediction fingerprints. Native builds, CPU libraries and availability of archived data can affect a fresh run.

Data credit Giorgio Angelotti et al., [Vesuvius Challenge CT Scans of Herculaneum Papyri](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Cropped, masked, repaired, rendered and measured for research. Data and third-party methods retain their own terms. See the original w035 toolkit's NOTICE.md for references.
