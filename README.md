# CT Mend

Repair a small hole in a papyrus mesh, check where the proposed surface runs through the CT and send a separate copy to VC3D for inspection. CT Mend uses the neighboring mesh and local scan intensities. Its export command stops the whole selection if any patch needs review.

[Run the example](#inspect-a-real-gap) · [Prepare a VC3D handoff](docs/prize/vcsection.md) · [Compare 42 natural gaps](sections/natural.md) · [Recompute the evidence](#evidence)

## Inspect a real gap

On PHerc. 814, gap 25, two solvers passed their own checks. Their corresponding vertices differed by at most 5.55 voxels. Slice through the same patches at Z 3159 and the contours are **23.54 voxels apart**. The row and column estimates also disagree. CT Mend asks for a human decision here. A grazing section can amplify small changes in orientation, so the distance alone cannot establish that one method switched sheets.

![The 144 paired XY sections. Three consecutive planes cross the ten-voxel review threshold.](sections/trace.svg)

Run from a new clone on a POSIX machine with CPython 3.11 and curl. No GPU or Docker is needed for this example. The first run downloads about 20.7 MB of [public inputs](sections/natural-demo.sha256) plus the pinned Gapfill modules and license, in addition to the Python dependencies. The viewer is generated locally.

```sh
python3.11 -m venv mend-env
P=mend-env/bin/python
"$P" -I -m pip install --only-binary :all: -r kit/repair.lock
"$P" -I -B try_mend.py --online
```

Open the local link printed at the end. Use the arrow keys to compare Z 3157–3159 near X 4317, Y 2985. Hide the contours and inspect the scan. **Would you keep this repair, redraw it or ask for another view?** [Tell us what you saw](https://github.com/eddieran/vesuvius-ct-mend/issues/new?template=trial.md). No files are uploaded by the demo.

Expect 720 matching CT bytes, 144 complete sections, one independently recomputed peak and a **withheld export**. The wrapper checks that the refusal cites both the row/column and XY tests, then returns success. It saves the decision and viewer in a fresh `outputs/trial-*/` folder each time. After the first successful run, omit `--online` to repeat offline. If you want to try a repair that passes, see the second example in the [handoff guide](docs/prize/vcsection.md).

## Prepare a repair

1. [Create a review plan](kit/ct-mend-surfaces/ct-mend-grid/README.md) from a registered TIFXYZ mesh and its matching level-zero OME-Zarr. The supported export path targets roughly 20 CT voxels per grid step.
2. Review adjacent slices and the elastic fit. Use **[vcsection.py](docs/prize/vcsection.md)** for export. It checks each selection against the original scan, row and column extensions, the Gapfill result and every intersecting integer XY plane. The guide reproduces both a refusal and a successful 30-point handoff.
3. Open the copy in a disposable project with the same scan. The handoff includes a surface UUID, focus coordinates and section checks. Original vertices stay unchanged. [Native object store instructions](docs/prize/vcbridge.md) are available for installations with the appropriate commands. The C++ mesh reader was exercised. Desktop import and a native object store round trip still need verification.

The older commands inside the archived kit omit some checks. Use the root-level command above for a combined review. Passing all checks does not prove which sheet a repair follows.

## Evidence

Two new studies test separate questions. The [corrected thin plate](evidence/atlas/plateplus.md) is an experiment at two-voxel spacing. The [ink comparison](evidence/ink/inkplus.md) uses the existing 20-voxel workflow. The exporter continues to use the original CT Mend proposal.

![All 300 masked holes across five evaluation families](evidence/atlas/plateplus.svg)

| Experiment | Observation | Limit |
| --- | --- | --- |
| [PHerc. 814 and 1447](sections/natural.md) | 42 natural candidates. 30 paired estimates across 6,005 planes. 18 holes and 876 new vertices passed the combined review and native readback. | No known reference inside the gaps. Gapfill scored higher on the seam texture measure. |
| [PHerc. 332](kit/holdout.md) | On all 32 small artificial gaps including a severe failure, XYZ RMSE was 21.724 µm for CT Mend, 25.806 for Gapfill and 27.001 for VC3D. | The transferred chart may contain registration errors. |
| [Directional check](evidence/risk/risk.md) | Among 167 historical base passes, the extra rule caught one more large discrepancy and held seven more below the threshold. | Retrospective. The elastic check already caught the 199.662 µm case. |
| [Dense correction](evidence/atlas/plateplus.md) | On 300 new masks in five held-out families, the point-weighted XYZ RMSE fell from 2.514 to 2.252 µm relative to a thin plate. | Peaks above one voxel rose from 11 to 13. [Retrospective review cost](evidence/atlas/platewarn.md). |
| [Regional ink comparison](evidence/ink/inkplus.md) | 264 new holes in eight regions, 21 with supervision. Run F0.5 was 0.75897 for CT Mend, 0.75433 for VC3D and 0.73833 for a plate. | Only two regions had labels. The ranking against VC3D reversed by region. No new reading is claimed. |
| [Dense ATLAS traces](evidence/atlas/atlas.md) | 600 masked holes on ten scrolls plus a separate 300-hole follow-up on five other objects. On all 600, XYZ RMSE was 3.733 µm for CT Mend, 3.571 for a thin plate and 6.447 for [VC3D, run later](evidence/atlas/vc-native.md). | Two-voxel experimental spacing. These coordinates are excluded from the export workflow. |
| [Downstream ink](evidence/ink/ink.md) | In the annotated cores of PHerc. 139 w035, pixel F0.5 was 0.8653 after repair and 0.1427 for median-filled missing rays. | Only four holes had supervision. Rankings against VC3D are sensitive to individual holes. No claim of new legible text. |

The following checks read numerical reports and require only the standard library. Each report links to its method and replay conditions.

```sh
python3.11 -I -B -S kit/check_delivery.py
python3.11 -I -B -S sections/prize_plot.py
python3.11 -I -B -S evidence/atlas/prize_plateplus_check.py
python3.11 -I -B -S evidence/atlas/prize_plateplus_plot.py
python3.11 -I -B -S evidence/atlas/prize_platewarn_check.py
python3.11 -I -B -S evidence/ink/prize_inkplus_score.py --check evidence/ink/inkplus.json
python3.11 -I -B -S evidence/atlas/prize_report.py
python3.11 -I -B -S evidence/atlas/prize_vc.py check
python3.11 -I -B -S evidence/risk/prize_risk_check.py evidence/risk/risk.json
python3.11 -I -B -S evidence/ink/prize_ink.py --check evidence/ink/ink.json
```

## Feedback and credits

If a proposed patch looks wrong, please [open an issue](https://github.com/eddieran/vesuvius-ct-mend/issues/new) with the public scan and mesh IDs, mesh row and column, Z range, command and observed behavior. Omit credentials, personal paths, scans and mesh files.

The [MIT license](LICENSE) covers the original software. The 223 files under kit/ are a checksum-preserved research snapshot. This release supersedes historical statements there about pending permission and licensing. Third-party code, models and data retain their own terms. See [surface credits](kit/ct-mend-surfaces/ct-mend-grid/NOTICE.md), [ink credits](kit/ct-mend-surfaces/ct-mend-ink-evidence/NOTICE.md), [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) and the [Vesuvius Challenge data terms](https://scrollprize.org/data). CT data credit to Giorgio Angelotti and colleagues. The repository contains code, documentation, public input identifiers, checksums and numerical reports. It contains no CT images, mesh arrays or trained weights.
