# A second check before exporting a surface repair

CT Mend now has an optional screen for cases where the visible sheet points to different repairs along the two grid directions. It retains the complete elastic check and sends additional cases to human review. The tool exports only the original CT Mend coordinates through the existing checked exporter.

[Initial plan](risk-plan.md) · [Handling irregular gaps](risk-extension.md) · [Per-gap measurements](risk.json)

## Why add another check?

The 199.662 µm peak on PHerc. 332 gap 36 included a 191.523 µm component normal to the transferred reference and a 56.428 µm tangential component. Most of the discrepancy was therefore through the local surface. Registration and reference errors remain possible. We cannot determine layer identity from a distance. The previous elastic check **already caught this case**, with a peak disagreement of 13.471 solver units. The independent row and column continuations disagreed by up to 21.014 solver units. Neither value measures error against the hidden grid.

The additional catch was PHerc. 500P2 gap 1. Its actual peak was 10.114 native voxels and the elastic discrepancy was only 4.694. The row and column extensions separated by 26.700. This gap was known during development.

## Use with a sealed review plan

Run in the standard CT Mend repair environment. Give the original input mesh with gaps and the review directory from that same plan. Use plan-local IDs from the returned rows. Where available, include `--review-sha256` with a separately saved digest of the review manifest.

```sh
python -I -B evidence/risk/prize_risk.py "$MESH" "$PLAN"
python -I -B evidence/risk/prize_risk.py "$MESH" "$PLAN" \
  --volume "$VOLUME" --dest "$NEW_DIRECTORY" --take "$LOCAL_ID"
```

The first command only reads the mesh and sealed review. The second reruns the checks and delegates to the original checked exporter, which also verifies the CT input and re-solves each selected repair. A held, unsupported or previously refused site blocks the entire selection. The original exporter remains available separately and has no directional check. Confirm each proposed sheet in neighbouring CT sections before use.

For each interrupted row and column, interpolate a cubic between known endpoints with exterior one-step slopes. When two runs share an isolated visible knot, link their cubics through that exact knot with continuous first and second derivatives. A missing outer anchor blocks export. Compare the two estimates and the CT proposal at each missing vertex. When any pair differs by more than 20 solver units, no single point can be within 10 of all three. This is a geometric reason to inspect the competing hypotheses. None of them is guaranteed correct. The report gives the largest disagreement and its grid location.

## Retrospective evidence

The comparison used 188 artificial masks across ten previously studied objects. CT Mend 2.1 passed 167 of them. The other 21 stayed out. A large error is a peak strictly over ten native voxels in the profile series or ten level-2 voxels in the two pitch-adapted series. The adapted solver uses nominal grid pitch 20. Its screening units can differ from scan voxels. Each reference peak is measured in the original scan frame.

| Series | Attempts | 2.1 passes | Large errors | Elastic holds / caught | Linked holds / caught |
|---|---:|---:|---:|---:|---:|
| Profiles | 92 | 82 | 4 | 4 / 3 | 7 / 4 |
| PHerc. 343P and 1667 | 48 | 44 | 1 | 3 / 1 | 6 / 1 |
| PHerc. 332 | 48 | 41 | 1 | 3 / 1 | 5 / 1 |
| All | 188 | 167 | 6 | 10 / 5 | 18 / 6 |

The elastic rule retained 157 gaps. Linking retained 149. Of the eight extra holds, seven were below the threshold. The largest error among retained repairs dropped from 94.688 to 77.144 µm **by reducing coverage**. No coordinates changed. The first directional rule held 38 gaps, including irregular gaps without two consecutive anchors on each side of each run. Linking spans removed 20 of these holds. The amendment was made after the initial list of holds was known. Only six original passes exceeded the error criterion. This retrospective result cannot estimate sensitivity on new scrolls.

We also evaluated a smoothed geometric median for review. It slightly worsened the worst error from 199.662 to 199.668 µm and increased the PHerc. 332 RMSE from 19.459 to 20.653 µm. We excluded this alternative from the export path.

On 42 natural gaps of PHerc. 814 and 1447, 31 passed 2.1 and six received elastic warnings. The linked rule added four review requests on PHerc. 814, at original IDs 14, 18, 25 and 31. No hidden reference exists there. These are disagreements only.

## Verification

The following standard-library command recomputes coverage and error counts from the shared numerical records. The tests use synthetic grids and the CT Mend Python environment.

```sh
python3.11 -I -S -B evidence/risk/prize_risk_check.py evidence/risk/risk.json
(cd evidence/risk && python -B -m unittest test_prize_risk)
```

In the original lab an independent spline implementation matched all 334 directional decisions across both versions. Two demonstration exports preserved the old coordinates and added 30 and 35 vertices respectively. Nine negative checks, including a previously missed gap, a repeated selection flag and an incorrect manifest digest, produced no target directory. The study plans refer to local archived trials. The public numerical check does not rerun those CT predictions.

Data credit Giorgio Angelotti et al., [Vesuvius Challenge CT Scans of Herculaneum Papyri](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Some historical source charts derive from EduceLab-Scrolls, University of Kentucky, [Parsons et al.](https://doi.org/10.48550/arXiv.2304.02084). Work included masking, coordinate transfer, reconstruction and comparison. No scan, mesh or trained weights are included here.
