# CT Mend | Review a small surface repair before saving it

Local Progress Prize review copy. This version adds an export command that checks every selected patch against an elastic fit, including cases that the earlier shortcut missed. It also provides an input checker and exact numerical profiles for three environments. No public release or license has been authorized.

[Contribution draft](progress-candidate.md) · [PHerc. 332 results](holdout.md) · [Matched comparisons](ct-mend-surfaces/evidence/matched.md) · [Chart transfer](ct-mend-chart-transfer/README.md)

## First run

Use CPython 3.11 and a POSIX shell. Run from the directory with this file. Check the ZIP digest separately before extraction. The first command checks the package and recalculates evidence with the standard library. The remaining commands install the small repair environment, download only the 46 public files needed for PHerc. 814 (87,826,042 bytes), then run with no network. A GPU, model weights and Docker are unnecessary.

```sh
python3.11 -I -B -S check_delivery.py
python3.11 -m venv ../mend-env
P=../mend-env/bin/python
"$P" -I -m pip install --only-binary :all: -r repair.lock
"$P" -I -B -S prepare_demo.py tiny --fetch
"$P" -I -B replay_demo.py tiny ../first-look
```

Open `../first-look/inspect/index.html`. Toggle the overlay on the same XY, XZ and YZ sections. The first hole was refused. The second needs inspection because the two estimates disagree. The third can be tested in a new directory. These local IDs are valid for this plan only. The gallery never saves a patch automatically.

## Rehearse a disposable export

After inspecting the volume, use the guarded command below. It writes a new grid containing only the proposed 30 vertices at local ID 3. It never changes the original grid. A low disagreement cannot prove the correct layer. For real work always examine neighboring slices as well.

```sh
G=ct-mend-surfaces/ct-mend-grid
M="$G/outputs/cache/PHerc0814/segments/20250926165636-auto_trace_20250926165636789/mesh/20250926165636-on-20250804134230-9.362um.tifxyz"
V="$G/outputs/cache/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr"
"$P" -I -B checked_export.py "$M" "$V" ../first-look/review ../selected --take 3
```

For a registered grid of your own, follow the [input and planning instructions](ct-mend-surfaces/ct-mend-grid/README.md). After planning, run `"$P" -I -B ct-mend-surfaces/spring_review.py "$M" REVIEW` and read the JSON. Use the **top-level checked_export.py** for all exports. It rechecks the review and original CT. You can also pass --review-sha256 with the trusted digest of REVIEW/manifest.sha256. A refusal, a non-converged elastic fit, or a peak above ten voxels prevents the entire selection from being written. Use a fresh output path each time.

## Other demonstrations

```sh
"$P" -I -B -S prepare_demo.py elastic --fetch
"$P" -I -B replay_demo.py elastic ../warnings
"$P" -I -B -S prepare_demo.py paired --fetch
"$P" -I -B replay_demo.py paired ../side-by-side
```

Open index.html in each destination. The elastic example uses 78 public objects. The original grid numbers 07, 11 and 16 map to local IDs 1, 2 and 3. The earlier screen flagged none. The complete check flags local IDs 2 and 3. These cases were selected after inspection. They cannot establish a detection rate.

The paired example uses 248 public inputs and three pinned upstream files. It runs verified tifxyz-gapfill code locally. Compare five holes on PHerc. 814 and 1447 on the same unfolded surfaces and XY sections. The data alone cannot certify the correct layer. The paired demo requires one exact profile in [the recorded checks](coordinates.json). These cover the measured macOS arm64, Linux arm64 and Linux x86-64 environments. A different CPU or math library may fail strict checks even at the same package versions. Keep the diagnostic and do not silently replace a digest.

## Offline use and scope

- Run prepare_demo.py with tiny, elastic, paired or bundle. Omit --fetch for read-only status. Missing or damaged files produce a nonzero exit. Rerunning --fetch fills missing files and preserves existing files. If a file is damaged, examine it separately or try a fresh extraction. Use --from-cache /absolute/path/to/outputs for a trusted local cache containing cache/ and refs/. Use real directories with hard-link support. The scripts do not follow symbolic links in the cache.
- The two nested toolkit folders preserve their earlier distributions. Start here for the current instructions. The historical grid-only export and examples do not enforce the full elastic check. Older research notes may refer to local outputs outside this distribution. CT data, derived images, grids and model weights remain separate.
- The [coordinate-free table](holdout.json) supports offline numerical checks on 48 artificial holes. The public-data demonstrations cover other, natural holes. Neither workflow establishes a new reading of the text.
- See the [surface data and code credits](ct-mend-surfaces/ct-mend-grid/NOTICE.md), [ink evidence credits](ct-mend-surfaces/ct-mend-ink-evidence/NOTICE.md) and [dataset terms](https://scrollprize.org/data). Acknowledge Giorgio Angelotti et al. and Vesuvius Challenge for the new scan data, and EduceLab-Scrolls, University of Kentucky, Parsons et al. for older data. The external [tifxyz-gapfill version](https://github.com/ARaggedyHeart/tifxyz-gapfill/tree/be7ac6cc0cbceb7043df73731e21bee76b9fc764) is by the Recordline contributors under MIT.
