# CT Mend · Small-hole repair on registered scroll grids

December 2026 · Private review copy. Publication and licensing decisions are pending.

Read the [contribution](contribution.md) and [matched results](evidence/matched.md). Start with CT Mend 2.1 for repair. It reads a TIFXYZ chart and registered uncompressed uint8 Zarr v2 L0. Use the [grid guide](ct-mend-grid/README.md) for your own scan. Keep every alert out of any export until you have checked which sheet the patch follows.

## Compare two methods at the same natural gaps

Run these commands from the extracted top-level directory with Python 3.11 and curl. Use a fresh output path. This is a local comparison without an export.

```sh
python3.11 -m venv ct-mend-grid/.venv
ct-mend-grid/.venv/bin/python -m pip install -r ct-mend-grid/requirements-repair.txt
ct-mend-grid/.venv/bin/python -I -B surface_demo.py chart --online
```

Open `chart/index.html`. Start with PHerc. 814 gap 27. Enlarge the patch and step through the three XY levels. Turn the lines off to check the CT underneath. Contrast it with PHerc. 1447 gap 05, where an elastic rim fit raises a warning. This is a diagnostic view. A smooth intersection with three CT planes cannot rule out a jump elsewhere. The [measurement note](evidence/surface-note.md) explains how the lines and areas were derived.

The two 960 × 960 windows were chosen for their compact size, one on each object. Both methods must reproduce the pinned candidate hashes on all five holes. The field identifiers and gap numbers in the page are the original study numbers. The small demonstration plans in `chart/01/review` and `chart/02/review` have **local IDs** 1–3 and 1–2 respectively. Do not transfer displayed gap numbers to an export command.

With an empty cache, the opt-in command downloads 248 public scan and grid objects totalling 499,491,385 bytes and three small pinned files from [tifxyz-gapfill](https://github.com/ARaggedyHeart/tifxyz-gapfill/tree/be7ac6cc0cbceb7043df73731e21bee76b9fc764) by Recordline contributors (MIT). The comparison runs the verified upstream solver locally. Omit `--online` for cached runs. A different numerical environment can cause a strict hash comparison to fail. No scan or fitted coordinate arrays are included.

## Check the reported numbers without downloads

```sh
python3 -I -S -B check_entry.py
python3 -I -S -B check_comparison.py
python3 -I -S -B check_matched.py
python3 -I -S -B check_texture.py
```

These check the archive inventory and numerical summaries. The last two use per-hole records for [the 69-site extension](evidence/matched.json) and [directional texture](evidence/texture.json). They do not rerun all predictors. The [earlier instructions](profile-guide.md) describe the three-axis example, advisory check and other experiments. The additional Gapfill results use the same sites as the profile study and must not be counted twice. Replaying the complete retrospective study requires the research workspace.

Giorgio Angelotti et al. and Vesuvius Challenge provided the public data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [data and software notices](ct-mend-grid/NOTICE.md). No publication, third-party use or award is implied.
