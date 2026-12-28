# CT Mend · December 2026 review copy

Start with the [contribution statement](contribution.md). This private review packet has no publication or license decision attached. **Use CT Mend 2.1 for geometry.** The all-fit check is an additional advisory step before selecting repairs. Experimental coordinates are reported separately.

## Verify the numbers offline

From this directory with Python 3.11 or newer, run both commands. They require only the standard library.

```sh
python3 -I -S -B check_entry.py
python3 -I -S -B check_comparison.py
```

The first checks the distribution hashes, the original 65-site study and the ink summary. The second checks the four follow-up strata, warning decisions, per-mask model stability and the extra 500P2 comparison. These checks use measured records. They do not recompute full CT experiments or authenticate the author.

## Reconstruct three natural gaps from public data

Use Python 3.11 and curl. The first command below creates a local environment. Run from the **top level** of this packet.

```sh
python3.11 -m venv ct-mend-grid/.venv
ct-mend-grid/.venv/bin/python -m pip install -r ct-mend-grid/requirements-repair.txt
ct-mend-grid/.venv/bin/python -I -B spring_demo.py example --online
```

Open `example/index.html`. Try 16 first, particularly the YZ section. Toggle both estimates to see where they diverge. Turn them off to inspect the original slice. The all-fit screen flags 11 and 16. The center slice may miss the peak. Original IDs 07, 11 and 16 are plan IDs 1, 2 and 3 in this demo. The examples were selected for illustration. No natural gap has a hidden reference.

The demo uses [78 pinned objects](docs/profiles/demo.sha256), 154,934,906 bytes on an empty cache. With a populated cache omit `--online` and choose a new destination. Data remain in `ct-mend-grid/outputs/cache`. A missing or changed input, including a different prediction digest, stops reproduction. No model download or grid export is needed. On another numerical platform the exact hashes may differ.

## Review another grid

The [grid tool](ct-mend-grid/README.md) explains how to plan and compose repairs and has a separate, earlier three-gap demo. After making a plan, run [the all-fit check](evidence/spring.md) from this packet root on its unchanged input mesh and review directory. Use the original review ID numbers for that plan. Do not transfer IDs across plans.

```sh
ct-mend-grid/.venv/bin/python -I -B spring_review.py "$MESH" "$REVIEW" > alerts.json
```

**The new warnings are advisory.** Inspect nearby scan sections before any export. Keep unresolved alerts out of manually selected IDs. The older export tool retains the original 1% compression shortcut. Neither method establishes sheet identity.

## Scope

* [Spatial experiments](evidence/report.md) and [model stability](evidence/ink.md) include negative results. The 23 development masks also appear in the original study. Count them once. The [92 records](evidence/profiles.json) include the attempted and withheld cases.
* [Reproduction of earlier ink results](ct-mend-ink-evidence/README.md) uses a separate environment. The historical solver is there for provenance. The old 14.36% disagreement concerns one selected 128 × 128 legacy tile. On 76 selected newer w035/w043 T2 tiles, including four calibration checks, 34,865,152 sampled intensities matched archived values. Geometry repair is a separate experiment.
* The packet contains code, numerical records, public input identifiers and hashes. It excludes raw CT, meshes, model weights and native binaries. Full-scale reconstruction and training are outside this demo. The historical attachment contains a numerical chart.
* Data credit to Giorgio Angelotti et al. and the Vesuvius Challenge under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [data and comparison credits](ct-mend-grid/NOTICE.md) and [renderer credits](ct-mend-ink-evidence/NOTICE.md). The separate data terms still apply.
