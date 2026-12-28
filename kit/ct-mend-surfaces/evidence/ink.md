# PHerc. 139 w035 T2 · follow-up ink stability

27 December 2026 · [Predeclared comparison](secondary.md) · [Geometry](report.md) · [Centering](../ink-bridge/centered.md)

**The trial is mixed. Keep 2.1.** Against the same intact-grid detector output, threshold disagreements on the original 265,814 core pixels fell from 17,223 (6.4793%) to 17,092 (6.4301%). Of the pixels previously in disagreement, 2,152 now match. Another 2,021 went the other way. The average absolute change from the intact score increased from 0.03140784 to 0.03149301. The net 131 fewer flips come from only two improved masks, one tie and six worse. Excluding mask 6 as a sensitivity check reverses the direction to 618 more flips. Keep all nine in the primary count.

| Mask | Core pixels | 2.1 flips | Trial flips | 2.1 MAE | Trial MAE |
|---:|---:|---:|---:|---:|---:|
| 1 | 37,402 | 947 | 954 | 0.018681 | 0.020065 |
| 2 | 30,678 | 0 | 0 | 0.007323 | 0.006833 |
| 3 | 20,449 | 83 | 107 | 0.012762 | 0.013304 |
| 4 | 30,699 | 2,726 | 2,799 | 0.041698 | 0.038252 |
| 5 | 20,449 | 652 | 824 | 0.016679 | 0.018556 |
| 6 | 37,341 | 4,766 | 4,017 | 0.046802 | 0.042098 |
| 7 | 20,736 | 2,003 | 1,907 | 0.042858 | 0.044516 |
| 8 | 37,402 | 1,574 | 1,844 | 0.032140 | 0.035346 |
| 9 | 30,658 | 4,472 | 4,640 | 0.055605 | 0.057680 |

This is one development chart with nine jointly masked sites. The model sees neighboring pixels, so masks can interact. These are correlated measurements of a detector at threshold ≥ 0.5, with no independent ink annotation or transcription. Lower flip counts cannot establish that more letters were correctly read. The original 14.36% diagnostic involved one selected intact legacy tile and a different rendering comparison.

## Controls and replay

The isolated inference process was staged with the two proposed grids, CT assets and model from the fixed input list, and local code. No control mesh, reference scores, labels or historical raster were staged. After sealing the outputs, the scorer checked the 2.1 grid against the original 633-point repair and matched the entire 28 × 1,024 × 1,024 byte stack and all 1,048,576 detector scores byte for byte. Only then were the two methods compared with the same intact score map. The score pass uses float64 for both subtraction and averaging.

* Prediction manifest SHA-256 `14d15d676f9dd5dfb97947a7872157ff8b511f630d0b0637f2cfc7e36ed77d86`.
* Archive `outputs/profile-ink/manifest.sha256` SHA-256 `921b125c2d87e0aabb7da02ca819ba03ca465305be89d8e9436db7bba18b0cdf`.

Run `make check-profile-ink` to recheck all counts and seals. For fresh inference use an empty destination in the original environment, with the same data and threads. The scorer requires the frozen prediction digest, so a platform difference fails closed.

```sh
.venv/bin/python -B profile_ink.py --out outputs/qa/repeat-ink
.venv/bin/python -B profile_ink_score.py --out outputs/qa/repeat-ink
```
