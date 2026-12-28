# CT Mend · paired surface reconstruction results

27 December 2026 · Local supplement to the December review. **Keep 2.1 as the default.** The locked trial reduced pooled error on the coarse large masks, but increased it on small masks at both resolutions and on Paris 4 large masks. It failed the [upgrade criterion](plan.md). No December ZIP files changed.

## Same nodes before additional holds

Mask lengths are in mesh nodes. Each error is sqrt(sum of squared XYZ distances / hidden nodes) in native CT voxels. Peaks count holes containing a point strictly more than 10 voxels from the published reference mesh. Each method is evaluated on all original 2.1 passes, even if the trial asked for review. VC3D InpaintSurface had the same two visible rings. Eligibility is a diagnostic, never an automatic export.

| New locations | Planned / 2.1 pass / trial eligible | Nodes scored | 2.1 | Weight only | Prior only | Both | VC3D | Peak failures 2.1 / both / VC3D | Both win vs 2.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8–10 µm · 3/5/7 | 29 / 28 / 28 | 580 | 1.088 | 1.088 | 1.111 | 1.111 | 2.342 | 0 / 0 / 1 | 14/28 |
| 2.4 µm · 3/5/7 | 23 / 23 / 23 | 719 | 2.120 | 2.120 | 2.138 | 2.138 | 3.537 | 0 / 0 / 3 | 13/23 |
| 8–10 µm · 11/13 | 13 / 9 / 6 | 1,281 | 2.555 | 2.556 | 2.334 | 2.334 | 4.891 | 2 / 1 / 5 | 6/9 |
| 2.4 µm · 11/13 | 4 / 1 / 1 | 121 | 2.716 | 2.716 | 3.038 | 3.038 | 4.442 | 0 / 0 / 0 | 0/1 |

On all numerical proposals including original refusals, 2.1 → both is 1.105 → 1.133, 2.120 → 2.138, 4.606 → 4.309 and 4.453 → 4.910 in table order. Symmetric surface RMSE at original coverage is 1.048 → 1.071, 2.077 → 2.095, 2.463 → 2.248 and 2.697 → 3.019. No precision conversion across volumes is implied.

The large 8–10 µm improvement comes mainly from PHerc. 9B (3.025 → 2.636). PHerc. 211 moves from 2.217 to 2.178 but its worst error increases from 10.849 to 11.519. The only usable PHerc. 800 location moves from 1.313 to 1.279 and is near the 9.7th percentile of its support variation despite a 97th percentile target. PHerc. 841 has no original passes among its four large holes. On the six still eligible coarse large masks, neither version exceeds ten, with RMSE 1.735 → 1.646. Exclusion alone removes both original failures. The new prior cannot be credited with eliminating both.

## Why the previous two failures matter

On the development panel of PHerc. 500P2, two of fourteen positions lack CT. Across the twelve passes, 757 points, 2.1 → both is 3.043 → 2.404. Eleven remain eligible. These masks shaped the method.

* At #01 the local slopes disagree across depths. The prior changes the peak from 10.114 to 9.765, with no measurable gain from profile weighting alone.
* At #05 entirely zero profiles influenced the smoothed slope constraints. The spring discrepancy reached 12.194 voxels below the legacy 1% shortening trigger. The peak is 13.376 in 2.1, 11.674 with weighting, 10.785 with the prior, 9.103 with both and 6.251 with VC3D. The trial still withholds this site.
* On the nine PHerc. 139 development masks, 633 nodes, XYZ RMSE moves from 1.581 to 1.577. Coordinate error alone cannot establish more readable text.

## Reproduction and limits

Run `make check-profiles` in the lab with the historical inputs. The [sealed estimates](freeze.json) precede scoring. The archive at `outputs/profile-study/metrics.json` includes every attempt, ablations, per-hole errors and refusals. Its parent manifest SHA-256 is `47f04abacb7ab69726494ad954d761c1f5539b273665cfa4c480edf6aac3eee6`. An independent implementation checks predictions and geometry scores. The predeclared [downstream test](secondary.md) is separate.

The 69 new masks on five previously studied objects have spatial separation from earlier sites. Different holes on one object are correlated. Deliberate erasure on valid charts cannot establish error on naturally missing material or unobserved surfaces. The test does not cover complete unwrapping, new letters, or adoption by other readers.
