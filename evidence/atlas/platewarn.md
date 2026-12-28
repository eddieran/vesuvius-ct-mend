# How many dense repairs should a reviewer inspect?

**A retrospective ranking placed all 13 large discrepancies in the first 30 of 300 repairs.** Inspecting just the first 15 found 12 of 13. The original 300-hole findings and both newly problematic cases were already known when the [analysis plan](platewarn-plan.md) was written. These results need a new test before adopting a review policy.

The experiment uses the [corrected plate](plateplus.md) at a two-voxel grid pitch. A large discrepancy means the largest displacement from the withheld trace in a hole was strictly more than one native CT voxel. This is a geometric proxy. It cannot identify a layer switch or tell a reviewer how to repair a hole.

[Risk scores, thresholds, missed IDs and counts](platewarn.json) · [Earlier per-hole errors](plateplus.json)

## Fixed review workload

Each row uses the same 300 proposals and the same review budget. The corrections are unchanged. Entries count how many of the 13 discrepancies the reviewer would see.

| Ranking signal | First 15 | First 30 |
| --- | ---: | ---: |
| Fitted log peak | **12** | **13** |
| Elastic disagreement | 9 | 11 |
| CT Mend vs thin plate | 10 | 10 |
| Visible outer bend | 9 | 12 |
| Cubic row vs column | 11 | 11 |

At 15 reviews, three checked holes were at or below the limit and one excess remained among 285 retained holes. At 30 reviews, 17 checked holes were within the limit and no excess remained among 270 retained holes. Point-weighted XYZ RMSE among those retained fell from 2.252 µm for all sites to 1.199 and 1.141 µm respectively. This measures selective retention and does not improve the original coordinates. Twenty-six of the first 30 sites came from the high-bend band. No inputs were invalid.

PHerc. 814 site 230 ranked 13th. PHerc. 9B site 56 ranked 21st. Both were under the limit for the thin plate and over it after correction. Reviewing 15 misses site 56. Reviewing 30 reaches both. The budgets apply to this pooled batch. They do not prescribe how to order unrelated future batches.

## Absolute thresholds transferred poorly

We froze two cutoffs on 900 prior examples. The distribution shifted. Applying them unchanged to the five other families retained more sites than intended.

| Intended retention | Development retained | Actual retained | Sent to review | Excesses found | Excesses missed | Within limit and reviewed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 90% | 810/900 | 288/300 (96.0%) | 12 | 10 | 3 | 2 |
| 95% | 855/900 | 293/300 (97.7%) | 7 | 7 | 6 | 0 |

Both cutoffs missed 56 and 230. At the matched 12-review workload, CT Mend vs plate tied the fitted ranking at 10 and the other three signals found 9. At seven reviews all five signals found seven. The absolute cutoffs are unsuitable for assuming a fixed coverage or guaranteeing safe exports.

## Method and replay

The fit used the family-cross-fitted peak errors for the 900 development holes only. We regressed log peak in CT voxels on 39 standardized log measurements including gap size, visible bend, elastic disagreement, cubic row and column estimates, second differences, and extrema and RMS lengths of the 16 channels in the corrected plate model. Ridge regularization was 0.05 times the training count. The score estimates log displacement and is not a failure probability. No family, absolute position, chart or test outcome was used as a predictor. Ties use the original order. Any missing scores take priority for review.

The two absolute cutoffs are the midpoints between adjacent development scores at the requested retention ranks. Budgeted rankings instead sort the new masked batch by score without reading targets. All 300 scores were sealed before the earlier test error ledger was joined. There was no fitting or model selection on those 300 labels. Prior knowledge of the result, correlated holes and the low number of excesses limit inference.

Run the arithmetic audit from the script directory with the Python standard library.

```sh
python3.11 -I -S -B prize_platewarn_check.py
```

For a numerical replay first complete the [corrected plate experiment](plateplus.md). Use its Python environment. The ranking command fits on the older masks, writes local scores and seals them. The queue reads only the frozen scores and site locators. The last two commands evaluate outcomes and run tests.

```sh
"$P" -B prize_platewarn.py
"$P" -I -S -B prize_platewarn_queue.py --count 30
"$P" -B prize_platewarn_check.py --local
"$P" -B -m unittest -q test_prize_platewarn
```

The queue prints CSV with rank, batch site ID, object, ATLAS chart, zero-based chart row and column, and the log score. It creates no surface files. This research command applies only to the five-family replay. Raw CT and traces stay local.
