# How to read the comparison

Two 960-pixel-square windows show five **natural holes with no ground truth**. PHerc. 814 A contains 203 missing vertices in three holes, PHerc. 1447 B contains 141 in two holes. The CT Mend surfaces total 80.085 and 68.676 mm², of which 8.637 and 4.888 mm² touch a proposed vertex. These latter areas include edges and an unresolved alert on 1447. They do not measure new readable papyrus. Two larger research windows and the native VC3D image comparison remain local to the lab.

Both solvers start from the original grid for each hole. CT Mend uses two intact rings. Gapfill uses four and retains its own quality criteria. Neither is given the other's coordinates. Both estimates pass their original gates here. We use an additional elastic fit to warn of disagreement with CT Mend. Gap 05 on 1447 is displayed for inspection only.

Each cell is split along the top-right to bottom-left diagonal and rendered at 20 samples per side using pixel centers. The two displays use the same fixed intensity limits per field from the original comparison. A boundary encloses triangles touching any estimate. The coordinate anchor is the CT Mend vertex nearest the missing component's centroid in the chart domain. Take the rounded XYZ and the planes 12 voxels above and below it. Each method shares a 257-pixel-square scan window at every height. A triangle crossing a plane gives the same line in both images by affine interpolation. These examples show the central layer.

## A separate, controlled texture measurement

On PHerc. 139 w035, nine hidden regions have the original surface for reference. T2 and the earlier alignment are two readings of one set of holes. We averaged layers 12–15 of 28 before filtering. Every position and normal stencil throughout each 17 × 17 neighborhood had to use only nodes inside that same hole. T2 retained 117,395 pixels. This is a smaller domain than the detector experiment.

From Gaussian gradients at σ=1 (radius 3), smooth (Gx²−Gy², 2GxGy) at σ=2 (radius 5) to obtain q. For intact reference r and candidate c the agreement is twice the sum of qᵣ · q꜀ divided by the sum of their squared lengths. D ranges from −1 to +1 and includes orientation and strength. It is sensitive to any directional structure in CT, including non-fiber artifacts. It has no interpretation as a percent correct.

| T2 · equal weight per hole | D | Gray RMSE |
|---|---:|---:|
| CT Mend 2.1 |0.711|28.653|
| tifxyz-gapfill |0.604|35.222|
| VC3D InpaintSurface |0.379|44.122|

Gapfill achieved higher D on #01 by less than 0.00002 and on #07 by about 0.036. On #07 its gray RMSE was also lower. CT Mend had higher D on the remaining seven and on all nine against VC3D. Omitting any single hole left a mean advantage over Gapfill between 0.093 and 0.124. This is a sensitivity check on one development window. The existing limited ink annotations in the older alignment favor Gapfill on F₀.₅. Neither D nor consistency with an existing ink model establishes improved readability.
