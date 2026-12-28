# CT Mend | Repair and inspect small gaps in papyrus surfaces

December 2026 Progress Prizes · Draft for review

A missing patch in a surface mesh interrupts the CT layers that feed ink detection. CT Mend 2.1 uses nearby surface coordinates and local CT measurements to propose a repair. An annotator can compare the patch with an independent elastic fit, inspect the same XY section and save selected repairs to a separate TIFXYZ mesh. A local sampler can produce 28 layers and an ink response map with surrounding context. A new preprocessing tool transfers a chart between registered scans while preserving missing vertices. It reproduced all 109,132 valid XYZ triples on the published PHerc. 1667 w011 T2 control.

We compared CT Mend, tifxyz-gapfill and VC3D InpaintSurface on 69 artificial gaps in published meshes of PHerc. 211, 841, 800, 9B and Paris 4. The methods accepted or filled 61, 48 and 69 gaps respectively. On the 47 common passes or fills, CT Mend had lower XYZ RMSE in 47 comparisons with Gapfill and 40 with VC3D. Small holes made up 43 of the 47. Including rejected numerical estimates gave 63 and 55 wins out of 66.

We then froze the pitch-adapted solver and tested a previously unused scroll, PHerc. 332. On 31 of 32 small gaps that passed all applicable checks, pooled XYZ RMSE was 15.456 µm for CT Mend, 19.174 for Gapfill and 25.818 for VC3D. Including the rejected estimate gave 21.724, 25.806 and 27.001 µm. On the excluded hole CT Mend issued an elastic warning and missed the transferred chart by as much as 199.662 µm. The optional crease adjustment increased RMSE on the primary comparison. CT Mend accepted only 9 of 16 large gaps.

The reference is a published mesh or its registered projection. Our natural-gap examples on PHerc. 814 and 1447 require visual review. An ink response is insufficient evidence of readable text. We have no independent reading of new text or external adoption figures.
