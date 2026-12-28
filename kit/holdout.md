# CT Mend on a transferred surface of PHerc. 332

We tested the frozen, pitch-adapted solver on one previously unused object. Two published charts in the 7.91 µm frame were mapped into a 2.399 µm scan using the official inverse affine and thin-plate spline fields. The experiment used real 9.596 µm CT at level 2. We concealed 2,320 vertices in 48 artificial holes, using six shapes and four planned quantiles of visible normal variation. The solver received no hidden vertices. We locked predictions and decisions before scoring. This was an internally registered experiment.

On the prespecified small-hole intersection, 31 of 32 holes and 731 vertices passed all applicable checks. Pooled XYZ RMSE against the transferred chart was 15.456 µm for CT Mend 2.1, 19.174 for tifxyz-gapfill and 25.818 for VC3D. VC3D was counted when it filled a hole. CT Mend had lower per-hole RMSE in 27 and 26 comparisons respectively. The optional crease adjustment scored 15.921 µm. We keep it optional.

Counting the rejected estimate as well, the three original methods scored 21.724, 25.806 and 27.001 µm on all 32 small holes. The excluded hole was a serious failure. CT Mend accepted it with a peak deviation of 199.662 µm and an elastic warning. Gapfill rejected it. VC3D had the lowest RMSE there. On large holes CT Mend accepted only 9 of 16, Gapfill accepted 11 and VC3D filled all 16.

Agreement with a transferred chart can reflect both registration and annotation errors. The two charts belong to one scroll. We cannot infer correct layer identity, natural-hole accuracy or improved ink readability from this test. This experiment used a separate evaluation harness. The original release archive does not include the PHerc. 332 inputs or harness.

Source credits include EduceLab-Scrolls, EduceLab at the University of Kentucky, Parsons et al. (2023), and the newer scan by Giorgio Angelotti et al. for the Vesuvius Challenge. See the [public catalogue](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/) and [data terms](https://scrollprize.org/data).
