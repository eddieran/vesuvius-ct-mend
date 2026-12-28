# W043 T2 transfer audit · 27 December 2026

Before loading T2 mesh, stack headers, or reference pixels. Catalogue metadata confirms a W043 T2 mesh and surface stack for PHerc0139, volume 20250728140407 at 9.362 µm. Freeze ALL twelve previously registered W043 V1 output origins in docs/curvature/plan.json (SHA-256 63e1a7c951ed7f3cc01a9674a16e1fce821569746172548e9ba1c556c8f89731), rows and columns unchanged.

- Low: (2560,2688), (1408,3456), (4608,4864), (2560,3712).
- Mid: (768,4864), (2816,7168), (3072,2432), (4992,4224).
- High: (1408,4096), (5248,512), (3712,1664), (3328,1280).

Invoke phase and axis directly from ink_centered.py (SHA-256 4f0eb2beea0f4e207ebab8ebf6943553d759abc3784c1bfb3a48f1ea39b454b3), with measured W043 T2 metadata and no fitting. Use archive_render.py (SHA-256 47d00ac85460450a860efc87f0e054825fce40f946c48dbbaa8a661ec66980c7) for normals and sampling. Compare against the half-pixel control. Seal 28×128×128 L0 predictions before downloading the twelve official stack chunks. Report byte disagreements, MAE and maximum by tile. Keep original sites including any invalid support; no replacement. Reuse local cached raw CT read-only. Maximum additional downloads 100 MiB across this audit, official S3 only. Do not access label, ink or model data. Only write to outputs/qa/hold-w043. This is a distinct patch of the same scroll, not an independent physical object.
