# VC3D on the same 600 masked gaps

This is a supplementary run. Docker stopped responding after the original predictions. We recorded the exact two-ring input stream before scoring the other methods. After seeing their scores we built the planned [upstream InpaintSurface function](https://github.com/ScrollPrize/villa/blob/9adb258d71716921549a73e20a0c6a15cc195cf9/volume-cartographer/core/src/InpaintSurface.cpp) for macOS arm64. We did not change the sites, baselines, algorithm parameters or reported scores. We used the upstream defaults on unscaled native coordinates. This does not run the GUI, a tracing pipeline or the Koiter implementation.

All 600 holes filled, spanning 9,944 vertices. All 28,544 fixed vertices were preserved. CT Mend had lower per-hole XYZ RMSE on 455 cases and lower pooled error in each of ten scrolls. On all 600 the point-weighted RMSE in micrometres was 6.447 for VC3D, 3.733 for CT Mend, 3.571 for a thin plate. VC3D reached a maximum discrepancy of 74.026 µm. See [all five methods with common denominators](atlas.md) and [per-hole numerical results](vc-numeric.json). The charts are references for artificial masking, without ground truth for physical layer identity.

## Verify or rebuild

The offline arithmetic check uses the 600 squared-error sums and the original comparison table. Run inside evidence/atlas.

```sh
python3.11 -I -B -S prize_vc.py check
```

To reconstruct the baseline, first complete the [ATLAS replay](atlas.md). Check out ScrollPrize/villa at 9adb258d71716921549a73e20a0c6a15cc195cf9 separately. The only source files needed from it are InpaintSurface.cpp and its matching header. The adapter here is original code. Use a trusted local C++ toolchain with Ceres 2.1.0, Eigen 3.4, glog and OpenCV 4.6.0. Set CORE to the checkout's volume-cartographer/core directory and DEPS to the prefix containing your dependencies. The lab used Apple clang 21 and disabled floating-point contraction. Platform differences can change numerical results.

```sh
cd evidence/atlas || exit 1   # from the root
c++ -std=c++17 -O2 -ffp-contract=off -I"$CORE/include" -I"$DEPS/include" \
  -I"$DEPS/include/eigen3" -I"$DEPS/include/opencv4" \
  "$CORE/src/InpaintSurface.cpp" prize_vc.cpp -L"$DEPS/lib" \
  -Wl,-rpath,"$DEPS/lib" -lceres -lglog -lopencv_imgproc -lopencv_core -o inpaint
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ../../mend-env/bin/python -B prize_vc.py predict ./inpaint
../../mend-env/bin/python -B prize_vc.py score
```

The executable receives masked float32 grids on standard input. The input checksum is mandatory. The scorer reads the intact coordinates only after the output is saved. Our reference source, header and little-endian frame stream SHA-256 values follow in that order.

```text
098cc3f740eb9da327713fb226d2ed8e5c61ebf0100f875e3db165b587b7e376
cd3e9812d0858eb04b46f1b2bbcb4a02f0a917bad30994c12c24695253dcc008
2ed346bcbea262d0eed9790bd102be0ada9af09d8babb96a67ea002669d93d78
```
