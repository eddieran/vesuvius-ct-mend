FROM debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c AS compile
RUN apt-get -q update && apt-get install -y --no-install-recommends \
    g++ libceres-dev libopencv-core-dev libopencv-imgproc-dev
WORKDIR /src
COPY upstream/ upstream/
COPY koiter/ koiter/
ENV CXXFLAGS="-std=c++17 -O2 -ffp-contract=off -I/usr/include/eigen3 -I/usr/include/opencv4"
# Both files define the baseline. Link only the pinned upstream implementation to the driver.
RUN --network=none g++ $CXXFLAGS -Iupstream -c upstream/InpaintSurface.cpp -o baseline.o && \
    g++ $CXXFLAGS -Ikoiter -DinpaintSurfaceHoles=unusedPRBaseline \
        -c koiter/InpaintSurface.cpp -o koiter.o
COPY runner.cpp .
RUN --network=none g++ $CXXFLAGS -Ikoiter runner.cpp baseline.o koiter.o \
    -lceres -lglog -lopencv_imgproc -lopencv_core -o /inpaint

FROM debian:bookworm-slim@sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c
RUN apt-get -q update && apt-get install -y --no-install-recommends \
    libceres3 libopencv-core406 libopencv-imgproc406
COPY --from=compile /inpaint /usr/local/bin/inpaint
USER 65534:65534
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ENTRYPOINT ["/usr/local/bin/inpaint"]
