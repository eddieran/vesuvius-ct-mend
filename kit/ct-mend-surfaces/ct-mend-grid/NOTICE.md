# Sources and scope

This is a local review build. A license for the original software is pending the author's decision. It contains source, test fixtures generated in code, public file names and hashes, and numerical analysis. It includes no scan tiles, mesh arrays, pretrained weights, Docker images or copies of the comparison projects.

## Scans and meshes

The [Vesuvius Challenge CT Scans of Herculaneum Papyri](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/) are supplied under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Credit the Vesuvius Challenge and retain the data terms when using its material. The scripts locally crop, resample and annotate the scans, withhold parts of released meshes and generate modified mesh candidates. The images and new mesh proposals are derivatives. The inputs remain subject to their own terms. File-level source IDs are in docs/registered/demo.sha256. Data credit to Giorgio Angelotti et al.

## Comparisons and prior work

- [ScrollPrize/villa InpaintSurface](https://github.com/ScrollPrize/villa/blob/9adb258d71716921549a73e20a0c6a15cc195cf9/volume-cartographer/core/src/InpaintSurface.cpp) supplies the native baseline used in the larger comparison outside this demo.
- [Koiter PR 3090](https://github.com/ScrollPrize/villa/pull/3090) and [its pinned implementation](https://github.com/kingsgold/villa/tree/2182494f6ac5222f10158f51f6797e8ea2388b5a) supply both the original call and a separately identified scale adaptation. The native wrapper is local. Each upstream source retains its original terms.
- [tifxyz-gapfill](https://github.com/ARaggedyHeart/tifxyz-gapfill/tree/be7ac6cc0cbceb7043df73731e21bee76b9fc764) uses local orientation and normal offsets and provides the natural-gap example. Copyright (c) 2026 Recordline contributors, MIT. The adapter retrieves and verifies two modules and their LICENSE on request.
- Related methods include [recto-bridge](https://github.com/SuperSourApple/recto-bridge/blob/main/docs/method.md) and [the VC3D orientation integration discussion](https://github.com/ScrollPrize/villa/pull/2889). No claim of priority is made for orientation integration.
