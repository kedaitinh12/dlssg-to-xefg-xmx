# What XeMFG for Linux is made from

- **[dlssg-to-xefg-linux](https://github.com/FakeMichau/dlssg-to-xefg-linux)** by FakeMichau and its contributors, GPL-3.0, commit `1a0c593`: all of `src` and most of `package` to begin with. What
  this project has changed since is in the repository's history.
- Parts of that are from **[Valarck's fork of dlssg-to-xefg](https://github.com/Valarck82/xefg-FakeMichau-tuned-by-Valarck)**, GPL-3.0 (`src/Products.h`, the kernels for RDNA 2).
- **[zstd](third_party/zstd)**, BSD-3-Clause, Copyright (c) Meta Platforms, Inc. and affiliates.
- **[dxil-spirv](https://github.com/HansKristian-Work/dxil-spirv)**, MIT, Copyright (c) Hans-Kristian Arntzen for Valve Corporation, linked into the library.
- **[DirectX-Headers](https://github.com/microsoft/DirectX-Headers)**, MIT, and **[Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers)**, Apache-2.0 or MIT, to build with.
- `src/optiscaler_plugin.h` is OptiScaler's, MIT.

XeFG is Intel's. Nothing of `libxess_fg.dll` is in this repository's `linux` folder or in the package: the library reads the file that you put next to it.
