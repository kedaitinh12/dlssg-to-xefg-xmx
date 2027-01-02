# Third-party notices

## OpenSR

`third_party/opensr/opensr_api.h` is the C API of [OpenSR](https://github.com/OpenNeuralRendering/OpenSR) (`runtime/include/opensr_api.h` at commit `c692928`),
Copyright (c) 2026 OpenNR, GPL-3.0-or-later (`third_party/opensr/LICENSE`). The standalone calls the player's own `OpenSrRuntime.dll` through it
(`src/standalone/front/UpscalerOpenSr.cpp`). Neither that dll nor NVIDIA's `nvngx_dlss.dll` is in this repository. The
standalone package has OpenSR's release 0.1.6 with its license and its source (`docs/PACKAGES.md`).

## OpenRR

`third_party/openrr/opennr_rr_api.h` is the C API of [OpenRR](https://github.com/OpenNeuralRendering/OpenRR) (`runtime/include/opennr_rr_api.h` at commit `19e9e2e`),
Copyright (c) 2026 OpenNR, GPL-3.0-or-later (`third_party/openrr/LICENSE`). `src/rr/OpenRr.cpp` calls the player's own `OpenNrRrRuntime.dll` through it, and
which of NGX's inputs it gives as what is after `asi/src/rr_asi_main.cpp` of the same commit. Neither that dll nor NVIDIA's `nvngx_dlssd.dll` is in this
repository. The package for OptiScaler has OpenRR's release 0.2.4 with its license and its source (`docs/PACKAGES.md`).

## MFG-Unlocker

`src/MfgPort/` and the model port in `src/MfgKernels.cpp` are ported from
[MFG-Unlocker](https://github.com/dashdogy/MFG-Unlocker), specifically `source/native/xess/runtime_layout.h`,
`runtime_layout.generated.h`, `runtime_payload.*`, `port/model_port.h`, `port/shader_port.h`, the tensor-core
route and kernels in `xess/cuda/`, and the NVAPI ownership helpers in `adapter_discovery.h` and `overlay_native.h`.

`src/ngx/dlss_sr.cpp`, `dlss_sr.h` and `dlss_sr_policy.h` (the presets of DLSS Super Resolution and Ray Reconstruction) and
`tests/ngx/dlss_sr_test.cpp` are its version 1.8.1's `source/native/dlss_sr.*`, `dlss_sr_policy.h` and
`tests/ampere_runtime/sr_preset_tests.cpp`, without `dlss_sr_override.h`.

MIT License, Copyright (c) 2026 Michael Robles. The build writes a copy next to the generated program set. The full text
is reproduced here:

```
MIT License

Copyright (c) 2026 Michael Robles

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Intel XeSS Frame Generation program data

This project does not ship Intel's XeSS SDK binaries, model weights or tensors, and it does not commit the ported
program set either. The build downloads MFG-Unlocker's pinned v1.7.0 release dll, extracts `xefg_mfg_programs\programs.tsv`
and the DXIL programs it lists, and verifies them against MFG-Unlocker's pinned manifest SHA-256. The dll reads that set
from next to itself at runtime. The release dll itself is not redistributed by this project.

That program data is derived from programs in Intel's XeSS SDK and is not covered by MFG-Unlocker's MIT license; it
remains subject to Intel's license terms for the XeSS SDK. MFG-Unlocker's own description of it is in
`source/native/xess/XEFG-PROGRAMS-NOTICE.txt`.

## dxil-spirv
`src/vulkan/DxilSpirv.cpp` translates XeFG's shaders for Vulkan with **[dxil-spirv](https://github.com/HansKristian-Work/dxil-spirv)** (MIT, Copyright (c) 2019-2022 Hans-Kristian Arntzen for
Valve Corporation), which is linked into the dll at the commit in `.github/actions/dxil-spirv`, with the changes in `xemfg.patch` there. Its license and those of its parts are in
`third_party/dxil_spirv/LICENSE.txt`. How XeFG's programs are translated with it is after **[dlssg-to-xefg-linux](https://github.com/FakeMichau/dlssg-to-xefg-linux)** (`D3D12OnVk.cpp`, FakeMichau, GPL-3.0).

## NVIDIA and the tensor-core kernels

`src/MfgPort/Cuda/` contains MFG-Unlocker's XeFG tensor-core route and kernels, covered by the MIT text above. The
tensor-core fatbin is extracted at build time from MFG-Unlocker's pinned release DLL (RCDATA 7300, SHA-256
`2ffae52e…`), where it was built with CUDA Toolkit 13.2. The optional `CudaRoot` source build compiles
`xefg_cuda_layers.cu` with CUDA 13.2 instead. The dll does not link or ship the CUDA runtime. The route calls NVIDIA's
D3D12 NvAPI extensions in the installed driver at runtime. The NVIDIA driver and CUDA Toolkit are subject to NVIDIA's
terms; this project does not redistribute the CUDA Toolkit.

Intel and XeSS are trademarks of Intel Corporation or its subsidiaries.

## Coldwood1026/OptiScaler & Magpie Experimental

`src/host/XeFgPatchTransaction.h` and the XeFG unlock byte-pattern cross-checks in `src/host/XeFgHostPolicy.h`
incorporate transactional patching and unlock site designs adapted from:

- [Coldwood1026/OptiScaler](https://github.com/Coldwood1026/OptiScaler) (`@70676c5`, `XeFGUnlock.h`, `XeFGPacing.h`, GPL-3.0).
- [Magpie Experimental 0.7.1](https://github.com/SAOG0721/Magpie/releases/tag/v0.7.1-experimental) (`XeSSFGPatchTransaction.h`, `XeSSFGCompatibility.h`, `XeSSFGPacing.h`, GPL-3.0).

## Upstream dlssg-to-xefg

`src/MfgPort/HalfInputs.hlsl`, `src/MfgPort/HalfInputs.h` and the reading of depths that are integers (`R32_UINT`, archive `6ecb166`), `src/MfgPort/XeFGSplatPadded.hlsl`,
`src/MfgPort/XeFGSplatPadded.h`, the `SPLAT_PADDED` edge-padding variant in `src/MfgPort/splat_motion_aware.hlsl`,
`src/MfgPort/XeFGFlowUp.hlsl`, `src/MfgPort/XeFGFlowUp.h`, and the OptiScaler HUD timing idle gate
(`Timing::Wanted`), the `CalledFrom` return-address + stack-walk fallback pattern in `src/Util.h`, and the vkd3d-proton
D3D12-to-Vulkan interop layer (`ID3D12DXVKInteropDevice` / `ID3D12DXVKInteropDevice1`, RADV cooperative-matrix feature
probe, resource/layout mapping, Begin/End command-buffer interop, and frame-pair side-switch policy in
`src/vulkan/Vkd3dInterop.h`, `src/vulkan/Vkd3dInterop.cpp`, and `src/vulkan/Vkd3dInteropPolicy.h`, adapted from upstream
`src/Exports.cpp:19–47, 109–243, 368–398`) and the Model-18 D3D12 `DotProduct` NetworkPort (`src/MfgPort/Dp4aNetworkPort.h`, `src/MfgPort/Dp4aNetworkPort.cpp`,
adapted from upstream `src/NetworkPort.cpp`, archive SHA-256 `be841cbd7eb2`, 2026-12-13) together with its precompiled
DXIL shader headers (`src/MfgPort/Dp4aShaders/PortDot.h`, `PortDotDxil.h`, `PortCoarse.h`, `PortRefine.h`,
`PortRefineDot.h`, and `PortUNetUp.h`), and the SPIR-V dot-product accumulate fusion pass (`FuseDotAccumulate` in
`src/vulkan/SpirvDotFuse.h`, ported from upstream `src/D3D12OnVk.cpp:1248`, archive SHA-256 `3328e2406d6a`, 2026-12-13)
are ported or adapted from upstream
[dlssg-to-xefg](https://github.com/FakeMichau/dlssg-to-xefg) (GPL-3.0-or-later).

## larp-dilih (DropItLikeItsHot)

The startup Windows TDR registry diagnostic (`TdrLevel`, `TdrDelay`, `TdrDdiDelay` logging and `TdrLevel` 0/1 warning
in `src/Log.cpp` and `src/vulkan/Vkd3dInteropPolicy.h`) is adapted from `crates/larp-gpu/src/tdr.rs` in
`larp-dilih` (DropItLikeItsHot v1.3.2, GPL-3.0-or-later).

The opt-in motion-vector edge pre-pass (`kMvEdgeFixHlsl` in `src/HudTierPass.cpp`, `src/vulkan/shaders/xefg_mv_edge_fix.comp` and the CPU reference logic in
`src/MvEdgeFixPolicy.h`) adapts pass 1 from `crates/larp-gpu/src/mvfg.hlsl` in `larp` (DropItLikeItsHot, by CNF,
based on VIctory by Marvisak and its contributors; GNU General Public License v3, GPL-3.0-or-later).

## xiaohu-launcher

`LimitStart` in `src/standalone/PacerPolicy.h` (a game's limit is waited for at the start of a picture, in step with when that is
due, by a lead that goes up at once and comes down slowly) follows `crates/xiaohu-gpu/src/reflex/start.rs` of
[xiaohu-launcher](https://github.com/larpxiaohu/xiaohu-launcher) (`@3e0a7d7`, GPL-3.0-or-later), in code of its own.

## MFG Unlocker

The MinHook inline-hook host attach pattern, `PreferHostCopy` (`SelectPreferredHostModule`) module selection,
and `HostRedirectedEntry` (`DecodeEntryJump` / `IsHostRedirectedEntry`) jump-redirection yield check in
`src/host/XeFgHostPolicy.h` and `src/host/XeFgHost.cpp` are ported from
[MFG Unlocker](https://github.com/Dashdogy/MFG-Unlocker) (`universal_hooks.cpp`, V1.7.3, MIT License).

## LinAlg 16x32x8 for NVIDIA (v17r81)

The 16x32x8 layout of `src/MfgPort/Wmma/xefg_linalg_layers.hlsl` (`LINALG_K32`: two adjacent taps as one 32-byte K
from overlapping 16-byte window rows, the third tap against zero weights, two 8-column accumulator halves) follows
`src/shaders/PortLinAlg.hlsli` (LINALG 2) of upstream [dlssg-to-xefg](https://github.com/FakeMichau/dlssg-to-xefg)
(GNU General Public License v3).

## AMD LinAlg unlock for RDNA 3 (v17r90)

`src/AmdLinAlgUnlock.cpp` is a port of `AmdLinAlgUnlock.cpp`, shipped with upstream
[dlssg-to-xefg](https://github.com/FakeMichau/dlssg-to-xefg) (GNU General Public License v3): redirect of the DriverStore
`amdxc64.dll` to a user-supplied newer AMD user-mode driver, and the GetCaps LinearAlgebraTier (1110) 0 -> 1.0 override
behind `OpenAdapter12`. No AMD driver file is distributed with this mod.

## Vulkan DP4A Performance SPIR-V shaders (v17r115 / V1)

The Vulkan DP4A Performance shader sources in `src/MfgPort/Dp4aShaders/src/` (`PortConvDot.comp`,
`PortUNetConvDot.comp`, `PortUNetUp.comp`, `PortCoarse.hlsl`, `PortRefine.hlsl`, and `PortUNetUp.hlsl`) are
copied verbatim from upstream [dlssg-to-xefg](https://github.com/FakeMichau/dlssg-to-xefg) (GNU General Public
License v3, archive `dlssg-to-xefg-master (12).zip`, SHA-256
`542e344197cfde79341b2ec11766135297eff698ece52352221cbecbeed92724`). `PortConvDot.comp` is the one of commit `5ce0216`, and
`PortUNetConvDot.comp` has that commit's changes: the kernels for AMD's own Vulkan driver (`LLPC`), whose shapes and passes of spirv-opt
(`LLPC_CONVS`, `LLPC_UNET` and `LLPC_PASSES` in `tools/BuildXeFgDp4aVulkan.py`) are from its `build.py`.
That AMD's own Vulkan driver unrolls no loop in Red Dead Redemption 2 on RDNA 4, for which the matrix kernels are there with their small loops written out
(`unroll` in `tools/GenerateXeFgCoopMat.py`), was found by the author of OpenSR (0.1.6, `vk_twin.cpp`, GPL-3.0). How it's dealt with here is this mod's.

### Lowered inputs and video memory (dlssg-to-xefg, Build 30)
- `xefg_splat_policy::JitterInCells` in `src/MfgPort/SplatPaddedPolicy.h` (the camera's jitter goes with the size of the depth) and
  `xefg_dp4a_perf::MemoryRetry` with its use in `src/MfgPort/Dp4aNetworkPort.cpp` (the networks' buffers are asked for again when
  the card's memory was full) follow **dlssg-to-xefg** Build 30 (commit `8a280d9`, FakeMichau, GPL-3.0). That the results of the measurement
  can be copied as one line is an idea of the same build; no code of it is used for that.

### O1a Queue Overlap (Delta-FG / dlssg-to-xefg)
- The O1a D3D12 host queue overlap design (`src/OverlapPolicy.h`, `src/QueueHooks.cpp`) is derived from **dlssg-to-xefg** (FakeMichau, GPL-3.0) and **Delta-FG** (Valarck82/Delta-FG build 37–45, GPL-3.0).
- O1b, its frame pacing (`src/OverlapPacerPolicy.h`): the rule, the bounds and the states are those of `framegen/overlap/FGOverlapPacer.cpp` of **OptiScaler** (commit `8dd0d6c`, FakeMichau, GPL-3.0), with the wait moved from the game's Present to its next submit.

## Delta-FG

`third_party/delta_fg/DeltaWarp.comp`, `third_party/delta_fg/DeltaWarp.inl`,
`third_party/delta_fg/DeltaWarp.hlsl`, `third_party/delta_fg/DeltaOptical.comp`,
`third_party/delta_fg/DeltaMotionMap.comp`, `third_party/delta_fg/DeltaMotionMap.glsl`,
`third_party/delta_fg/DeltaWarpMap.comp`, `third_party/delta_fg/DeltaCompositionQuads.comp`,
and the compiled SPIR-V / DXIL artifacts in `third_party/delta_fg/` are derived from
[Valarck82/Delta-FG](https://github.com/Valarck82/Delta-FG) (Valarck: OpticalCompose Build 49–50,
motion map Build 57–58 `e8aaf00`, and optimized map warp / quad composition Build 61 `2aab793`),
licensed under the GNU General Public License v3.0 (GPL-3.0). See `third_party/delta_fg/LICENSE`
and the repository root `LICENSE` for the full license text.

Fork arithmetic modifications in W1c (only two locations):
- `DeltaOptical.comp` (`MAP` branch only; non-`MAP` `DeltaCompose` untouched) and
  `DeltaCompositionQuads.comp` compute `vec2(flowLast.xy) / flowStep.xy` and
  `flowStep.w / (1.0 - flowStep.w)` on the GPU instead of receiving CPU-predivided values,
  matching XeFG/RDNA 2 division rounding.
- On the unrounded map path (`DeltaComposeMap` / `DeltaComposeQuads`), most pixels are identical
  or within 1/1023 of stock XeFG; on RDNA 2 hardware, a few pixels on high-contrast edges can
  differ by up to 4/1023. `DeltaComposeMapRounded` is verified bit-exact on llvmpipe (not claimed
  bit-exact on real GPU hardware).

### M1 In-Game Feature Measurement (Delta-FG)
- The M1 in-game per-feature A/B measurement design (`src/Timing/AbPolicy.h`, `tools/xefg_measure_test.bat`)
  is derived in concept from **Delta-FG** (*Measure and save frames* and *Measure the FG overlap*,
  Valarck82/Delta-FG Build 62, GPL-3.0).

### Constant weights for the rewritten warp (Valarck's dlssg-to-xefg)
- That NVIDIA's driver may gain by a warp whose weights are declared to be constant (`WarpConstantWeights`, `src/MfgPort/WarpTimes.cpp`), and after how many
  warps they can be, is from `src/TunedNative.inl` and `src/shaders/tuned/static_tables.py` of **Valarck's dlssg-to-xefg** (commit `b7fb324`, GPL-3.0). The code
  is this mod's: the root signature is made while the game starts, and the mod times both.

### P1 Performance Menu, SkipWaits (W3), and FastNetworks (W2) (Delta-FG)
- `src/vulkan/BarrierSkipper.h` (port of `DeltaWaits.h`) and the 6 RDNA 2 1440p SPIR-V network
  kernels in `third_party/delta_fg/networks/` (`DeltaCoarseStride2`, `DeltaRefineStride2`,
  `DeltaRefineConv`, `DeltaUNetLayer7`, `DeltaUNetLayer9`, `DeltaUNetLayer11`, plus
  `DeltaUNetQuads.glsl` and `build_networks.py`) are derived from **Delta-FG**
  (Valarck82/Delta-FG Build 62, archive #288, GPL-3.0).
- The DX12 ones: `third_party/delta_fg/DeltaUNetConvDot.hlsl` is `PortUNetConvDot.hlsl` by **FakeMichau** (dlssg-to-xefg, GPL-3.0)
  with the changes of **Delta-FG**'s `kernels/build_networks_dxil.py` (Builds 59 and 73, GPL-3.0). `src/MfgPort/Dp4aFastKernels.h` has
  how Delta-FG splits the work of those kernels and of `PortConvDot.hlsl`. Both upstream shaders are unchanged in
  `src/MfgPort/Dp4aShaders/src/`.
- The shapes of the Vulkan kernels for RADV on RDNA 2, at every size (`ACO_COARSE`, `ACO_REFINE`, `ACO_UNET` and `aco_conv_source` in
  `tools/BuildXeFgDp4aVulkan.py`) are those of **Valarck's dlssg-to-xefg** (v19.1, commit `cab25e8`: `build_aco.py` and `build_aco_unet.py`, GPL-3.0).
- `src/MfgPort/Dp4aShaders/src/PortUNetUp16.comp`, the U-Net's upsample in 16-bit lanes on Vulkan, is derived from `AcoUp.comp` of
  **Valarck's dlssg-to-xefg** (v20, GPL-3.0).
- The U-Net's layers with fewer products on Vulkan (`src/MfgPort/Dp4aShaders/src/PortUNetProducts.comp`, `src/MfgPort/UNetProducts.h`, `ACO_PRODUCTS`,
  `product_lines` and `finish_product_template` in `tools/BuildXeFgDp4aVulkan.py`, and how XeFG's weights get into them in
  `src/MfgPort/Dp4aNetworkPort.cpp`) are after `TunedUNetProducts.comp`, `TunedProducts.h`, `build_unet_products.py` and `build_aco_unet.py` of
  **Valarck's dlssg-to-xefg** (v20.1, commit `4c0aca3`, GPL-3.0).
- The comparison of the faster kernels with the usual ones as the game runs (`PortTensorSums.comp`, `PortTensorSums.hlsl`, and `Trial` in `src/MfgPort/Dp4aNetworkPort.cpp`) is after
  `PortTensorHash.comp` and `CompareSets` of **dlssg-to-xefg** by **FakeMichau** (commit `39dcd73`, GPL-3.0).
- `StoredFormat` in `src/FrameGenerator.cpp` (a copy of a game's texture always has a format that a view can have) is from **dlssg-to-xefg** by
  **FakeMichau** (commit `39dcd73`, GPL-3.0).

### The U-Net at a part of its size (Delta-FG)
- `src/MfgPort/Dp4aShaders/src/PortUNetDown.hlsl` and `PortUNetUpscale.hlsl`, the order of the passes around them in
  `src/MfgPort/Dp4aNetworkPort.cpp` and `tools/BuildUNetScale.py`, which compiles them and the U-Net's first and last layer for buffers into
  `PortUNetScale.h` (for Vulkan `scale_variants` in `tools/BuildXeFgDp4aVulkan.py`), are after `DeltaUNetDown.hlsl`, `DeltaUNetUpscale.hlsl`, `NetworkPort.cpp` and `build_unet_scale_dxil.py` of
  **Valarck82/Delta-FG** (Build 28 to 32, GPL-3.0).
- `IsSideFrame` in `src/MfgPort/NetworkPortPolicy.h` (`UNetSideHalf`: the frames of a pair away from its middle with the U-Net at half the size, in tensors of
  their own) is after `SideFrame` and `unetSideHalf` in its `NetworkPort.cpp` (GPL-3.0).
- That the U-Net's inner layers can be those of an earlier frame (`DeepReuse`, `src/MfgPort/DeepReusePolicy.h`) is after `DeepReuse` in `src/NetworkPort.cpp` of **Valarck's dlssg-to-xefg** (GPL-3.0).
  Which frame goes by which, when they have to run, and the code are this mod's. That the coarse motion network but for its last layer can be the one of an
  earlier picture (`CoarseReuse`) is after `coarseReuse` there.

### W1d D3D12 OpticalCompose and Build 63 Shader Optimizations (Delta-FG)
- The scalar `total()` / `found[]` precomputed ch12/ch19 sums and 16-bit flow index optimizations in
  `third_party/delta_fg/DeltaWarpMap.comp` and `DeltaCompositionQuads.comp`, and the HLSL ports
  `third_party/delta_fg/DeltaMotionMap.hlsli`, `DeltaMotionMap.hlsl`, `DeltaWarpMap.hlsl`,
  `DeltaCompose.hlsl`, and `DeltaCompositionQuads.hlsl` (plus their compiled `D12*.dxil` shaders),
  are derived from **Valarck82/Delta-FG** (Build 63–64, archive #290, GPL-3.0; the cells that a group of the motion map shares, its tree after Build 72).
- That they take every output size, 8-bit outputs, depth that isn't inverted (`NORMAL_DEPTH`) and motion vectors of the output's size (`FULL_MOTION`)
  follows **Valarck82/Delta-FG** Build 70 (GPL-3.0). `third_party/delta_fg/DeltaFlowMap.hlsl`, the `MODEL16` path of `DeltaWarpMap.hlsl` and
  `flowMoved()` in `DeltaFlow.hlsli`, which do the same for XeFG's model 16, are this mod's own; the rest of `DeltaFlow.hlsli` was in the compositions.
- `third_party/delta_fg/DeltaTurn.glsl`, `DeltaTurn.hlsli` and what the other shaders do with `TURNS` or the word of a turn (generated frames along the
  camera's turn, `src/CurvedFrames.h`) are this mod's own. The `*Turn.spv` are the Vulkan shaders above with `TURNS`; those without it are unchanged.

### Where the generated frames are written on D3D12 (xefg-FakeMichau-tuned-by-Valarck, build 131)
- That XeFG doesn't get the game's picture from 3x on, that this mod's composition writes it itself instead and says so, with a copy where it hasn't, and the log of
  which picture each frame goes to (`src/Timing/MfgOutputsPolicy.h`, `OfferedViewLocked` in `src/MfgPort/OpticalD3d12.cpp`, `src/FrameGenerator.cpp`) are after
  `DirectOutputUsable`, `GameOutput`, `NetworkPort::Wrote` and `LogOutputs` of **Valarck82/xefg-FakeMichau-tuned-by-Valarck** (commit `b7fb324`, GPL-3.0). The
  composition that says so is an idea of **Overclockers/XeFG-Native-ACO** (GPL-3.0). That it works with Cleaner UI's tiles as well, and that the later
  frames after a cut show the game's newest one, are this mod's.

### ColumnSplat (Delta-FG)
- `third_party/delta_fg/DeltaSplat.comp`, the `COLUMNS` path in `third_party/delta_fg/DeltaMotionMap.comp`,
  the compiled `DeltaSplatInverted.spv`, `DeltaSplatStandard.spv`, and `DeltaMotionMapColumns.spv` shaders,
  and the Vulkan column-splat policy (`src/vulkan/ColumnSplatPolicy.h`) are derived from
  **Valarck82/Delta-FG** (Build 64, archive #290, and the wait for a mapped pair after an undo, Build 75, GPL-3.0; 2-cell column splat design by Codex in that project).

### D3D12 ColumnSplat and Sharper Motion (Delta-FG / FakeMichau / Codex)
- `third_party/delta_fg/DeltaSplatClear.hlsl`, `DeltaSplat.hlsl`, the `COLUMNS` path in `DeltaMotionMap.hlsl`,
  `DeltaSharpQuads.hlsl`, and the D3D12 column-splat policy (`src/MfgPort/D3d12ColumnPolicy.h`) are derived from
  **Valarck82/Delta-FG** (Build 64–69, GPL-3.0), `SharpBlend` by **FakeMichau** (dlssg-to-xefg build 25, GPL-3.0),
  and the single-column splat design by Codex.

### D3D12 Tier 4 Cleaner UI (Delta-FG Build 71 to 78)
- `third_party/delta_fg/DeltaHudLists.hlsli`, `DeltaHud.hlsli`, `DeltaHudResetLists.hlsl`,
  `DeltaHudMask.hlsl`, `DeltaHudGrow.hlsl`, `DeltaHudNear.hlsl`, `DeltaHudLayer.hlsl`,
  `DeltaHudTiles.hlsl`, and the `LIST` / `HUD` / `LAYER` paths in `DeltaCompositionQuads.hlsl`
  and `DeltaSharpQuads.hlsl` are ported from **Valarck82/Delta-FG** (Build 70–71, and as they are
  in Build 80, commit `c1f97c2`: the picture that the interface is told apart from, the runs of eight pairs, the tiles that are left alone, a light
  that goes with the camera, which isn't interface, a mark over it, a map that scrolls and a menu that has been closed, and Build 82, commit `6a0342d`: a small
  dot where tiles meet, GPL-3.0), as are the numbers of the pairs in `src/MfgPort/OpticalD3d12Policy.h`.
- `src/MfgPort/KernelCreate.h` (a kernel that the driver refuses is tried a second time, and the module that took the call goes to the log) is written after
  `xefg/src/NetworkPort.cpp` of **Valarck82/Delta-FG** (Build 78, GPL-3.0).
- That a faster kernel and the ordinary one take turns in the game and the quicker one stays (`src/MfgPort/KernelTrialPolicy.h`, `KernelTimes.h`) is an idea of
  **Valarck82/Delta-FG** (v21, `src/aco/Trial.h`, GPL-3.0). The code is this mod's.
- `src/DriverOptimize.h` (NVIDIA's driver is asked to finish the optimization of the generator's shaders) is written after `DriverOptimizes` in
  `src/FrameGenerator.cpp` of **Valarck's dlssg-to-xefg** (build 98, v18.1, GPL-3.0). That it stays asked for while a rewritten warp runs, until no frames are
  generated, is as in its v22, and that it is asked for by default, but only for that, as in its v24.1.
- That the card is taken for the one that its Vulkan driver is of, whatever it says it is (`DriverVendor` in `src/vulkan/VulkanPolicy.h`), is after `RealVendor::VulkanVendor` of
  its v25 (GPL-3.0).
- The form of Sharper motion's compositions for AMD's Windows driver (`STRAIGHT` in `third_party/delta_fg/build80/DeltaSharpQuads.comp`, the
  `DeltaSharp*Straight.spv`) is after `SharpBlend.hlsl` of **FakeMichau** (dlssg-to-xefg, GPL-3.0). That his pass is clean where the usual one leaves columns
  of black pixels is from **Valarck's dlssg-to-xefg** (build 117, v22, GPL-3.0), which goes back to his pass there.
- The compositions in waves of 32 (`COMPOSE_WAVE` in `DeltaSharpQuads.hlsl` and `DeltaCompositionQuads.hlsl`) follow **Valarck82/Delta-FG** after Build 71 (GPL-3.0).
- `third_party/delta_fg/DeltaHudless.hlsli` (Sharper motion where XeFG adds the game's interface) is ported from **Valarck82/Delta-FG** (Build 75, GPL-3.0).
- `FULL` in `third_party/delta_fg/DeltaSharpQuads.hlsl` (motion vectors of the output's size) is ported from **Valarck82/Delta-FG** (Build 80, GPL-3.0).
- *Sharper edge* (`src/SharperEdge.h`, `edgeStep` in `DeltaMotionMap.hlsli`): that only a vector that points past the picture's edge is dropped is
  **FakeMichau**'s (dlssg-to-xefg build 35, commit `879481c`, GPL-3.0). That it is done by the steps of XeFG's pattern instead of by the passes is this mod's.

### Vulkan Sharper motion, Cleaner UI and warp colors for every output (Delta-FG Build 80 to 82)
- `third_party/delta_fg/build80/` and what is compiled of it (`DeltaSharp*.spv`, `DeltaQuads*.spv`, `DeltaHud*.spv` and `DeltaMotionMapOthers.spv`, taken from its headers
  by `tools/BuildDeltaWarp.py` with the bindings that this route has) are **Valarck82/Delta-FG**'s (Build 80, and `DeltaHud.glsl` and `DeltaHudLayer.comp` as in
  Build 82, commit `6a0342d`, GPL-3.0), with `SharpBlend` by **FakeMichau** (dlssg-to-xefg build 25, GPL-3.0). What `MODEL16` adds to them, to
  `DeltaWarpMap.comp` and to `DeltaOptical.comp`, and `DeltaFlowMap.comp` with `DeltaFlow.glsl` (the optical flow of XeFG's model 16), are this mod's. The order of the passes, their images and constants in `src/vulkan/xvk_commandlist.cpp`,
  `src/vulkan/DeferredWindow.h` and `src/vulkan/VulkanPolicy.h` follow its `OpticalDispatch` (`DeltaOptical.inl`, `DeltaMap.h`).
- That warp colors in the composition take 8-bit outputs, depth that isn't inverted, motion vectors of the output's size and every output size on
  Vulkan (`kOpticalModes`, `OpticalAnyFormat`) follows its Build 70 (`DeltaOptical.inl`, `DeltaWarp.inl`).

### Cleaner UI by the game's picture without its interface (xefg-FakeMichau-tuned-by-Valarck, v13 to v15)
- `third_party/delta_fg/build80/DeltaHudBare.comp`, `DeltaHudBare.glsl`, `DeltaHudApart.glsl`, `DeltaHudSway.comp` and `DeltaHudSway.glsl`, the `BARE` and `SWAY` parts
  of `DeltaHudTiles.comp`, `DeltaCompositionQuads.comp` and `DeltaHudLists.glsl` there, and what is compiled of them (`DeltaHudBare.spv`, `DeltaHudSway*.spv`,
  `DeltaHudTiles*Bare.spv`, `DeltaQuads*Bare.spv` and `DeltaQuads*Sway.spv`) are **Valarck82/xefg-FakeMichau-tuned-by-Valarck**'s (`Tuned*` there, commit `424b3f3`,
  `DeltaHudBare.glsl` as in v15, commit `6956bfb`, and `DeltaHudSway.comp` as in v23.1, commit `17c905b`, GPL-3.0). What `MODEL16` adds to them is this mod's.
- `src/HudlessColors.h`, which learns how something changes the colors after that picture, is its `TunedColors.h`, and `src/HudlessMatch.{h,cpp}` with the two shaders in it follow
  its `TunedMatch.inl`, `TunedTakeHudless.hlsl` and `TunedMatchHudless.hlsl` (v15, commit `6956bfb`, GPL-3.0). That what was learnt is kept while a menu is over the scene,
  there and in `HudBareWatch` and `HudColorsLink` of `src/MfgPort/OpticalD3d12Policy.h`, is of its commit `896d02c`, after v23.1.
- `third_party/delta_fg/DeltaHudApart.hlsli`, `DeltaHudBare.hlsl`, `DeltaHudBare.hlsli` and `DeltaHudSway.hlsl`, the `BARE` and `SWAY` parts of `DeltaHudTiles.hlsl` and
  `DeltaCompositionQuads.hlsl` and `HudBlurs` in `DeltaHudLists.hlsli` are ports of the same ones to HLSL, with its images in buffers.
- `HudBareWatch` and `HudBareWait` in `src/MfgPort/OpticalD3d12Policy.h`, which say whether that picture is of use, and the order, images and constants of these passes in
  `src/vulkan/xvk_commandlist.cpp` and `src/MfgPort/OpticalD3d12.cpp` follow its `TunedMap.h`, `TunedOptical.inl` and `FrameGenerator.cpp`. How soon the
  watch looks again at a picture that is the only way is that of its v20.1 (commit `4c0aca3`).
- That marks which move with the scene stay whole (`stuck`, `unlike` and `hudSway` in `DeltaHudBare.glsl` and `DeltaHudBare.hlsli`, `pairs` of `Through`) is of its v22.
- What finds the lines that a game draws in that picture too, as the ones of a scope (`DeltaHudDrawn.comp` and what is compiled of it, `DRAWN`, `MARKS` and `drawnAt` in
  `DeltaHudBare.glsl`, `DeltaCompositionQuads.comp` and `DeltaHudLists.glsl`), the tiles that only read from interface (`READS`), the tiles that are looked at by halves in
  `DeltaHudBare.comp` are of its v23 (commits `b10bec5`, `5306bf9` and `d8fbbb5`, GPL-3.0). That those lines are known pixel by pixel is of its v24
  (commit `7a4ac1f`, GPL-3.0), and what tells them from see-through sights, soft rims and marks whose color a mod changes of that one's second beta
  (commit `6bb4edb`, GPL-3.0), but for how soon XeFG's color is taken next to them, which is this mod's. When all tiles are looked at for them, what counts as looked
  at, and the smaller list for the pictures that are made here are of the commit `a98f93a` after that (GPL-3.0). That a scope's pixels are known one pair before is of
  its v25 (build 127, GPL-3.0), and so is that XeFG's debug lines need XeFG's own last pass. `DeltaHudDrawn.hlsl` and the same parts of the other files in HLSL are ports of them.
- That colors are learnt for a picture that is in use, too, where more differs than an interface makes (`Rough` in `HudBareWatch` and `HudColorsLink`), and that the log of
  the session before is kept (`log_dir::StartLog` in `src/LogDirPolicy.h`) are of the same v24.
- That Sharper motion stays off with AMD's Windows driver in Vulkan games (`SharperMotionIsRight` in `src/vulkan/VulkanPolicy.h`) goes by what its v22 found.


### Cleaner UI by pictures without interface that are made here (xefg-FakeMichau-tuned-by-Valarck, v16 to v17)

- `third_party/delta_fg/build80/DeltaHudMade.comp`, `MADE` in `DeltaHudBare.comp`, `DeltaHudBare.glsl` and `DeltaCompositionQuads.comp`, what tells
  interface for sure in `DeltaHud.comp`, `DeltaHudGrow.comp`, `DeltaHudNear.comp`, `DeltaHudLayer.comp` and `DeltaHudLists.glsl`, and the `.spv` made of them are
  **Valarck82/xefg-FakeMichau-tuned-by-Valarck**'s (`Tuned*` there, v17, commit `2de78a5`, GPL-3.0). `DeltaHudMade.hlsl` and the same parts of the other
  `DeltaHud*.hlsl` and of `DeltaCompositionQuads.hlsl` are ports of them. `follows`, in `DeltaHudBare.glsl` and `DeltaHudBare.hlsli`, is this mod's.
- The order of the passes (`src/MfgPort/OpticalD3d12.cpp`, `src/vulkan/xvk_commandlist.cpp`), a picture that is the only way (`HudBareWatch`, `HudColorsLink::Alone`,
  `EarlyLoader::HudlessFromNvngx`) and when changed colors are learnt again (`src/HudlessMatch.cpp`) follow its `TunedNative.inl`, `TunedOptical.inl`, `TunedMap.h`,
  `FrameGenerator.cpp`, `Plugin.cpp` and `TunedMatch.inl` of the same version.
- That `DeltaHud.comp` and `DeltaHudLayer.comp` (`DeltaHudMask.hlsl` and `DeltaHudLayer.hlsl`) keep interface over a scene of its own color, and know a piece of a
  letter by what is next to it, is its v18 (commit `ca63177`, GPL-3.0).

### Cleaner UI by the frame's alpha (upstream dlssg-to-xefg after build 28)

- `src/HudByAlpha.{h,cpp}` and `src/HudByAlphaPolicy.h`, which make a picture without interface from the shown one's alpha and the motion vectors, are
  `MakeBare`, `ReadAlpha` and `shaders/UiBare.hlsl` of **dlssg-to-xefg** by **FakeMichau** (commit `6ecb166`, GPL-3.0), as is `src/MfgPort/HdrConvert.{hlsl,h}`, which
  keeps the alpha for it. That the picture then goes through Cleaner UI's own passes, and its alpha says what is known, are this mod's.

### Padded splat and half-size inputs (upstream dlssg-to-xefg after build 25)
- `src/MfgPort/XeFGSplatPadded.{hlsl,h}` with the version for inverted depth (`XeFGSplatPaddedInverted.h`) and `src/MfgPort/HalfInputs.{hlsl,h}` for
  inputs smaller than the output are those of **dlssg-to-xefg** by **FakeMichau** (commit `ba2f839`, GPL-3.0).
- The rule for which cells are filled between pixels of one surface and which are padded, in those files and in the
  `SPLAT_PADDED` variant of `src/MfgPort/splat_motion_aware.hlsl`: archive `deab695`.
- That depth and motion vectors of different sizes are both given the smaller one (`src/FrameGenerator.cpp`, `src/MfgPort/SplatPaddedPolicy.h`), and that a
  real frame which wasn't captured ends the pair, follow **Valarck82/Delta-FG** (Build 78 and 79, commit `c1f97c2`, GPL-3.0).

### 16-bit HDR (upstream dlssg-to-xefg after build 25)
- `src/MfgPort/HdrConvert.{hlsl,h}` (scRGB to HDR10 and back) and the way `src/Hdr16.{h,cpp}` uses it are ported from **dlssg-to-xefg** by
  **FakeMichau** (commit `ba2f839`, GPL-3.0).

### Lens distortion (upstream dlssg-to-xefg, build 36)
- `src/MfgPort/Distort.{hlsl,h}`, which moves the depth and the motion vectors to where a game's distortion field has them, and what `src/LensInputs.{h,cpp}` gives it are
  `DistortInputs` and its shader of **dlssg-to-xefg** by **FakeMichau** (commit `c2ee449`, GPL-3.0), whose shader follows OptiScaler's `region_convert`.

### Intel XMX (upstream dlssg-to-xefg after build 25)
- `src/XmxUploads.{h,cpp}` (the XMX networks' constants read from the upload buffer), `src/VtableHooks.h` and the Intel side of
  `src/RealVendor.cpp` are ported from **dlssg-to-xefg** by **FakeMichau** (commit `ba2f839`, GPL-3.0).
- `src/xmx/XmxPasses.{h,cpp}` (flows once for a pair in the XMX network, the padded splat and Sharper motion there) is `BeginCm` and what goes with it in
  `src/NetworkPort.cpp` of **dlssg-to-xefg** by **FakeMichau** (commit `39dcd73`, GPL-3.0). `src/xmx/shaders` and the headers made from it, `src/xmx/*.h` but
  `XmxPasses.h`, are from the same commit. The motion map and when Sharper motion stands back in them come from Valarck's fork, as the files say.
  That a pair has a number, what may pass the splat that waits, how XeFG's buffers are found, that the mod's pipelines hang on XeFG's, and all of it for the
  frames of XeFG's own swap chain are this mod's.

### The U-Net in one chain on AMD's matrix cores (upstream dlssg-to-xefg)
- `src/MfgPort/Wmma/unet_chain` is `PortUNetConv.hlsl`, `PortUNetUp.hlsl` and `PortCoarse.hlsl` of **dlssg-to-xefg** by **FakeMichau** (GPL-3.0), whose
  kernels run model 18. RDNA 4's second set (`amd_ext_early`: `BLOCKS`, `LOAD4`, `POOL_REGS`, `WT_BASE`, `LANE_XOR` and which layer has which) is that of
  build 33. RDNA 3's second set (`amd_ext_rdna3_small`: its tiles, `BLOCKS` and `POOL_REGS` for that layout) is that of his
  **dlssg-to-xefg-linux** (commit `1a0c593`, `PortUNetConv.comp` and `build.py`, GPL-3.0). That the two take turns in the game (`TileTrials.h`) is this mod's. How that chain runs at a part of its size (step 0 on a tensor, step 11 by step 9's kernel) is after **Valarck**'s v22.1
  (`build_unet_wmma.py`, GPL-3.0), with the two passes named under *The U-Net at a part of its size*. The emulation for WARP and the check against plain sums (`tools/VerifyXeFgUNetChain.cpp`) are this mod's.

### The U-Net's machine code from ACO for RDNA 3, 3.5 and 4 (Overclockers' XeFG-Native-ACO)
- `src/MfgPort/Aco/kernels` is `pool_stripe.comp`, `pool_pairs.comp`, `stripe_conv.comp`, `decoder_cells.comp`, `tail_low_tile.comp` and `layout.glsl` of
  **XeFG-Native-ACO** by **Overclockers** (v14-preview, commit `27b8489`, GPL-3.0), unchanged. Which kernel runs which layer on which cards, what it is given and in
  how many groups (`AcoUNetPolicy.h`), its root signature, and how AMD's driver is given the machine code (`AcoUNetD3d12.h`) are from there, too, by way of
  **Valarck82/xefg-FakeMichau-tuned-by-Valarck** (commit `b7fb324`, `src/aco/Overclockers.h`, `OverclockersDirect.h`, `Direct22.h` and `Check.h`, GPL-3.0). So is the
  idea to compare every step in the game before it is used. None of AMD's headers is here.
- `src/MfgPort/Aco/aco_unet.bin` is what `tools/aco` makes of these files with the compiler of **Mesa** 25.2.8 (ACO, MIT), and nobody else's compiled kernels are in it.
  `tools/aco/patch_mesa.py`, `compile_null.cpp` and `BuildAcoUNet.py` are after Valarck's `experiments/aco-win-rdna2` (`patch_mesa.py`, `dump.inc`,
  `compile_null.cpp`, `overclockers_objects.py`, GPL-3.0), and the code they make is the same. RDNA 3.5's four chips are this mod's. Which card's number is which chip is from
  the **PCI ID Repository** (`pci.ids`, GPL-2.0-or-later or BSD-3-Clause) and Mesa, and a chip's number in an ELF from **LLVM** (`ELF.h`, Apache-2.0 with LLVM exceptions).
- `src/MfgPort/Aco/kernels/sweep_conv.comp` and `sweep_pool.comp` (GPL-3.0-only) do the work of `stripe_conv.comp` and `pool_stripe.comp`, whose bindings, constants and scales
  they have. That a wave walks down the picture with its weights in registers and reads each row once for the three rows that it belongs to is after **d4r**
  (`fg/dlssg/translator/rdna3_sweep.py`, `fg/dlssg/t1/_sweep.py`, Copyright 2026 itchyfeetleech, project **dlssg-amd**, and the d4r contributors, GPL-3.0-only).
- That AMD's Vulkan driver for Windows takes the same machine code inside a binary of `VK_KHR_pipeline_binary` (`src/MfgPort/Aco/AcoPalBinary.h`, `src/vulkan/AcoVulkanDriver.h`)
  is the method of **d4r** by **countervolts** (GPL-3.0-only). The code for it is this mod's own, and none of d4r's shaders or compiled kernels is here.
- `tests/aco/emulator.h` and the check in `aco_unet_test.cpp` are after `check_unet.cpp` and `check_overclockers.cpp` there (GPL-3.0).
- `src/MfgPort/Aco/kernels/tail_compose.comp` (the last layer and the composition in one) is `experiments/native-aco/kernels/tail_compose_map.comp` of XeFG-Native-ACO
  v14-preview by way of Valarck's `src/aco/overclockers/tail_compose.comp` (same commits, GPL-3.0), changed: it reads this mod's motion map, flow map and turn of the
  camera, all of its buffers by address. That the step waits for the composition, is recorded late if another one comes (`src/MfgPort/Aco/AcoCompose.h`), and how both
  pictures are compared, are after `DeferTail`, `LateTail` and `MeasureCompose` of Valarck's `src/TunedNative.inl` (GPL-3.0), `tests/aco/compose.h` after
  `check_overclockers.cpp`.
- `src/MfgPort/Aco/aco_rdna2.bin`, for RX 6000 and the other chips of RDNA 2, is what `tools/aco/BuildAcoRdna2.py` makes with the same compiler of this mod's kernels for these cards on Vulkan
  (see above, in shapes of Valarck's) and of his layers 7 and 9 (`third_party/delta_fg/networks`). That ACO's code for such kernels can be given to AMD's Direct3D 12 driver, the metadata that an
  RX 6000's driver takes, and the layers in plain sums of `tests/aco/aco_rdna2_test.cpp` are from `experiments/aco-win-rdna2` and `src/aco` of **Valarck's dlssg-to-xefg** (GPL-3.0). None of his
  compiled objects is used.

### The U-Net in one chain on tensor cores (upstream dlssg-to-xefg after build 25)
- `src/MfgPort/Cuda/xefg_cuda_chain.cu` (the kernels, how weights and tensors lie in memory), `xefg_cuda_chain_variants.inc` and
  `xefg_cuda_chain_picks.inc` (which kernel at which resolution on which cards) are ported from `src/shaders/PortCuda.cu`,
  `PortCudaLayout.h`, `PortCudaVariants.inc` and `PortCudaTuning.inc` of **dlssg-to-xefg** by **FakeMichau** (commit `ba2f839`,
  GPL-3.0), whose kernels run model 18. Its compiled kernels aren't used: the build compiles these. That it can run at a part of its size is after
  **Valarck**'s v22 (`PortCudaCopy.hlsl` with `HALF`, GPL-3.0); `chain_in_part` and `chain_out_part` are this mod's.
- `src/MfgPort/Cuda/xefg_cuda_device.h` and `xefg_cuda_flow.h` are parts of MFG-Unlocker's `xefg_cuda_layers.cu` (MIT, above).

## From d4r, for frame generation
- `src/SkipHint.h` and what `FrameGenerator.cpp` and `VulkanRuntime.cpp` do with it: that a frame which couldn't be generated is told to the caller in
  `DLSSG.OutputDisableInterpolation` is after the DLSS-G host in **d4r** (`fg/dlssg/host/dlssg_host.cpp`, `showRealFrame`, Copyright 2026 itchyfeetleech,
  project **dlssg-amd**, and the d4r contributors, GPL-3.0-only). What the buffer is comes from NVIDIA's public header, none of which is here.
- `src/AmdFlipMeterReg.h`, `RouteSteps`, and guide 05: the choices in OptiScaler with which AMD's driver times the frames, and the measurements, are from d4r
  (`packaging/plugin.settings`, `packaging/windows/fg_install.py`, `docs/frame-generation.md`, Copyright 2026 countervolts and the d4r contributors, GPL-3.0-only).
- `src/CameraFit.h` and `src/CameraRows.*` (GPL-3.0-only): that the game's camera is compared with its motion vectors at 48 x 27 places before it is trusted, and what counts as an answer, are after the
  DLSS-G host in d4r (`fg/dlssg/host/camera_fix.h`, `compare` and `Trust`, Copyright 2026 itchyfeetleech, project **dlssg-amd**, and the d4r contributors, GPL-3.0-only).
- `src/MfgPort/Wmma/BarrierCount.h` (GPL-3.0-only) and what `wmma_route.cpp` does with it: that the barriers between two kernels wait for the next one and go in one call, and which of them may, is after
  `holdBarriers` and `flushHeld` in d4r's `fg/dlssg/host/cubin_d3d12.cpp` (the same copyright, GPL-3.0-only).
- `tools/package/Setup.bat` (GPL-3.0-only): how `OptiScaler.ini` is read and changed without touching the rest of it, the record for the way back, and how OptiScaler and its folders are found, are after
  d4r's `packaging/windows/optiscaler_plugin.ps1`, `packaging/plugin.settings` and `packaging/d4r-check.ps1` (the same copyright, GPL-3.0-only).

## Ray reconstruction for Radeon
- `src/rr`: how the inputs of DLSS Ray Reconstruction become those of AMD's denoiser, and what it is asked, is after **d4r** (`tools/windows/fsr_rr_backend.cpp`,
  `rr_ngx_snapshot.h`, `fsr_rr_prepare.hlsl`, `fsr_rr_compose.hlsl`, Copyright 2026 countervolts and the d4r contributors, GPL-3.0-only). The split of the
  light into two parts by their albedo comes from **Zach Hembree**'s OptiScaler branch `ffx-denoise-experimental` and **burak113**'s continuation of it
  (GPL-3.0). `RayReconstruction.cpp` and `RrShaders.h` are GPL-3.0-only for that. `RrSwitches.h`, which of the game's inputs the denoiser gets and what is
  known of Cyberpunk 2077, is after d4r's `tools/d4r_fsr_rr_backend.inl` and `kernels/support/fsr_rr_prepare.comp` (the same copyright, GPL-3.0-only).
- `third_party/ffx_api/denoisers`: `ffx_denoiser.h` of the **AMD FidelityFX SDK** (MIT). AMD's dlls aren't in this repository. The
  packages of the build workflow have them, and Intel's XeSS, unchanged and with their licenses (`docs/PACKAGES.md`).

## Own ray reconstruction

- `src/rr/KpuNet.hlsl` and `src/rr/KpuFrame.hlsl`: the temporal viewport filter of **Open Image Denoise** 3.0 (Copyright 2026 Intel Corporation), after
  **vk_oidn**'s port of it (nvpro-samples/vk_oidn 0.3.0, Copyright 2026 NVIDIA Corporation), Apache-2.0, `third_party/vk_oidn/LICENSE.txt` and
  `NOTICE.txt`. How the network is laid out in `src/rr/KpuFilter.cpp` is after vk_oidn as well. The kernels are this mod's: HLSL, by 4 x 8-bit dot
  products.
- The package has the network's weights, as vk_oidn 0.3.0 has packed them (`xefg_mfg_programs/own_rr/temporal.vkoidnw`, unchanged): Copyright Intel
  Corporation, from the Open Image Denoise weights repository, Apache-2.0. The two texts are beside it. The build downloads the file, it isn't in the
  repository. Neither Intel nor NVIDIA has anything to do with this mod.

## RTX Remix games on Radeon
- `src/vulkan/RemixRadeon.h`, and what `src/vulkan/RayQueryWave32.h` and `src/vulkan/VulkanHost.cpp` do for it: that Remix's sparse rendering works on
  Radeon when the card is said to have 32 lanes and the shader of 32 x 32 with ballots is asked for with 32, that its textures lack the usage as a color
  attachment, and by which rules both are safe, are from a Vulkan layer for Radeon cards that is used with its author's permission. The code is written
  for this mod.

## Standalone (frame generation without OptiScaler)
- `third_party/optical_f5low`: **Optical F5Low**, motion estimated from the picture, by **janblade** (OptiScaler-F5-DLSSNR-Multipass, GPL-3.0,
  commit `f8d6cc3f`; whose ideas it uses is in that repository's `docs/CREDITS.md`). Changed here: no debug view, no state that a
  compute queue can't use, at the rims of what moves the smoothing keeps what a pixel measured by itself where that fits much better, and the last search
  reads each pixel once.
- `src/standalone/VMotion.cpp` and `src/standalone/shaders/VMotion*`: **V Motion** is written for this mod. It was made by comparing four searches, and these are the ideas that are
  theirs: **Optical F5Low** (janblade, GPL-3.0, above): a search through sizes with the last pair's motion among the candidates, the test there and back, that what was hidden is filled by what
  looks like it, and the camera's motion at the picture's rim. **Frayxel** (shiquc, MIT, below): one vector for 4 x 4 pixels both ways, whole steps first and least squares behind them, and its test
  for a cut, which `VMotionCut.hlsl` has (MIT, Copyright (c) 2026 shiquc). **Laminar** 0.5.0 (MPL-2.0, https://mozilla.org/MPL/2.0/): that votes of the places around decide at an edge, and that each pixel
  takes the vector of the thing it is of. None of its files is in here. **AeonSR** (MIT, Copyright (c) 2026 Barbatos AWLS): more rounds at each size, smaller pictures that are softer, and a model of
  the whole picture's motion where there is nothing to compare.
- `src/host/ReflexQueue.h` and `src/standalone/AfterPresent.h` are after the **mGPU-Optiscaler-Plugin** 0.12 (Alan Horta, GPL-3.0, `src/adapters/d3d12/reflex_queue.cpp` and
  `src/adapters/dxgi/frame_presenter.cpp`): that NVIDIA's driver is told which queue shows generated frames, and that a time stamp behind each present makes them more even. The
  numbers of the two functions are of NVIDIA's NVAPI (`nvapi_interface.h`, MIT, Copyright (c) 2019-2024 NVIDIA Corporation).
- `src/Timing/HolderPolicy.h`, `CardHolders.{h,cpp}`: that a player whose game lacks memory on the card has to see which programs hold it is an idea of **VRAM Liberation** (AndrewIsFat, github.com/AndrewIsFat/VRAMLiberation, which has no license). None of its code is here.
- `src/standalone/front/HeldInput.h`: that a menu has to keep the controller and the keys that a game asks for from the game as well is from **VIPT** 0.4.3 (noasden, GPL-3.0, `vipt/src/pads.rs`
  and `window.rs`). The code is this mod's own.
- `src/SceneCut.cpp`: the grid of cells, the share of them that changes in a cut and by how much are from a scene cut policy that is used with its author's
  permission.
- `third_party/frayxel`: **Frayxel**'s shaders (shiquc, 0.9.2 as of 2027-01-01, MIT, Copyright (c) 2026 shiquc). In `midpoint.hlsl` two places for a sharper
  read and four that choose the new composition while it runs are marked `XeMFG`, the others are unchanged. `src/standalone/Frayxel.cpp` runs them in the
  order and with the sizes and constants of Frayxel's `native/dispatch_graph.h` and `native/flow_refinement.h`. `line_flow.hlsl`, railings and stripes that go
  by, is after lrylnx's Film Line Flow (pull request 4), and `ranked_flow`, which of several motions it is, after lrylnx's Ranked Flow v6 (pull request 5).
  The test's railing is of its `tests/realtime.cpp`, and `tests/standalone/FrayxelEdge.hlsl` is after its `tests/edge_precision.hlsl`.
- `src/standalone/shaders/FrayxelSettle.hlsl`, `FrayxelStill.hlsl`, `FrayxelBehind.hlsl`, `FrayxelHold.hlsl` and the sharp read in `Frayxel.hlsli`: that motion
  is settled to a part of a pixel on the pictures themselves, that a frame is read by a cubic curve in five reads, that what stays on the screen while the
  scene goes by is marked over some pictures, and that neither the scene's motion nor its colors are taken from such a place, are from a frame generation
  program that is used with its author's permission. The code is written for this mod.
- `third_party/scene_feed`: **MFG-Unlocker**'s scene feed 1.8.1, and the search for what moves by itself of 1.8.2 (commit `e9ac94c`, run by
  `src/standalone/Movers.h`; dashdogy, MIT, Copyright (c) 2026 Michael Robles), with changes from **MFG
  Unlock** 2.1.1 (commit `069406c`, MIT, Copyright (c) 2026 ImDreamt, `third_party/scene_feed/LICENSE-MFG-Unlock`). Which these are and what
  else is changed is in the README there. `src/standalone/scene/shim/ui_host.h` has `ReadOnOff` of MFG-Unlocker.
- `src/standalone/AntiLag.h` is after **OpenNR-OptiScaler** (`OpenFG_Pacer.cpp`, `FrameGenDeclaration`, GPL-3.0-or-later): what a Radeon's driver has to
  hear of generated frames. The interface is of AMD's Anti-Lag 2 SDK (`ffx_antilag2_dx12.h`, MIT, Copyright (c) 2024 Advanced Micro Devices, Inc.).
- `GamesOrFound` in `src/standalone/shaders/SceneMotion.hlsl` and `src/standalone/shaders/FrayxelGames.hlsl` are after the frame interpolation of **AMD FSR 3.1**
  (`ffx_frameinterpolation.h`, FidelityFX SDK 1.1.4, MIT, Copyright (C) 2024 Advanced Micro Devices, Inc.): a game's motion vector and one that was found in
  the pictures are weighed by how alike what each of them leads to is. None of its code is taken over.
- `third_party/fsr1`: **AMD FidelityFX Super Resolution 1.0** (`ffx_a.h`, `ffx_fsr1.h`, MIT, Copyright (c) 2021 Advanced Micro Devices, Inc.).
- `src/standalone/shaders/Mako.hlsli`: **MAKO**'s spatial scaler (`spatial_scaling.comp`, Copyright (C) 2025-2026 Eugenio Segala and
  contributors, GPL-3.0-or-later), with **Longshot**'s limits for light past 1 (`gpu/vk/shaders/mako_scale.comp`, Copyright (C) 2026 the
  Longshot contributors, GPL-3.0-or-later).
- `Hitch` and `AutoMultiplier` in `src/standalone/PacerPolicy.h` follow **Longshot**'s automatic frame generation
  (`gpu/vk/framegen_auto.h`, `framegen_rows.h`), and `CreateComputePipeline` in `src/vulkan/VulkanPolicy.h` its second try without the
  driver's optimizer (`gpu/vk/vk_draw.cpp`). GPL-3.0-or-later.
- `third_party/dittosr`: **DittoSR**'s upscaler (Vancete, commit `fa2b9ed`, MIT, Copyright (c) 2026 Vancete), whose convert pass comes from
  Snapdragon Game Super Resolution 2 (Qualcomm, BSD-3-Clause, `third_party/dittosr/LICENSE-snapdragon-gsr.txt`). `src/standalone/front/UpscalerDitto.cpp`
  runs it, in the order of DittoSR's `src/dittosr_dx11.cpp`.
- `third_party/ffx_api`: the headers of the **AMD FidelityFX API** (FidelityFX SDK, commit `7539ae8`, MIT, Copyright (C) 2026 Advanced Micro Devices,
  Inc.). FSR's, XeSS's and DLSS's dlls aren't part of this.
- `third_party/presentmon_provider`: **PresentMon**'s provider (`Provider`, commit `02aa098`, MIT, Copyright (C) 2017-2024 Intel Corporation), by which
  PresentMon learns which frames are generated. The columns of the file that `src/standalone/MeasurePolicy.h` writes have its names and its meaning.
- `LatencyTest` in `src/standalone/MeasurePolicy.h` follows the idea of AMD's **Frame Latency Meter** (MIT, Copyright (C) 2024 Advanced Micro Devices,
  Inc.): move the mouse, and look when the picture changes. No code of it is used.
- `src/standalone/shaders/Same.hlsl` and `RepeatWatch` in `src/standalone/PacerPolicy.h` (pictures that a game shows more than once, and when
  it is worth looking for them) follow **Magpie**'s detection of duplicate frames (`DuplicateFrameCS.hlsl`, `FrameSourceBase.cpp`, commit
  `f17f240`, Blinue and contributors, GPL-3.0).
- `third_party/imgui`: **Dear ImGui** 1.93.1 (MIT, Copyright (c) 2014-2026 Omar Cornut).
- `third_party/minhook/src/hde/hde32.*`, `table32.h`: **Hacker Disassembler Engine 32 C** (Vyacheslav Patkov, BSD-2-Clause, `third_party/minhook/LICENSE.txt`).
- Frame Warp: `AxisCalibrator` in `src/WarpProbePolicy.h`, how the mouse's counts are measured against the turns of the view, is ported from
  **vodka** by skuza-oss (`crates/larp-gpu/src/framewarp.rs`, GPL-3.0), after **reflex2-framewarp-reshade** (MIT, Copyright (c) 2026
  chasmlol). `StickTrack::Pushed` in `src/warp/WarpPolicy.h`, a gamepad's stick without its middle and gently at first, is ported from **Darner**
  (`crates/darner-gpu/src/dlss/framewarp/predict.rs`, GPL-3.0). The rest of it (`src/warp/`, `src/standalone/Warp.cpp`, `Mouse.cpp` and the shaders)
  is this mod's own. That the graphics card finds the mouse as it is when it gets to a frame (`src/warp/LateTurn.h`) is the idea of **AMDNR**'s Frame Warp
  and of the late reprojection that comes with **ORBITA-FG**; nothing of their code is here.
- `MomentPacer` in `src/standalone/PacerPolicy.h` (`PaceByGame`: every frame as long after the moment that it shows) is after `FgClock.h` of **ORBITA-FG**
  (GPL-3.0), and the idea of a test that is guided through its steps (`src/standalone/TestRunPolicy.h`, "Record a test") is ORBITA-FG's, too.
- `Holder` in `src/standalone/PacerPolicy.h`, how long a game is kept from working ahead of the graphics card, follows **LarpSandwich Native**
  (GPL-3.0-or-later): how much of the wait stays, and how fast that is followed. No code of it is used. That a game which is held keeps an even beat is
  after **Tequila** 1.1.0 (`crates/larp-gpu/src/tickhold.rs`, GPL-3.0-or-later), also without code of it.
- `src/standalone/shaders/SrClean.hlsl` and `front/UpscalerClean.cpp`, pixels that are no number before super resolution, are after **Tequila** 1.1.0
  (`crates/larp-gpu/src/dlss/sanitize.rs`, GPL-3.0-or-later): that such a pixel takes the mean of what is around it, without the brightest. That an infinite
  one takes the brightest instead, and that the way is up to 128 pixels, is after **Bloody** 1.0.8 (`crates/hustler-pc/shaders/finite.hlsli`,
  https://git.gtahub.st/bloodyguy/bloody-native, GPL-3.0-or-later). So is what `check` in `tools/ReadRecording.py` looks for in a recording of ray reconstruction (`dlss.rs`, `rrhit.rs` there).
- `src/host/HostFrameTime.h`, the frame time that Intel's swap chain is told without the game's hitches, follows the rule and the numbers of
  **Tequila** (`crates/larp-gpu/src/pacing.rs`, GPL-3.0). No code of it is used.
- `src/LongFrames.h`, the few frames that took far longer than usual and whose work that was, is after `render/slow.rs` of **Bloody** 1.0.8 (GPL-3.0-or-later).
  That Direct3D's memory usage still counts what Windows has moved off the card (`VramGuardState` in `src/vulkan/VulkanPolicy.h`) is what **LarpSandwich
  Native**'s `render/residency.rs` found (GPL-3.0-or-later). No code of either is used.
- `FrontBudget` in `src/vulkan/VulkanPolicy.h`, that Windows promises a program less of the card while its window isn't in front, and by how much, is what
  **Tequila** 1.2.0-rc2 measured (`native/crates/tequila-pc/src/render/limit.rs`, GPL-3.0-or-later). No code of it is used.
- `src/DriverEvents.h`, what Windows' System log says of the graphics driver after it was lost, is after **Tequila** 2.0.0-rc1
  (`native/crates/tequila-pc/src/system/event_log.rs`, GPL-3.0-or-later), written anew in C++.
- `src/host/HostShown.h`, that what Intel's swap chain showed is counted by its own status and not by the multiplier that was asked for, is after the XeFG
  route of **OrangTua**'s EngineHook (`orangtua_xefg/timeline.rs`, GPL-3.0-or-later). No code of it is used.
- `src/standalone/TargetMemory.h`, textures that are drawn to in heaps of their own on cards whose driver takes more memory for them otherwise, is after
  **Pint**'s `placed.rs` by way of nv_placed_rt (`src/placed.rs`, GPL-3.0-or-later), which comes with a patch for Tequila. That the host looks at what they
  take first is its own.
- `src/EvenSteps.h` and `src/StepWatch.cpp`, how evenly the picture moves through the generated frames, follow **Darner** (`render/steps.rs`, GPL-3.0):
  some rows of a pair now and then, and the share that each step has of what all of them change. No code of it is used.
- The names that the anti-cheat check looks for are from **MFG-Unlocker** (`census_policy.h`, dashdogy, MIT). The start guard follows the
  idea of **MFG Unlock**'s `start_guard.hpp` (ImDreamt, MIT).
- `check` in `tools/ReadRecording.py`, whether a game's motion vectors and depth fit its pictures, is after `nr_input_check.hpp` of **DLSSNR-RDNA3** (MIT,
  Copyright (c) 2026 mochizuki0323): the ways in which vectors are usually wrong, and how the end of the depth that is far is found.
- `src/ThreadStacks.h`, what the threads of a frozen game are doing, is after the stall report in `nr_pe_log.cpp` of **DLSSNR-RDNA3** (MIT, Copyright (c)
  2026 mochizuki0323).
- That the scene and the interface of a picture can be on several command lists, whose order is only known when they are handed over (`Between` in
  `third_party/scene_feed/scene_feed/layer_policy.h`), is after `nr_asi_hudcap.cpp` of **DLSSNR-RDNA3** (MIT, Copyright (c) 2026 mochizuki0323).
  So is that in Vulkan the picture is copied before a render pass that keeps what is in the window's image (`BackPicture` there).
- That a game which waits for its swap chain is slowed by a picture that is held back, that one more on its way is enough, and that it is taken back by a wait
  (`OneMore` in `src/standalone/PacerPolicy.h`, `GiveOneMore` in `src/standalone/front/DxgiFront.cpp`), is after `nr_frame_latency.hpp` of **DLSSNR-AMD** 0.1.2
  (https://gitlab.com/mochizuki0323/DLSSNR-AMD, MIT, Copyright (c) 2026 mochizuki0323).
- `src/hudless/`, which finds the picture without interface in what the game draws, is after `nr_hud_capture.hpp` and `nr_asi_hudcap.cpp` of **DLSSNR-AMD** 0.1.2
  (https://gitlab.com/mochizuki0323/DLSSNR-AMD, commit `abefa73`, MIT, Copyright (c) 2026 mochizuki0323): which draws are interface, that what is done to the
  pictures is noted for each command list and applied when the lists are handed over, and that a picture of the same size which was finished before the shown one
  can be it. When a picture is believed follows `Proof` in this mod's own `third_party/scene_feed/scene_feed/layer_policy.h`.
- `src/standalone/QuietQueue.h`, a queue that overlays don't take for the game's, is after `DiscreetQueue` of the **mGPU-Optiscaler-Plugin**
  (`src/adapters/dxgi/discreet_queue.cpp`, GPL-3.0).
- `src/standalone/TwoCards.cpp`, frames made on a second graphics card, goes the way of the **mGPU-Optiscaler-Plugin** (`src/adapters/d3d12_cross_adapter`,
  GPL-3.0): one way only, through memory of the computer that both cards open by its address. That a heap shared by one of them costs the game's card more is
  its author's measurement, and so is that `QueryDisplayConfig` knows which card a display hangs on where DXGI doesn't. No code of it is used.
- That the game's side says which queue runs its lists and when it shows a menu (`DLSSG.CmdQueue` and `DLSSG.NotRenderingGameFrames`; `src/GamePause.h` and
  `TakeSaidQueue` in `src/FrameGenerator.cpp`) is after `nr_asi_main.cpp` of **DLSSNR-AMD** (MIT, Copyright (c) 2026 mochizuki0323). No code of it is used.
- That every command list can have a vtable of its own, and that one can come back without the hooks (`src/VtableHooks.h`), is from
  `terceros/parches/0005-una-clase-por-lista.patch` of the **mGPU-Optiscaler-Plugin** (GPL-3.0). That such a vtable is private memory inside of the list
  is how **MFG-Unlocker**'s `cuda_route.cpp` (MIT, above) knows one.
- `src/ssgi/`, the light and shade between what is on the screen, is this mod's own code after two papers: Olivier Therrien, Yannick Levesque and
  Guillaume Gilet, "Screen Space Indirect Lighting with Visibility Bitmask" (2023), and Jorge Jimenez, Xian-Chun Wu, Angelo Pesce and Adrian Jarabo,
  "Practical Realtime Strategies for Accurate Indirect Occlusion" (2016). Its noise is "interleaved gradient noise" from Jimenez's "Next Generation Post
  Processing in Call of Duty: Advanced Warfare" (2014). How it gets less in the distance, the limit for a surface and what is bright (`SsgiCompose.hlsl`) are after
  `aocompose.hlsl` of **DittoSR** 0.7.1 (MIT, Copyright (c) 2026 Vancete).
