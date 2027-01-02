# dlssg-to-xefg-xmx

Replaces DLSS Frame Generation with Intel XeSS Frame Generation (XeFG), up to 6x. Inspired by Nukem9's
[dlssg-to-fsr3](https://github.com/Nukem9/dlssg-to-fsr3).

`libxess_fg.dll` only exports XeFG's proxy swap chain. Internally that swap chain drives an unexported
`xefgD3D12CreateContext / Init / Execute` API, which this dll locates and calls directly with the DLSSG inputs. That's
what makes it work as an `nvngx_dlssg` replacement, and it lifts XeFG's 4x cap and its non-Intel 2x clamp without
patching any code.

DX12 games use XeFG directly. XeFG has no Vulkan API, so for Vulkan games the dll runs it on the game's `VkDevice` through
MFG-Unlocker's D3D12-on-Vulkan layer, which is built into it. `MFGUnlocker.asi` isn't needed, see [Vulkan](#vulkan).

## Usage

`dlssg_to_xefg_intel_is_better.dll` exports the same `NVSDK_NGX_D3D12_*` functions as `nvngx_dlssg.dll`, for a loader
that calls those directly. Put `libxess_fg.dll` (XeFG 1.3.1 or 1.3.4) next to it, unless the game loads a compatible one
itself.

It exports the `NVSDK_NGX_VULKAN_*` functions of `nvngx_dlssg.dll` as well and runs Vulkan games itself. The Vulkan models it
runs go next to the dll, in `xefg_mfg_programs\vulkan`, see [Vulkan](#vulkan).

## Installation

The packages of this fork are on its [releases page](https://github.com/kedaitinh12/dlssg-to-xefg-xmx/releases), in two editions: for OptiScaler, and standalone
([what is in them](docs/PACKAGES.md)). Each has a folder `XeMFG-Guide` with the steps and a guide for every feature ([docs/guide](docs/guide)), and `Get-files.bat`, which gets NVIDIA's and Intel's dlls.
Notes in Vietnamese on building and on what OptiScaler asks of the mod: [docs/OPTISCALER_BUILD_VI.md](docs/OPTISCALER_BUILD_VI.md).

Upstream's own package:

1. Download dlssg-to-xefg-#.zip from the [latest release](https://github.com/realdody/dlssg-to-xefg/releases/latest).
2. Make sure you're using OptiScaler v10 https://github.com/optiscaler/OptiScaler-nightly/releases/latest.
3. Extract the XeMFG XMX folder from the zip into OptiScaler\custom. The folder structure should be: gamefolderwithoptiscaler'sdll\OptiScaler\custom\XeMFG XMX
4. Launch the game and open OptiScaler with insert. 
5. The recommended FG input is DLSSG via NVNGX, as it lets you use XeMFG XMX as an output directly.
   If DLSSG via NVNGX is not available or doesn't work, you can use any other input by setting the FG Output to DLSSG, and the FG replacement to XeMFG XMX. Then press Save Settings in the bottom right to save

7. Make sure "Current DLSSG state" says "ON" with the fake frame count you selected. Then check \OptiScaler\custom\XeMFG XMX\dlssg\dlssg_to_xefg_intel_is_better.log
   It should say "Ported XMX MFG model installed, one optical flow field per generated batch" and "Creating XeFG context: 2560x1440, format: 28, flags: 1, ui mode: 4, model: 16"

Model 16 means it's running the XMX path.

## Problems beside OptiScaler that are known

These are from the author of the mGPU plugin for OptiScaler, who met them on one computer. They have nothing to do with this mod's settings.

- The game closes while it starts, with Steam's overlay and REFramework both in it: `DisableOverlays=true` in `OptiScaler.ini`. Steam Input is gone with it.
- The game closes when OptiScaler's menu is closed, with DLSSTweaks there as `xinput9_1_0.dll`: take that one out.
- With two graphics cards a game now and then doesn't find the main one: start it again.

If the mouse feels slow, limit the frame rate to one that the game always reaches: a graphics card that is always at its limit lets pictures wait. In
that plugin's measurements, with frame generation at 2x and no Reflex, the latency went from 66 ms to about 40 ms that way. A limit above what the game
reaches does nothing.

## Which libxess_fg.dll is used

1. The `libxess_fg.dll` next to this dll
2. A `libxess_fg.dll` up to three folders above this dll, which covers OptiScaler's own copy in its root
   (`\OptiScaler\libxess_fg.dll`)
3. Every `libxess_fg.dll` already loaded in the process, the first compatible one wins

The copies from 1 and 2 are used whether or not they are already loaded. They are the patches' intended target:
MFG-Unlocker's port rewrites the model catalog and redirects the program decoder, which has to happen before XeFG's
first context. A copy the game itself loaded has normally passed that point, and patching it leaves the copy
OptiScaler initializes untouched. The usual result is `Failed to create heap` from `Init`. Such a copy is only a
fallback for installs without a `libxess_fg.dll` next to this dll.

Compatible means a build with known function addresses (XeFG 1.3.1 from XeSS SDK 3.0.2, XeFG 1.3.4), or any XeFG
1.3.x where the functions can be found by scanning and the settings match one of the known layouts. The struct layouts
were only verified for 1.3.1 and 1.3.4.

`dlssg_to_xefg_intel_is_better.log` next to the dll says which one was picked.

### Checking a libxess_fg.dll

`python tools/CheckXeFgBuild.py libxess_fg.dll` says, from the file alone (no GPU, no Windows, nothing is run), what a build gives
this dll; add `--vulkan-programs <dll folder>\xefg_mfg_programs\vulkan` to check the Vulkan models against it too. It needs Python
3.8 or newer and a zstd library (`pip install zstandard`, or `libzstd` for ctypes), because XeFG packs its compute programs with
zstd and two dictionaries of its own. It checks:

- the build: version, PE time stamp and size, SHA-256, and that the function addresses of `knownBuilds` (`src/XeFG.cpp`) are the
  ones the scan `XeFG::Scan` makes for an unknown build finds;
- that all of the build's compute programs decode, and which of the 13 Intel programs of the tensor-core route's layer table
  (`src/MfgPort/Cuda/cuda_layers.h`) and of the Intel programs of the Vulkan models it has, byte for byte (SHA-256 of the DXBC
  container, which is how both routes recognize a program);
- that MFG-Unlocker's port knows the build: its instruction family is found (`src/MfgPort/RuntimeLayout.generated.h`), the call
  site `ShaderPort` redirects is a call to XeFG's program decoder (which, like the vector resize it uses, starts as expected), and
  the model catalog `ModelPort` rewrites is in the file's data, with the donor model's name.

Exit code 0 means everything is where the repository expects it, 1 that something isn't (the output says what, and which route
won't work), 2 that the file or the zstd library can't be used. `--selftest` only checks the zstd decoder, on known answers.
Checked this way, XeFG 1.3.4.95 (22,866,056 bytes, SHA-256 `752b1491…`) passes everything: it has all 13 Intel programs of the
tensor-core layer table and all 56 Intel programs of the Vulkan models, byte for byte, and the port's instruction family `fg95`.
That is a static result: running it in a game on a Windows machine is not what this checks.

## Vulkan

Source hardening changes and validation limits: [Vietnamese comparison and test report](docs/VULKAN_HARDENING_VI.md).

XeFG only has a D3D12 API. This dll runs it on a Vulkan game's `VkDevice` by itself: the D3D12-on-Vulkan layer of
[MFG-Unlocker](https://github.com/dashdogy/MFG-Unlocker) (MIT, its V1.7.1 source) is built into it (`src/vulkan/`), together
with the hooks that make the game's Vulkan instance and device fit for it. XeFG's compute programs run on that layer as SPIR-V.
Those are the Vulkan models, 83 programs, the same in all four 1.7.1 builds of MFG-Unlocker (1.7.1-beta2fix.1, 1.7.1-beta.3,
1.7.1-rc.2 and the final 1.7.1.177), see [docs/VULKAN-MODELS.md](docs/VULKAN-MODELS.md). The dll reads them from
`xefg_mfg_programs\vulkan` next to itself. `MFGUnlocker.asi` isn't needed to run any of this. On an NVIDIA RTX GPU the ported
model's int8 layers can run on the tensor cores instead, see [Tensor cores (NVIDIA)](#tensor-cores-nvidia).

1. Install the dll as above, in `custom\XeMFG XMX\dlssg`, and put the Vulkan models in the `xefg_mfg_programs` folder next to it,
   as `xefg_mfg_programs\vulkan`, see [The Vulkan models](#the-vulkan-models). Put Intel's `libxess_fg.dll` where it's looked for,
   as for DX12.
2. Start the Vulkan game and turn frame generation on. The **Vulkan** block of the plugin's tab (PLUGINS in OptiScaler's menu)
   says *Ready*, or *Active* while frames are generated, with the largest multiplier and the model (`Up to 6x · port model`).
   The log, `dlssg_to_xefg_intel_is_better.log`, has the same in lines that start with `Vulkan`.
3. If it says *Unavailable* with "the game created its VkDevice before this dll's hooks were installed" or "the game's VkInstance
   wasn't seen", the game created its Vulkan device before the dll was loaded: see [Early start](#early-start).

The GPU and driver have to offer what XeFG's programs use: Vulkan 1.3 with timeline semaphores, synchronization2, maintenance4 and
shader integer dot product, extended storage image formats, subgroup arithmetic in compute shaders and `VK_KHR_push_descriptor`.
Intel GPUs are turned down (XeFG's own network needs Intel's D3D12 driver path there). When a game can't have frame generation the
tab and the log say why, in words; the reasons are listed in `src/vulkan/VulkanPolicy.h`. DX12 games aren't affected either way.

### Early start

The hooks add what the programs need to the game's `VkInstance` and `VkDevice` *when the game creates them*, so they have to be
installed before that. OptiScaler loads a custom frame generation dll when the game asks for DLSS Frame Generation, which for a
Vulkan game can be after the device exists. When that happens the log says so and the tab says *Unavailable*. OptiScaler also
never loads it when **FG Output = XeFG** (it uses Intel's `libxess_fg.dll` then), so the XeFG output host mode needs the same
early start. Both come from the loader plugin in the package:

1. Keep `plugins\dlssg_to_xefg_loader.asi` from the package in OptiScaler's `plugins` folder.
2. Set `LoadAsiPlugins = true` under `[Plugins]` in `OptiScaler.ini` (or in the menu) and save.

OptiScaler then loads the loader when it starts. The loader finds the dll in `custom\<name>\dlssg` (a renamed folder or dll is
found too; the log names the one it picked), loads it, and starts its Vulkan hooks and the XeFG host. With FG Output = XeFG it
also forwards OptiScaler's `OptiPluginInit` to the dll, so the tab and settings are there; in the other modes OptiScaler loads the
dll itself and the loader stays out of the way. The log of a run where it worked has `[EarlyLoader]` lines. A game that creates
its device after OptiScaler loaded the dll, with an FG Output other than XeFG, needs none of this.

`XEFG_VULKAN_HOOKS=0` in the environment, `VulkanHooks = false` in `[Plugin.<name>]` of `OptiScaler.ini` (the dll's own section, see
[OptiScaler menu](#optiscaler-menu)) or the tab's **Vulkan hooks** checkbox leave the game's Vulkan device alone. The hooks only change what a game's Vulkan instance and device
are created with (API version, the features and the extension above), nothing else of the game's.

### The Vulkan models

`xefg_mfg_programs\vulkan` has to be `custom\XeMFG XMX\dlssg\xefg_mfg_programs\vulkan\programs.tsv` with the 83 `<id>.spv`
beside it (and the three `input_copy_<n>.spv`, a copy of the shaders built into the dll, which it doesn't need). The dll reads the
folder when OptiScaler loads it and checks every program against the SHA-256 in `programs.tsv`. The log then says
`Vulkan models: 83 programs (...), ... MiB, from MFG Unlocker 1.7.1 (file version 1.7.1.177) in ...`, and the **Vulkan** block of the
tab says `Vulkan models: 83 programs`, or `Vulkan models: not installed` without the folder, or in red
`Vulkan models: can't be used` with the reasons in the tooltip.

`tools/ExtractXeFgVulkanPrograms.py MFGUnlocker.asi --output <dll folder>\xefg_mfg_programs\vulkan` makes the folder from an
`MFGUnlocker.asi` 1.7.1 or newer (Python 3.8 or newer, standard library only), once; the asi isn't needed after that.
`tools/InspectMfgUnlockerAsi.py MFGUnlocker.asi` says whether an asi has what this dll relies on. The models are Intel derived
program data, so they aren't in the repository, see [NOTICE.md](NOTICE.md).

### Games that run on Linux by themselves
Vulkan games without Wine or Proton have an edition of their own, `XeMFG-Linux`: a library for [NativeScaler](https://github.com/optiscaler/NativeScaler), with models 16 and 18. What it does and how
it is installed is in [linux/README.md](linux/README.md). Nobody has run it in a game yet. A Windows game with Proton takes this edition.

### Proton: Direct3D 12 games with vkd3d-proton 3.2

With model 16, a Direct3D 12 game under Proton has its frames generated in vkd3d-proton's own Vulkan command buffer. From version 3.2 on,
vkd3d-proton binds the game's descriptors another way (`VK_EXT_descriptor_heap`), and the game could crash or hang after a generated frame. The
mod now makes vkd3d-proton bind them again. This has not been confirmed on a Linux machine yet. If a game still crashes, start it with

```
VKD3D_CONFIG=no_descriptor_heap %command%
```

or, to keep the frame generation off vkd3d-proton's Vulkan device altogether, with `XEFG_VKD3D_INTEROP=0 %command%`, and send the log of both. The
line `vkd3d_interop` in it says whether vkd3d-proton uses the extension (`descriptor_heap`).

### Choosing the model

The tab's network path picks the model on Vulkan too, and XeFG's context is created again when it changes:

| Network path | Vulkan model | Its int8 layers | The tab shows |
|---|---|---|---|
| XMX Port | the ported MFG model | SPIR-V programs | `port` |
| XMX (native), CUDA | the ported MFG model | the tensor cores of an NVIDIA RTX GPU when the route can run, else SPIR-V programs | `port`, and the **Tensor cores** line |
| Fallback (DP4a) | XeFG's own DP4a model | SPIR-V programs | `DP4a` |

It is the ported model whenever the DXIL program set next to the dll has it. XeFG's own XMX network isn't used on Vulkan, so XMX
(native) means the same as CUDA there, as it does in the D3D12 route on a GPU without XMX. The default network path is XMX (native).

### Tensor cores (NVIDIA)

On an NVIDIA RTX GPU the ported model's int8 layers run as CUDA kernels on the tensor cores, as they do in the D3D12 route
(`src/MfgPort/Cuda/`). The 16 kernels are the same, from `xefg_mfg_programs\xefg_cuda_layers.fatbin` (the pinned build, SHA-256
`2ffae52e…`, the file the D3D12 build already puts there). On Vulkan they are launched with `VK_NVX_binary_import` in the command
buffer the game gave NGX, and the images they read and write are named with `VK_NVX_image_view_handle`. The launching is
MFG-Unlocker's `xvk_tensor.cpp` (V1.7.1), vendored with the rest of its layer; `src/vulkan/VulkanTensor.cpp` is what
MFG-Unlocker's host does around it, for this dll.

What it takes:

- An NVIDIA GPU of compute capability 7.5 (RTX 20 series), 8.6, 8.9 or 12.0 (RTX 30, 40 and 50 series), and a driver that offers
  `VK_NVX_binary_import` (version 2 or newer) and `VK_NVX_image_view_handle` (version 3 or newer).
- `xefg_cuda_layers.fatbin` in `xefg_mfg_programs`, with all 16 kernels.
- The network path XMX (native) or CUDA, the first being the default. The XMX Port path keeps the layers on their SPIR-V programs.

A device has to have the two extensions when it is created, so the hooks add them to an NVIDIA GPU's `VkDevice` as they add push
descriptors, unless `XEFG_TENSOR_CORES` is off. If the driver refuses the device with them, the hooks create it again without them and
the SPIR-V programs run everything. A layer the route doesn't take (a shape it doesn't know, an image view it can't name) keeps its
SPIR-V program in the same frame, so a frame never lacks a layer. If the driver crashes in one of the route's calls, the route turns
itself off for that device and the SPIR-V programs run the layers.

| Environment | |
|---|---|
| `XEFG_TENSOR_CORES=0` (or `off`, `false`) | Turns the route off, in D3D12 as in Vulkan; the hooks then don't add the NVX extensions either |
| `XEFG_TENSOR_CORES_MASK=<hex>` | The layers the Vulkan route may launch, a bit per layer of the table of 17 (the lowest for the first), default `1FFFF`. To find a layer that misbehaves |
| `XEFG_TENSOR_CORES_VULKAN_BARRIERS=1` | A full barrier after each launch, for diagnosis; slower |

The **Vulkan** block of the tab has a **Tensor cores** line: `on · sm_89` (the compute capability) once layers have run there, `idle`
while none has (no frame generated yet, or none of this XeFG build's programs is in the route's layer table, which as in the D3D12
route is that of `libxess_fg.dll` 1.3.1, XeSS SDK 3.0.2, and 1.3.4.95 has the same 13 Intel programs byte for byte; another build
may not, `tools/CheckXeFgBuild.py` says), `ready` when the route is installed but the XMX Port or Fallback path is
selected, `off`, `unavailable` (the tooltip says why, see
`VulkanPolicy::DescribeTensor` in `src/vulkan/VulkanPolicy.h`), `NVIDIA RTX GPUs only`, or in red `the driver faulted`. Its tooltip counts
the layers launched on the tensor cores and the ones left to SPIR-V. In the log, lines that start with `Vulkan tensor cores` and
the `cuda_route_vk` and `cuda_vk_fallback` ones (the reason a layer stayed on SPIR-V: `dispatch_shape`, `bindings_incomplete`,
`view_type`, `image_handle`, `shadow_…`, `launch` or `exception`).

The route is on by default on an RTX GPU, for parity with the D3D12 route and with MFG-Unlocker. It has not run on an NVIDIA GPU yet,
see [Status](#status): if a game misbehaves with it, `XEFG_TENSOR_CORES=0`, or XMX Port in the tab, brings back the SPIR-V programs.

### Not in this port

What MFG-Unlocker's own Vulkan provider has and this dll leaves out: its GPU timing and its registration as an OptiScaler provider
(this dll already is OptiScaler's frame generation dll). The asi's own settings (`XeFGModel`, `XeFGTensorCores`, `XeFGTensorCoresMask`
and `XeFGTensorCoresVulkanBarriers` in `[XeFG]` of `OptiScaler.ini`) aren't read: the tab's network path chooses the model and whether
the tensor cores are used, and the environment variables above are the other switches.

A build without the Vulkan headers has no runtime of its own and goes through `MFGUnlocker.asi` as it did before (the tab says
`MFGUnlocker.asi isn't loaded` or shows what the asi reports); see [Build](#build).

### Status

Not built with MSVC or run in a game yet: where this was written there was no Windows, no Windows SDK and no GPU. What has been
checked: the models reader and the program sets against all four builds' extracted folders (`tests/vulkan_programs`), the Vulkan
exports and how they hand a device to the runtime (`tests/vulkan_provider`), the runtime's decisions and reason texts, the layer
tables of the two tensor-core routes against each other and the fatbin's SHA-256 and kernels (`check_layer_tables.py`), and a syntax
check of the Windows-only sources against stand-ins for the Win32, D3D12 and Vulkan APIs (`tests/vulkan_runtime`). The first
build on GitHub Actions is the first compile against the real headers: if it fails, the log of its **Build** step has the compiler's
messages. Whether OptiScaler loads the dll in time without the early copy depends on the game and OptiScaler's version, and how the
hooks get along with other hooks on `vkCreateInstance` and `vkCreateDevice` (an overlay's, MFGUnlocker.asi's if it is loaded too)
hasn't been tried. Neither has the tensor-core route on Vulkan: no NVIDIA GPU, so no kernel has been launched through
`VK_NVX_binary_import` with this dll, and whether NVIDIA's driver takes the game's own command buffers with it is for a game to
show. That route is MFG-Unlocker's code as it is (the changes are the include paths, `tools/VendorXvk.py --check` lists them).

## OptiScaler menu

Loaded by OptiScaler from `custom\<name>\dlssg`, the dll adds a **dlssg-to-xefg** tab under PLUGINS with XeFG's status
and its settings, kept in `[Plugin.<name>]` of `OptiScaler.ini`. Its **Vulkan** block shows the runtime's state (idle, ready, active
or unavailable and why), the hooks, and the Vulkan models found next to the dll.

**Language** under *Settings* (`Language=vi`) shows the tab in Vietnamese. The words are in `languages\vi.po` beside the dll, and another language is one more file
there ([languages/README.txt](languages/README.txt)); what a file doesn't have stays in English. OptiScaler's own menu font has no letters with two marks, which Vietnamese
needs, so those are shown with one. For all of them set `TTFFontPath=C:\Windows\Fonts\segoeui.ttf` under `[Menu]` in `OptiScaler.ini`.

### Ray reconstruction by Open Image Denoise, for any newer graphics card

In DX12 games with DLSS Ray Reconstruction, **Open Image Denoise (Experimental, DX12, any newer card)** under *Ray reconstruction* (`OwnRr=true`) takes
the noise out of the ray tracing and upscales, with the network of Intel's [Open Image Denoise](https://www.openimagedenoise.org) 3.0. All that it needs is
in the package. It is off until you turn it on, and it has never been run on a graphics card or in a game.

- The kernels are this mod's own, for cards without matrix cores: they need Shader Model 6.4, which is a GTX 10, an RX 5000, an Arc or newer, and an
  OptiScaler that takes ray reconstruction from plugins (plugin API 3).
- Restart the game, pick **Open Image Denoise (dlssg-to-xefg)** among OptiScaler's upscalers for ray reconstruction, and turn ray reconstruction on in the
  game. Until the driver is ready with the kernels, the picture is only made larger, and the tab says so.
- **Nobody knows yet how fast it is.** Once it runs, the tab has the time that a picture takes on the graphics card. In its first pictures it tries the
  kernels in waves of 32 and of 64, and keeps those that were faster. `own_rr.exe`, an artifact of the workflow *Own ray reconstruction*, measures the
  usual sizes without a game.
- It takes about 0.3 GB of video memory for an output of 1920x1080, 0.6 GB for 2560x1440 and 1.3 GB for 3840x2160. The network upscales by 3 at most.
- What it was compared with is vk_oidn's reference, on Windows' software renderer: all of the network's numbers are the same, and the pictures of a short
  sequence are off by 0.4 % or less, as much as the reference is when one of its inputs in 50000 is rounded the other way.
- A game has to give its normals and albedos, as those with ray reconstruction do. Rays' lengths and the game's masks for rain and sparks aren't used.

### Ray reconstruction for Radeon

In DX12 games with DLSS Ray Reconstruction, **FSR Ray Regeneration (Experimental, DX12, RX 9000)** under *Ray reconstruction*
(`RayReconstruction=true`) lets AMD's denoiser take the noise out of the ray tracing, and FSR upscales the picture then. It is off until you turn it on.
It has only been run on Windows' software renderer with stand-ins for AMD's dlls, never on a Radeon.

- It needs an RX 9000, a driver that has FSR Ray Regeneration, and an OptiScaler that takes ray reconstruction from plugins (plugin API 3). The tab says
  what is missing.
- `amd_fidelityfx_denoiser_dx12.dll` and `amd_fidelityfx_upscaler_dx12.dll` are AMD's. The package for OptiScaler has them
  ([what is in it](docs/PACKAGES.md)). Otherwise take them from the
  [FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) and put them into a folder `rr` beside this mod's dll, not beside the dll itself:
  OptiScaler takes the first dll in `custom\XeMFG XMX\dlssg` for the mod, and AMD's names come first. The mod copies
  the second one to `amd_fidelityfx_upscaler_dx12_rr.dll`, as OptiScaler would take the first name for its own.
- Restart the game, pick **FSR Ray Regeneration** among OptiScaler's upscalers for ray reconstruction, and turn ray reconstruction on in the game.
- *The denoiser's stability* (`RayReconstructionStability`, 0 to 100, 50 by default, `-1` for AMD's own, which is 100): lower keeps reflections sharper and follows changing light faster, higher flickers less.
  *Detail that isn't denoised* (`RayReconstructionDetail`, 0 to 50) keeps hair, foliage and ripples, and some of the noise.
  *Rain and sparks that aren't denoised* (`RayReconstructionMarked`, 0 to 100, off by default) does so only where the game marks them for DLSS. They count at once.
- A game that doesn't give its camera, normals or albedos gets an upscaled picture without a denoiser, and the tab says so.

**OpenRR (Experimental, DX12, RX 9000 and RX 7000)** in the same place (`OpenRr=true`) runs NVIDIA's own ray reconstruction network on the Radeon, with
[OpenRR](https://github.com/OpenNeuralRendering/OpenRR). It does the upscaling too. It is off until you turn it on, and here it has only been run on Windows'
software renderer with a stand-in for OpenRR's dll.

- It needs an RX 9000; an RX 7000 is an experiment of OpenRR's own. The OptiScaler has to take ray reconstruction from plugins, as above.
- From OpenRR's release, `OpenNrRrRuntime.dll` and its folder `opennr-rr` go into the same folder `rr`. The
  package has them.
- The network is read from an `nvngx_dlssd.dll` 310.7.128, 310.9.0, 310.9.1 or 310.9.16. The mod looks for it beside itself and in the game's folders; when
  the game has another version, put one of these beside the mod.
- Restart the game, pick **OpenRR (dlssg-to-xefg)** among OptiScaler's upscalers for ray reconstruction, and turn ray reconstruction on in the game. The first
  start makes the network ready for the graphics card, which can take a while: the picture is only upscaled until then, and the tab says so.
- *OpenRR's kernels* (`OpenRrMode`: 0 New, 1 Fast, 2 Legacy) counts at once.
- *The game's mask for rain and sparks* (`OpenRrMarked=true`, off by default as in OpenRR) lets the network hold on for a shorter time to what the game marks.
- *The game's guide for skin* (`OpenRrSkin`: 0 as the game has it, 1 nothing under 0, 2 from 0 to 1) is for noise on glass and in reflections, as in
  Resident Evil Requiem, whose guide has values under 0 there. 0 is what DLSS does, and the default. OpenNR-OptiScaler has the same as `ClampSssGuide`.
- *Less slow flicker* (`OpenRrEven=true`, off by default) evens out path traced light that wanders over walls and floors for a few frames, before the
  network sees it. Light that really changes comes a frame later, and so does a shadow that goes by, where the noise lets it be seen. What shines by itself and clear reflections are left as they are. The idea is from
  VIPT, the code is this mod's own.
- Where OpenRR would have to turn from Direct3D 12 to Vulkan, it doesn't run here, and the tab says why. OpenRR's own plugin for OptiScaler
  (`openrr-amd.asi`) can do that, and Vulkan games. The two have different names in OptiScaler's list.

### Light and reflections (SSRTGI, SSR), for games without ray tracing

**Light and shade between what is on the screen**, under *Light and reflections (SSRTGI, SSR)* (`Ssgi=true`, Direct3D 12, any graphics card), follows light between what is on the screen: a lit red wall makes
the floor beside it red, and corners get darker. It takes compute shaders and no ray tracing cores. It is off until you turn it on, and no game has been
tried with it: it was measured in a room whose light is known, on Windows' software renderer.

- It works on the picture, its depth and its motion vectors as the game hands them to its upscaler, right before that: DLSS, XeSS or FSR, whichever the
  game has and OptiScaler takes. The upscaler evens out its noise, and the interface isn't in the picture yet. Without an upscaler turned on in the game
  there is nothing. Calls for ray reconstruction are left alone: those games have their light from rays.
- Restart the game after you turn it on for the first time. After that the box and the sliders work at once.
- Only what is on the screen gives light: nothing comes from behind the camera, nor from what something else hides. Fog and glass get the light of what
  is behind them.
- `SsgiLight` (0 to 200) and `SsgiShade` (0 to 100) are how much of either. Games have a shade of their own, ambient occlusion: turn that off, or this one
  down, if corners get too dark. `SsgiReach` (5 to 100) is how far it looks in hundredths of the picture's height, `SsgiQuality` (0 to 2) how much:
  at 0 one pixel of every four looks, another one in each frame.
  `SsgiShow` shows the shade (1), the light (2) or the reflections (3) alone, or which way the surfaces face (4).
- `SsgiRelief` (0 to 100, 0 by default; *Relief* in the menu) lets the light go by bricks, joints and grain, too. The depth has none of
  that, the surfaces are flat there, so it is guessed: what is darker than what is around it lies deeper. In the room with a brick floor that the test
  follows ray by ray, the light then changes the way it should where joints are dark (0.72 of 1), and not where only the sun shows the relief
  (-0.17). A dark pattern on something flat gets relief as well, about half as much of it. It takes 40 more bytes of video memory for each pixel.
- It needs about 75 bytes of video memory for each pixel that the game draws, 70 MB at 1280x720 and 270 MB at 2560x1440, and the reflections 8 more.
- `SsgiStates`: Unreal Engine leaves its textures in another state than others. An Unreal game is taken by its file's name (`-Win64-Shipping.exe`). If there
  are blocks or wrong colors with the light on, try 1 (readable) or 2 (as Unreal does).
- Where OptiScaler's `RestoreComputeSignature` is on, by its ini or for a game that needs it, leave this off: OptiScaler would put back this one's state
  instead of the game's.

**Reflections on level ground (SSR)** (`Ssr=true`) in the same place is another box, off as well: floors, streets and still water mirror what stands on
them, as if they were wet. It can be on without the light, and costs less than that.

- A game doesn't say how smooth its surfaces are. So whatever is flat for some pixels around and faces up mirrors, dry stone as well as a puddle, and
  walls, grass and rubble never do. Turn it off where the ground is meant to be dry.
- `SsrStrength` (0 to 200, 100: as much as water does, which is little from above and a lot far away) and `SsrBlur` (0 to 100).
- Only what is on the screen is mirrored, from the side that is seen, and the sky. Towards the picture's border it goes gradually. What moves in it can
  get softer than the ground itself, as the upscaler goes by the ground's motion.

The standalone has both as well, before its super resolution, and can take an Unreal game's own normals and roughness for them: see
[docs/STANDALONE.md](docs/STANDALONE.md).

### Intel Arc: faster 3x and 4x, and Sharper motion, on XMX (native)

**Faster 3x and 4x, cleaner edges (XMX native)** (`XmxPasses=1`, on) is for Intel cards on the network path XMX (native), DirectX 12. XeFG's own network
stays, with these things done for it, all from FakeMichau's dlssg-to-xefg:

- The networks that find the motion run once for two real frames. Each generated frame takes its share of that motion. XeFG runs them anew for each one.
  **Share flow nets between fake frames** (`ShareFlows=0`) turns only this part off.
- Where the game gives motion vectors smaller than the output, the edges of what moves are padded, as on the other paths.
- **Sharper motion** (`SharpMotion=1`, off at first) works here too, without *Warp colors in composition*. It costs time: FakeMichau measured 4.53 ms with
  it and 4.09 without for the frames of 4x at 1440p on an Arc B580. It stays off while XeFG puts a game's separate interface in, and with the debug lines.

With OptiScaler's **FG Output** set to XeFG, XeFG's own swap chain makes the frames, and the mod leaves it alone on an Intel card. **The mod's passes in
XeFG's XMX network** (`HostXmxPasses=1`, off at first, among the XeFG host's options) gives it the same: motion once for two real frames at 3x and 4x,
padded edges, and *Sharper motion* where that is on and XeFG puts no separate interface in. FakeMichau's mod doesn't have that there. Restart the game after
turning it on.

The line below each box says what runs. Where XeFG does something that the mod doesn't know, XeFG's own passes run and the line says why.
`XEFG_XMX_PASSES=0` turns it all off without the menu. It hasn't been run on an Intel card with this mod yet: in
the tests something else records what XeFG's network records there.

### Lower latency with XeFG's output

**Keep the game from working ahead** under *Pacing & latency* (`HostLowLatency=1`, off at first) is for DirectX 12 games without Reflex, XeLL or
Anti-Lag 2, with OptiScaler's **FG Output** set to XeFG. Where the graphics card is the slow part, a game works up to three pictures ahead of it, and what
you did waits in between. With this the game is held where its call to show a picture comes back, until its next picture is about to be needed.

- It takes effect at once. The line below the box says for how long the game was held.
- The frame rate can drop a little, by about 1 % in the tests. Where the game itself is the slow part, nothing is held.
- Next to Reflex, XeLL or Anti-Lag 2 it finds nothing left to do.
- Where the graphics card takes longer than 100 ms three times in a row, it stays off until the game's swap chain is made anew. The line says so.
- Untried in games so far. The standalone has the same as `LowLatency=1`.

### Frame Warp with XeFG's output

With **FG Output** set to XeFG, **Turn the frames with the mouse (Frame Warp, experimental)** under *Pacing & latency* (`HostFrameWarp=1`)
turns every frame that XeFG shows, the generated ones and the game's own, to where the mouse points right before it is shown. Looking around
has next to none of the game's and of frame generation's delay then. It is off until you turn it on.

- It works from the game's next start on, as XeFG's swap chain has to be seen while it is made. After that the box turns it off and on at once.
- `XeMFG-Host.exe` from the package's `standalone` folder follows the mouse. It has to be beside the dll, in a folder `standalone` beside it, or in
  up to three folders above it.
- How wide the game's view is and how far down its camera looks is seen while the view turns, where the game doesn't say. Until then it is taken for
  90 degrees from left to right at 16:9.
- It needs a few seconds of looking around in the game to find out how the view follows the mouse. The tab says when it knows. A camera that glides
  on after the hand is found out about as well.
- A gamepad's right stick works as well, if Windows has it as an Xbox controller (XInput). The one of the two that moved last counts. Untried so far.
- The interface stays in place where the game gives XeFG a picture without it, or the interface by itself. Without those, what stands still on
  the screen while the view turns is taken for it.
- A hero seen from behind, a weapon or a wheel is held as a whole or turned as a whole, by how much of it stands still, so that it isn't torn.
  A weapon that sways after the view stays held by its own movement, also where the view turns back. The scene close beside it turns with the rest, and
  what comes out from behind it is taken from the game's picture before, where that shows it.
- **What is nearer than this stays still** (`HostWarpNear`, in hundredths, off at first) is for a weapon or hands that sway as the view turns, which
  can't be told from the scene by that. It goes by the game's depth and is in the game's own unit: 0.75 is a good start where that is a meter, as in
  most engines, and 75 in Unreal Engine, where it is a centimeter. A wall that is as near stays still as well. The tab says where the game's picture
  begins, or that the game doesn't say how far away things are.
- **Measure how near the weapon is** (`HostWarpWeapon=1`, experimental, off at first) finds that limit by itself. While the view turns, a weapon or
  hands go along with the screen and are nearer than all of the scene, so the limit is put between the two. It takes a second or two of looking
  around, follows when another weapon is taken out, and is dropped when there is none any more. Where nothing is found, the limit above counts. With
  walls all around that are as near as the weapon it finds nothing. Not tried in a game so far.
- **Turn around the hero in third-person games** (`HostWarpOrbit=1`, experimental, off at first) is for a camera behind the hero. It goes around the hero
  with the mouse, so what is near moves less than the sky, and Frame Warp alone turns the ground and the walls too far. With this every place is turned by
  as much as it is far away, and what the camera goes around is found from the game's motion and depth in a second or two of looking around. The line
  below the box says how far ahead that is. A first-person game stays as it was. *Remember what was at the edges* rests while it is used.
- **Read the mouse as late as possible** (`HostWarpLate=1`, experimental, off at first) is for frames that wait for the graphics card after their turn
  was worked out. The tab says how long they do. With this the turn is worked out again about every half a millisecond until the graphics card gets to
  the frame, which then takes the newest one, and the tab says by how much that is newer. It gains that wait and nothing else, so under half a
  millisecond there is nothing to gain. Not tried on a real card so far.
- **A frame is turned by at most** (`HostWarpMost`, 3 to 25 degrees, 15 at first) is for quick turns. With more the view follows a flick closer, and
  more of the edge that it goes to is stretched, as the game hasn't drawn that yet. Slow turns are the same with every one. Untried in games so far.
- **Remember what was at the edges** (`HostWarpMemory=1`, experimental, off at first) is for a view that turns back. What the game's pictures showed in
  the last second is kept by its direction, without the interface and a weapon that is held, and fills the edge of a frame where the two pictures
  around it have nothing. So less of the frame is stretched. It takes 32 MB of video memory. While you walk, things that are close are seen from where
  you were up to a second ago. In a made-up hall, frames that lack something at an edge were off by 43 to 52 % less with a view that only turns, and by
  9 to 34 % less when walking or running. Not tried in a game so far.
- Where a game darkens the rim of its picture, that rim stays where it is and doesn't go along with the view. How dark it is is seen while the view turns.
- It pauses while there is a cursor. In a quick turn, what comes into the view at an edge is taken from the game's own
  pictures before and behind the frame. Only what neither has is stretched, and what is missing of the turn beyond that is made up for less and less
  instead of stopping at once.

### Even frames that hold the game back

XeFG makes a picture's frames only after the last frame before it was shown. From 3x on the mod shows them in even steps, so a graphics card that
needs longer for the first frame than one of these steps makes the whole game slower. **Don't hold the game back (3x and more, experimental)**
under *Pacing & latency* (`HostPacingYields=1`) makes the steps a little shorter while that happens: the game keeps more of its rate, and one gap
in each group is a little longer than the others. It is off until you turn it on. Compare the game's own frame rate with and without it.

### Long stops at 4x and more

- **Radeon cards**: Anti-Lag, the driver's own or Anti-Lag 2, can wait inside a frame's present for 100 to 200 ms once four or more frames are shown for each
  real one. The authors of OpenNR measured that on an RX 9070 XT. If your game stops for a moment again and again at 4x, turn Anti-Lag off in
  the game, in OptiScaler and in AMD's driver, or use 3x.
- **RivaTuner (RTSS, which comes with MSI Afterburner)** can hold generated frames back when its overlay is in the game. The mod's menu says when it is.

### NVIDIA DLSS: dll and presets

On NVIDIA cards, in games that have DLSS Super Resolution or Ray Reconstruction, **Change the game's DLSS (experimental)** under *NVIDIA DLSS: dll
and presets* (`NvDlss=1`) does two things. It is off until you turn it on, and needs one restart of the game then.

- **A newer dll.** Put `nvngx_dlss.dll` (Super Resolution) or `nvngx_dlssd.dll` (Ray Reconstruction) beside this mod's dll. It is loaded instead of the
  game's if it is newer and signed by NVIDIA; the game's files stay as they are. The mod brings none of NVIDIA's files. `NvDlssDlls=0` turns this
  part off.
- **The preset**, which is the network that NVIDIA's dll runs: J, K, L or M for Super Resolution (`NvDlssPreset=10` to `13`), D, E or F for Ray
  Reconstruction (`NvDlssdPreset=4` to `6`), `0` for the game's. Another one counts at once in most games. Where the NVIDIA app sets a preset, that one
  stays until the next start of the game if none was picked here before.

The menu shows which version runs, whose it is and with which preset, and why the dll in the mod's folder isn't used if it isn't. Games with an online
anti-cheat may not allow a changed dll.

### Three buttons for all settings

Beside **Save Settings** at the end of the tab, and at the top of the standalone's own tab:

- **Default Settings**: faster, and the picture stays as good or gets better. It puts every other setting back to its default. It takes the place of
  the earlier *Reset Defaults* and *Apply recommended settings*.
- **Max Performance**: the fastest. Generated frames look slightly worse.
- **Quality**: the best generated frames, with fewer errors. A little slower than Default Settings.

A line below says how many settings changed, how many of them only count after a restart of the game, and which were left alone because an environment
variable sets them. **Save Settings** keeps them for the next start (in the standalone they are kept when the menu is closed), and **Undo** puts back what
was there before. Max Performance and Quality start from the same values as Default Settings, so one can be pressed after the other. They leave alone the
network path and its WMMA settings, what mends a single game, pacing and latency, Frame Warp, ray reconstruction, light and reflections, NVIDIA's DLSS and
the diagnostics. What each button sets is in one table, `kSettings` in `src/PerfOptions.h`.

What an option does to the frame rate is the last line of its description. "Not measured" means that nobody has on a graphics card yet. The end-to-end
tests press all three on Windows' software renderer and look that everything they turn on runs together; none of them was tried in a game yet.

### Ray queries 32 lanes wide on Vulkan

For AMD cards in Vulkan games that trace rays in compute shaders: **Game's ray queries 32 lanes wide (Vulkan, AMD, Experimental)** under *Performance*
(`VkRayQueryWave32=1`, or the environment variable `XEFG_VK_RT_WAVE32=1`) asks the driver for 32 lanes for those shaders, where it picks
32 or 64 by itself. It is off until you turn it on and counts from the next start of the game. Shaders whose result can depend on the width, and cards
that only know one, are left alone, and so is any shader that the driver doesn't take that way. Most new games run their ray tracing 32 lanes wide
already and gain nothing: compare the frame rate with and without it.

In games with **RTX Remix** (Portal with RTX and others) the same setting does two other things on Radeon. Remix traces rays for only a part of the
pixels (*sparse rendering*) where the card says that it has 32 lanes; AMD's driver says 64, so it traces them all. With the setting on, Remix is told
32, and its one shader that is written for 32 gets them. And far textures that are black there (Minecraft RTX) get the usage that Remix leaves out. In
Portal with RTX the author of the layer that this comes from measured 38.8 frames per second without the 32 lanes and 48.4 with them, on an RX 9070 XT
at 4K with Ray Reconstruction. Nobody has tried it with this mod yet. The log says `Vulkan RTX Remix: the game is told 32 lanes` when it works; turn
the setting off if the picture is wrong.

RTX Remix draws with Vulkan and asks for DLSS Frame Generation itself. The mod leaves its instance and device alone as it does those of every DXVK. With **Frames in games with
RTX Remix** (`RemixFrames=1`, off, or `XEFG_REMIX_FRAMES=1`) it gets ready for them as for a Vulkan game, and the two things for Radeon above aren't done. Only a made-up game that
says it is Remix has run with it, nobody has tried a real one yet. It counts from the next start of the game.

For slow cards on **DP4A Performance**, and on the XMX model with an RX 7000 or 9000 in DX12 games: **Size of the U-Net** (`UNetScale=1` or `2`) runs the largest part of XeFG's network on a
picture of 3/4 or 1/2 of the size and enlarges what comes out. Use it where the game gives a picture without its interface (Cleaner UI's line says so):
in the end-to-end test the frames are then as near to the real ones as with the whole size (3.0 of 1023 levels off for both, 3.6 at 1/2). Without such
a picture the network needs its full size to hold thin lines and letters, and they waver (next to the interface 29 to 156 levels off instead of 7 to 12).
So it is off (`0`, *Whole*) until you pick another. The line beside it says at which size it runs. It works with DP4A Performance, with the
XMX model on RX 7000 and 9000, whose own matrix chain then runs it, on RTX cards with *Network in one chain* (below), and with the XMX model on other
cards once the next setting is on. How much time it saves with this mod's own shaders hasn't been measured. The author of the mGPU plugin for OptiScaler
measured all of frame generation on an RX 6600 at 3440x1440, with shaders of the same kind from another build: 7.3 ms at 2x and 15.6 ms at 4x with the
whole size, 6.9 and 14.4 ms at 3/4, 6.2 and 12.4 ms at 1/2. In Vulkan games it works with DP4A Performance alone, with the shaders for RX 6000 and for AMD's own
driver as well. Cards that run the XMX model by matrix cores there keep the whole size.

**Side frames' U-Net at 1/2** (`UNetSideHalf=1`, off) does that from 3x on for some of the frames only: at 4x and up for those further from the middle
between two of the game's frames, at 3x for the second. The one in the middle, which is the furthest from both, keeps the size of the setting above. It is for the same
games: without a picture of the scene alone the interface's lines are sharp in one frame and not in the next.

**The U-Net's inner layers** (`DeepReuse=1` to `3`, off, DX12, on the same paths): five of its twelve layers, which are 31 % of its arithmetic, see the picture at a quarter of
its width and less. What they find there hardly changes from one of the game's pictures to the next, so with *For every 2nd* (`1`) they run for every other one, and
in between a generated frame goes by what the frame of the same place found one picture before. They always run when the scene changes, after a pause, and when the camera begins or
ends a turn. In the end-to-end test the frames are about as near to the real ones as without it: 4.28 of 1023 levels off instead of 4.29 at 2x, 4.57 instead of 4.50 at 4x, and 4.70
with *For every 4th*. How much time it saves on a graphics card hasn't been measured. On Vulkan as well.

**The coarse motion network** (`CoarseReuse=1` to `5`, off, DX12 and Vulkan, where the port runs XeFG's motion networks by dot products): the first of the two motion networks looks
for motion at a 64th of the picture's width, and the second one corrects what it finds. With *For every 2nd* (`1`) up to *For every 6th* (`5`) all of it but its last layer runs
once in so many of the game's pictures. It always runs when the scene changes, after a pause, when the camera begins or ends a turn, and where each generated frame has motion of its
own (`ShareFlows=0`). Meant for 2x and 3x. How much time it saves on a graphics card hasn't been measured.

**Network by ACO's kernels (DX12, RX 7000/9000, Experimental)** (`AcoUNet=1`, or the environment variable `XEFG_ACO_UNET`, `1` or `0`) runs that network with the XMX
model on machine code that ACO, the compiler of Linux' driver for AMD, has made of Overclockers' kernels for these cards. **It is off, and nobody has run it on a real
card yet**: the machine code has only run on an emulated processor. See [Trying ACO's kernels](#trying-acos-kernels-rx-7000-and-rx-9000).

**Networks by ACO's kernels (DX12, RX 6000, Experimental)** is the same option on RX 6000 and the integrated graphics of RDNA 2 (the Steam Deck's, 680M, 610M). There are kernels for all
three networks, for DP4A Performance and, with the setting below, for the XMX model: 29 of them, for every layer but those that read or write XeFG's textures. They are
one more set for *Faster networks (DX12, RDNA 2)*, which has to be on: the mod compares every byte of what they write with the usual ones' output, then times them in the game against the
other sets, and each network keeps the quickest. **Off, and nobody has run it on a real card yet.** The line beside it says what came of it, and the log has the lines with
`dp4a_aco` and `dp4a_fast_networks`.

**Faster networks for the XMX model** (`Model16UNet=1`, DX12 and Vulkan): the paths that run XeFG's XMX model on graphics cards without Intel's matrix cores (RX 6000,
RTX and others) take the kernels of DP4A Performance for its U-Net and its two motion networks, too. The U-Net is the same network there with other
weights, the motion networks have two layers more and a last layer of their own. The picture stays the same. On RX 6000 cards
**Faster networks (DX12, RDNA 2)** and **(Vulkan, RDNA 2)** then count for this model, too. They are on by default and only count on RX 6000 cards:
the same picture, with kernels in the shapes that Valarck found to be the fastest there. On Vulkan, seven of the U-Net's twelve layers also need a third fewer
products: their kernels are made while the game runs, from the weights in your own `libxess_fg.dll`, and the usual ones run until they are there. FakeMichau
measured about 6 % less GPU time for these on an RX 6700M in his mod. Nobody has measured this build on such a card yet. The mod runs both kinds side by
side for three frames first and compares what they wrote. If anything differs, the usual kernels go on and the log says which one it was.
Then the mod times them in your game: they and the usual ones take turns for some seconds, and each of the three networks keeps the ones that take
less time on your card. On DX12 the two motion networks have a third kind in this contest: the same kernels with their loops left as loops. AMD's compiler makes
them less than half as long that way, and the longest of the others doesn't fit into these cards' instruction cache. The line beside the setting says what came of it, and the log has the numbers (`dp4a_fast_networks`, `"state":"timed"`).
On RX 7000 cards with DX12 the setting is called **Faster networks (DX12, RDNA 3)**: there DP4A Performance runs its shaders with 32 pixels side by side,
and these cards can also take 64. Which is quicker isn't known beforehand, so the mod compares and times both in the same way. Vulkan takes 64 on
these cards already. Nobody has measured it yet. The kernels that were made for the RX 6000 take part there, too.
Every other card, NVIDIA's, Intel's and AMD's older ones, can run those kernels as well, and there the setting is called **Faster networks (DX12)** or **(Vulkan)**. They only
need waves of 32. Nobody has measured them there, so it goes as above: compared byte for byte first, then timed in your game, and where they aren't faster the usual ones stay.
RX 7000 and 9000 have a version of their own already, and on Vulkan it is only for cards without matrix cores. It is off by default until somebody has measured it: write `model16_unet` into
`dlssg_to_xefg_measure.txt`.

If the graphics card's driver crashes while it makes or first runs one of the shaders of these networks, only that one is left out at the next start, and not
all of DP4A Performance. The menu names it under the network path. After two starts without it the mod tries it once more, or at the next
start with the button there.

**OptiScaler's own reprojection.** Since 11 December 2026 OptiScaler can also turn the frames that this dll makes, for DLSS-G games on Direct3D 12. It
draws over a frame on the command list that the frame was asked for on. With the Vulkan WMMA bridge on an RX 9000, and on an Intel card in a game that
asks for its frames on a compute queue, the frame is written after that list, so it goes over what OptiScaler drew: the interface is missing in the
generated frames and they aren't turned. The dll tells OptiScaler when it does so (`OptiScaler.DLSSG.OutputsWrittenLater`), but OptiScaler doesn't ask for
that yet. Until it does, use only one of the two: turn the reprojection off, or set the network path to one without the bridge.

## Build

Visual Studio 2026 (v145 toolset), open `dlssg-to-xefg.sln` and build Release x64. The output lands in `bin\Release`.

The Vulkan runtime needs the Khronos Vulkan headers (MFG-Unlocker builds against 1.4.363): pass
`-p:VulkanIncludeDir=<folder that has vulkan\vulkan.h>`, the `include` folder of a
[Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) checkout, or have the Vulkan SDK installed (`VULKAN_SDK`).
Without them the build warns `Vulkan runtime: NOT built` and makes a dll that has none, which sends Vulkan games to
`MFGUnlocker.asi`; the build says `Vulkan runtime: built in` when it has it. The layer's sources and MinHook are in the repository
(`src/vulkan`, `third_party/minhook`, see [NOTICE.md](NOTICE.md)).

GitHub Actions builds it too. `build.yml` runs on every push and pull request: it clones the Vulkan headers, builds Release x64
(and fails if the dll came out without the runtime), checks that the dll exports every function the sources declare
(`tools/CheckExports.py`, the OptiScaler plugin entries `OptiPluginInit` and `InitializeASI` among them) and keeps
`XeMFG XMX\dlssg\...` as a workflow artifact, with the licenses a binary has to carry. Three Linux jobs run the tests of the
Vulkan provider, the Vulkan runtime's decisions and syntax (and those of `tools/CheckXeFgBuild.py`, `tests/xefg_build`), and the
models reader. `release.yml`, started by hand on a branch, publishes the package of the branch's last commit: the artifact of its
green `build.yml` run as it is. It builds nothing itself.

The ported XeSS MFG programs are not committed, and no MFG-Unlocker checkout or submodule is needed: the build
downloads its pinned v1.7.0 release dll, extracts the program set and the validated tensor-core fatbin into
`bin\Release\xefg_mfg_programs`, which has to ship next to the dll. The download and its contents are checked against
pinned SHA-256 values and cached under `obj\Release\packages`. The generated folder also carries MFG-Unlocker's MIT
LICENSE. For an offline build, pass `/p:MfgUnlockerDll=<path to MFGUnlocker.dll>`. No local CUDA toolkit is needed:
`xefg_cuda_layers.fatbin` is the pinned RCDATA 7300 resource (`2ffae52e…`) from that dll.

The Vulkan models aren't committed either, and neither is the asi they come out of. Where the build takes them from, first
that exists:

- locally, `/p:MfgUnlockerAsi=<path to MFGUnlocker.asi>` writes them to `bin\Release\xefg_mfg_programs\vulkan` (Python 3.8 or
  newer on PATH, `/p:PythonExe=` picks another one);
- in GitHub Actions, the folder `third_party/xefg_mfg_programs/vulkan` (what `tools/ExtractXeFgVulkanPrograms.py` writes, from the
  current extractor), or an `MFGUnlocker.asi` at `third_party/MFGUnlocker.asi` that `build.yml` checks with
  `tools/InspectMfgUnlockerAsi.py` and extracts. Either way the artifact has the models next to the dll and the models test runs on
  them. They are Intel derived program data, so commit them to a private repository only.

Without either the dll is built the same and its tab says the Vulkan models aren't installed: copy the folder next to the dll.

A `libxess_fg.dll` at `third_party/libxess_fg.dll` is checked too, by the models test: it runs `tools/CheckXeFgBuild.py` on it, with
the models of the steps above when there are any (see [Checking a libxess_fg.dll](#checking-a-libxess_fgdll)). It is Intel's, so the
same applies: `*.dll` is in `.gitignore` on purpose, and only a private repository should get it (`git add -f`).

The tensor-core route is optional at runtime. The fatbin has SASS for RTX 20/30/40/50 and is loaded next to the program
set; no CUDA runtime is linked or shipped. On an RTX GPU the log shows `cuda_route active`, then `cuda_layer` lines,
with `cuda_dispatch_fallback` for any layer it had to leave on DXIL. The layer hashes are those of XeFG 3.0.2's programs
(`libxess_fg.dll` 1.3.1), and XeFG 1.3.4.95 carries the same 13 Intel programs byte for byte, so both builds get the same layers
(a build that doesn't have them keeps those layers on DXIL; see [Checking a libxess_fg.dll](#checking-a-libxess_fgdll)). Set
`XEFG_TENSOR_CORES=0` to force the DXIL path without
deleting the fatbin. `CudaRoot` is only for rebuilding the kernels from source with CUDA 13.2 during development; it
overwrites the extracted fatbin in the build output. The same fatbin serves the Vulkan route, see
[Tensor cores (NVIDIA)](#tensor-cores-nvidia); `tests/vulkan_runtime/check_layer_tables.py --fatbin <file>` checks it (the pinned
SHA-256, all 16 kernels) and that the two routes' layer tables agree, `build.yml` runs it on the build's output.

### The network in one chain (experimental)

**Network in one chain (DX12, RTX, Experimental)** in the menu (`CudaChain` in OptiScaler.ini, or the environment variable
`XEFG_CUDA_CHAIN`, `1` or `0`) runs the U-Net of the ported model as 18 kernels in memory of their own, which hand their results on
without XeFG's textures in between, and the first layer of the two flow nets on tensor cores as well. Which kernels run depends on
the card (RTX 50, RTX 30 and 40, RTX 20) and on the resolution. It is off by default: nobody has measured it on a card.

The image stays the same. The card first runs a test kernel with a known answer, then the chain runs beside the layers it is to
replace and every texel is compared. Only then does it take over. When anything differs, or the driver refuses something, it stays
off until the next start and the menu and the log (`cuda_chain`) say why. It takes more memory: 42 MB at 1080p, 71 MB at 1440p,
158 MB at 4K. The kernels are in `xefg_mfg_programs\xefg_cuda_chain.fatbin`; without that file it says so and stays off. If the game
crashes during its first launches, the whole CUDA path is off at the next start, as after a crash in the layers' own kernels.

To compare, stand still in one scene, wait until the menu says `on`, then note the FPS with the option on, off, off and on again.
**Measure features** in the menu does this by itself and lists it as `cuda_chain`, see [Measuring features in-game (M1)](#measuring-features-in-game-m1).

### Small tiles on RX 7000

For the XMX model on matrix cores in DX12 (*D3D12 Native WMMA*), RX 7000 cards have a second set of kernels (`wmma\unet_chain\amd_ext_rdna3_small`). A matrix multiply takes them 32 cycles and an RX 9000 8, so
what counts is how many waves the registers leave room for, and smaller tiles leave more. Both sets write the same bytes. In the game they take turns for some seconds, for each size of the network by
itself, and the one that takes less time on your card stays. Nobody has timed them on an RX 7000 yet. The log says what came of it: `"state":"small_tiles"`, with `"runs":"small"` or `"usual"`. To compare by hand set
`XEFG_UNET_SMALL_TILES`: `0` never, `2` always. On Vulkan the mod has a choice of its own for these cards, *Time both matrix shaders (RX 7000)*.

### Trying ACO's kernels (RX 7000 and RX 9000)

For AMD's own driver on Windows, a DX12 game and the XMX model on matrix cores without Vulkan. There are kernels for RX 7000 and RX 9000 cards and for the integrated
chips of RDNA 3 (740M to 780M) and RDNA 3.5 (820M to 890M, 8040S to 8060S). The integrated ones only run them if AMD's driver gives Direct3D 12 their matrix cores,
which nobody has looked at yet: if it doesn't, the line says *off: this card doesn't run the networks by Direct3D 12's matrix cores*. Turn on **Network by ACO's kernels** in the menu while frames are generated.
The line beside it says what it is doing, and the picture is the ordinary one until the end:

1. *getting ready*: AMD's driver takes the 12 kernels, one a picture, with the root signature that they go with. A driver that doesn't take that gets them without it. If it
   refuses one both ways, all of the network stays on the ordinary kernels.
2. *comparing its picture, step 1 of 12*: each step also runs on the new kernel beside the ordinary one, and every byte of what both wrote is compared. Where a scale is
   rounded, 1 byte of 256 may be 1 apart. Any other difference, and it stays off. This needs a picture that isn't empty, so not a loading screen.
3. *measuring both, for about 10 seconds*: both take turns, and the frame rate doesn't say anything yet.
4. *on, same image, takes 8.0 % less time*, or *off: the ordinary kernels are as fast on this card*. While it's on, a step is compared again now and then.
5. Two of the steps, 2 and 11 of the 12, have a second kernel that goes down the picture row by row: it keeps its weights in registers and reads each row once, where the
   first one reads some of them again. Each of the two is compared and timed by itself, about 10 seconds for each, and runs only if it is faster. The line then ends
   with *1 layer row by row* or *2 layers row by row*. In the log: `row_by_row`, and `row_by_row_off` if the driver refuses one or it writes something else. The other
   kernels stay in use then. By its instructions this is for 1440p and up; whether a card gains anything isn't known yet.

At another resolution 2 to 5 begin again. With **Size of the U-Net** or **Side frames' U-Net at 1/2** the first and the last of the 12 steps stay on the ordinary kernels, and with
**The U-Net's inner layers** the steps that are left out stay so.

What helps us: the name of the card, the driver's version, what the line said in the end, and the log (`dlssg_to_xefg_intel_is_better.log`, the lines with `aco_unet` and `d3d12_native_wmma`). If the game crashes
or hangs, start it once more so that the next log has it: the option then stays off by itself, until you untick and tick it or set `XEFG_ACO_UNET_FORCE=1`. That time
the driver gets the kernels without their root signature; `XEFG_ACO_ROOT=0` does so from the start, and `1` never. To see the
new kernels whatever the clock says, set `XEFG_ACO_UNET=2`. **Measure features** lists it as `aco_unet`.

**In a Vulkan game** it's the same option, for the same cards with AMD's own driver for Windows. Turn it on, then start the game again: the driver has to give what it needs
when the game begins. It compiles three small shaders, the mod puts the kernels into what came out (`VK_KHR_pipeline_binary`) and hands that back. The line then goes
through the same steps. A driver that refuses any part of it, or is too old, leaves the ordinary kernels, and if the game crashes, it stays off the next time. The smaller network
and the last step with the composition aren't there on Vulkan. **No card has tried this yet**: the kernels have run inside made-up driver files on an emulated processor, and the
rest on Mesa's software renderer with stand-ins for them. The log has the lines with `aco_unet_vulkan`, too.

`tools/aco` makes the file with the kernels, `xefg_mfg_programs\wmma\unet_chain\aco\aco_unet.bin`, out of `src/MfgPort/Aco/kernels` with Mesa 26.3.2, and `aco.yml` checks on every
change that the committed one is exactly that and that each kernel does on all ten chips (gfx1100 to gfx1103, gfx1150 to gfx1153, gfx1200 and gfx1201) what the layer has to.
`aco_rdna2.bin` beside it has RX 6000's, which are the DP4A kernels of this mod, Valarck and Delta-FG by the same compiler (`BuildAcoRdna2.py`). `aco.yml` checks these on an emulated
processor, too: they write what the SPIR-V they are made of has to, byte for byte.

Until January 2, 2027 the compiler was Mesa 25.2.8. On the emulated processor the kernels of 26.3.2 write the same bytes with fewer instructions: 1 to 16 % fewer on RX 7000 and 3 to
16 % on RX 9000, where the matrix multiplies, which take most of the time, are as many as before. On RX 6000 it's between 7 % fewer and 12 % more, the more being scalar ones that
run beside the others. Many of RX 7000's take more registers, which is what the new compiler is after: fewer waves at once, each with fewer waits. **Whether a card is faster with them nobody has
measured yet.** To find out, compare what the line says with a build from before that day, in the same game at the same settings: *takes 8.0 % less time* is always against the same ordinary kernels.

### Trying the tensor-core path

1. Build Release normally; the pinned fatbin is extracted automatically. Only set `CudaRoot` if you changed the kernels.
2. Keep `libxess_fg.dll` 1.3.1 (XeSS SDK 3.0.2) or 1.3.4.95 next to the dll: the route's layer hashes are of the programs that
   both carry. For another build, `python tools/CheckXeFgBuild.py libxess_fg.dll` says whether it has them.
3. Launch, then check the log for `cuda_route active`, `"compute_capability":"12.0"` on an RTX 50 card, and
   `cuda_layer` lines. `cuda_dispatch_fallback` means that layer stayed on DXIL by design or because its bindings
   were incomplete.
4. If the log says `Tensor-core route inactive: <reason>`, send that line and the surrounding `cuda_route` lines; the
   reason distinguishes a missing fatbin, a non-NVIDIA/unsupported adapter, a wrapped device, and NVAPI failure.
5. For a Vulkan game, look for `Vulkan tensor cores: ready on compute capability 12.0, 17 layers` and the `cuda_route_vk` lines
   (`"state":"active"`); the **Tensor cores** line of the tab says `on · sm_120`, and its tooltip counts the layers launched. When it says
   unavailable, the line `Vulkan tensor cores: unavailable, <reason>` is the thing to send, with the `Vulkan device … prepared for XeFG`
   line (it says whether the device got the NVX extensions), the `Vulkan XeMFG ready` line and any `cuda_vk_fallback` lines.

## Measuring features in-game (M1)

To measure the real-frame time impact of each active feature (`overlap`, `optical_compose`, `rewritten_warp` and the
others of the menu) using paired off–on–on–off ABBA blocks:

1. **Turn OFF V-Sync and any FPS cap** (in-game, driver, or RTSS). When the frame rate is capped, the measured delta is
   meaningless and the result file flags `fps_cap=1`.
2. Either click **Measure features (about 1 minute)** in the overlay **Diagnostics** section (5-second countdown to close
   the menu), or run `tools/xefg_measure_test.bat` next to the DLL before launching the game (`rewritten_warp` requires
   the config file created by the `.bat` so both stock and rewritten 7423 pipelines are prepared at startup).
3. Load into a scene and **stand still** for about 1 minute. Results are written incrementally to
   `dlssg_to_xefg_measure_result.txt` next to the DLL (and logged); run the `.bat` a second time to print the results
   and remove `dlssg_to_xefg_measure.txt`.
4. **Copy the results**, the button under them in the menu, puts one line on the clipboard to paste in a message: the graphics
   card, the driver, the size, each feature with how sure its number is, and what makes them doubtful (an FPS cap, a full card).

The times of a graphics card only compare at the same clock. Under each result a line `card_of=<feature>` says what the card
did on both sides, asked once a second: its clock, its power (percent of what it may draw; Windows has no watts), its
temperature, how much of the game's memory had to go into RAM (`in_ram_mb`, a known cause of stutter once frames are
generated), and on NVIDIA cards why the driver held the clock back (`held_back`). When the clocks of the two sides are more
than 2 % apart the result is `verdict=not_sure`: measure again, with the clock locked if you can. What the card or its driver
doesn't say is `unknown`, never 0; with an unknown clock (`clocks=unknown`) the times stand as they are.

A higher FPS doesn't mean smoother frames. When XeFG is the game's own frame generation (or OptiScaler's), the results also
say how even they come out: `uneven_off` and `uneven_on` (percent, 0 is perfectly even) and `pace=smoother` or
`pace=rougher`. In games on DLSS Frame Generation Streamline presents the frames and the mod can't see it
(`out=not_observed`): record with [PresentMon](https://github.com/GameTechDev/PresentMon) instead, about 30 seconds each
with the setting off, on, on and off, and compare the files with
`python tools/present_cadence.py --mult 4 off1.csv on1.csv on2.csv off2.csv`.

## A report to send

**Make a report to send** in the menu's **Diagnostics** section makes one zip, `XeMFG-Report-<date>.zip`, beside the log. It is for a tester who has found something wrong, in games on Direct3D 12 and
on Vulkan, on Windows and on Linux. After a crash, start the game once more and press it then. In it are

- `report.txt`: what the menu's status says, the graphics cards with their drivers (from the registry: OptiScaler can name another card to the game), Windows or Proton, the environment variables that
  count, and what is in the zip and what isn't,
- `files.txt`: version, size and SHA-256 of what is loaded in the game, and of the files in `xefg_mfg_programs` and `rr`, for copies that aren't whole,
- the mod's logs of this start and of the one before, its measurements, `OptiScaler.ini` and OptiScaler's log. Of a log of more than 6 MB the beginning and the end,
- the newest three dumps that this mod wrote (*Crash minidump*).

The names of the player and of the computer are taken out of every text, and written over in the dumps, where everything keeps its place. A dump has the stacks of the game's threads. What else of the
player's lies there can't be told, and the menu and `report.txt` say so. OptiScaler's own dumps have all of the game's variables in them and stay out, and so do recordings; they are named.

## Recording a game's frames

**Record 8 frames** in the menu's **Diagnostics** section keeps eight of the game's frames in a row, with all that the game gives frame generation: the
picture, the one without the interface, the interface where the game gives it, the depth, the motion vectors, the camera and DLSS-G's other numbers. A frame
that looks wrong in a game can be made again outside of it that way, and two versions of this mod can be compared on the very same frames.

Nothing is kept until the button is pressed. The textures are packed without loss on the graphics card, which stutters the game for a moment, and are written
to a new folder in `recordings` beside the log, whose place the menu then shows. The files show what was on the screen: look at them before you pass them on.

```
python tools/ReadRecording.py info "<folder>"
python tools/ReadRecording.py export "<folder>" frames --every 2
recording.exe dlssg_to_xefg_intel_is_better.dll frames -card
```

`--every 2` gives the mod every second frame, and `recording.exe` (`tests/end_to_end/recording.cpp`, its build line is in `build.yml`) says how far what it
generates between them is from the frame that the game had there.

Ghosts and tears can also come from what the game gives. This says whether its motion vectors, its depth and its picture without the interface fit the
pictures, and if not, whether the vectors point the other way, are too long or too short or a frame late, the depth is upside down or beside the picture, or the
picture is that of another frame. Record while the camera turns: where nothing moves nothing can be told.

```
python tools/ReadRecording.py check "<folder>"
```

Where one of this mod's ray reconstructions runs, **Record 8 frames of ray reconstruction** appears below it. It keeps what the game gives that one: the noisy
picture, the depth, the motion vectors, the normals, how rough and of what color everything is, and the other textures that there are. The mod's own ray
reconstruction can make the pictures of them again outside of the game, and `-against` says how far they are from those of another version. `own_rr.exe` is in the
artifacts of the workflow *Own ray reconstruction*.

`check` works with such a folder as well. It says whether there are pixels that are no number, through how many places within a pixel the camera goes, and
whether the game tells how far away what is mirrored is.

```
python tools/ReadRecording.py export "<folder>" play.bin
own_rr.exe -play play.bin own_rr\temporal.vkoidnw pictures.bin [-against other.bin]
```

## Credits

The port in `src/MfgPort/` and `src/MfgKernels.cpp` is from [MFG-Unlocker](https://github.com/dashdogy/MFG-Unlocker),
MIT licensed, Copyright (c) 2026 Michael Robles. The CUDA route and kernels in `src/MfgPort/Cuda/` are also from
MFG-Unlocker. The Vulkan models and the D3D12-on-Vulkan layer that runs them (`src/vulkan/`), with its tensor-core launcher
(`xvk_tensor.cpp`), are MFG-Unlocker's too, as are the Vulkan provider this dll's runtime is ported from; the hooks use [MinHook](https://github.com/TsudaKageyu/minhook). See
[NOTICE.md](NOTICE.md).

## License

GPLv3, see [LICENSE](LICENSE).
