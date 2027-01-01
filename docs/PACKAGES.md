# The three packages

Every build makes three, `XeMFG-OptiScaler-<number>`, `XeMFG-Standalone-<number>` and `XeMFG-Full-<number>`, and a release has the same three. (`dlssg-to-xefg-<number>` is what the build's own
tests run with, without guides and without the files of others.)

| Package | For | What is in it |
| --- | --- | --- |
| OptiScaler | games played with OptiScaler | the mod (`custom`), the early loader for Vulkan games (`plugins`), `XeMFG-Host.exe` for Frame Warp |
| Standalone | games without OptiScaler | the standalone for 64 and 32-bit games, the mod (`custom`), and `XeMFG-SR` with XeSS and FSR for super resolution |
| Full | both | both of them in a folder each, and everything in the table below |

Each has `XeMFG-Guide` with a guide for every feature that it has ([docs/guide](guide)), the changelog and the licenses, and `Get-files.bat`.

`tools/package` makes them: `fetch_others.sh` gets the files of others from their makers' own pages and compares each with the SHA-256 in `others.tsv`, `make_packages.sh` puts them where the mod looks, and
`make_guides.py` writes the guides. None of these files is in this repository, and nothing in them is changed. Everything that uses them is off until you turn it on.

| File | For | From | License | In |
| --- | --- | --- | --- | --- |
| `XeMFG-SR\libxess.dll`, `libxess_dx11.dll` | XeSS in the standalone (`SuperResolution=2`) | Intel XeSS SDK, [intel/xess](https://github.com/intel/xess) commit `8fe81bd` | `licenses\Intel-XeSS.txt` | Standalone, Full |
| `XeMFG-SR\amd_fidelityfx_loader_dx12.dll`, `amd_fidelityfx_upscaler_dx12.dll` | FSR in the standalone (`SuperResolution=3`) | AMD FSR SDK 2.4.0, [FidelityFX-SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) commit `7539ae8`, `Kits/FidelityFX/signedbin` | `licenses\AMD-FSR-SDK.md` | Standalone, Full |
| `XeMFG-SR\fsr4\<card>\exact` and `lossy` | FSR 4 on an RX 6000, RX 7000 or integrated graphics (`FsrShaders=1` or `2`) | [fsr4-shader-performance-overrides](https://github.com/zgauthier2000/fsr4-shader-performance-overrides) `dll-2026-11-22`, AMD's dll with rewritten shaders | AMD's and GPL-2.0-or-later, `licenses\fsr4-shader-performance-overrides`, with its source | Full |
| `XeMFG-SR\OpenSrRuntime.dll`, `opensr`, `opensr-gfx11`, `opensr-gfx103` | DLSS's networks on a Radeon (`SuperResolution=4`) | [OpenSR 0.1.6](https://github.com/OpenNeuralRendering/OpenSR) | GPL-3.0-or-later, `licenses\OpenSR`, with its source | Full |
| `UnityUpscalerBridge` | where super resolution goes in a Unity game | [UnityUpscalerBridge 0.5.2](https://github.com/cdozdil/UnityUpscalerBridge) | GPL-3.0, beside it, with its source | Full |
| `custom\XeMFG XMX\dlssg\rr\amd_fidelityfx_denoiser_dx12.dll` | FSR Ray Regeneration (RX 9000) | AMD FSR SDK 2.4.0, as above | as above | Full |
| `custom\XeMFG XMX\dlssg\rr\amd_fidelityfx_upscaler_dx12_rr.dll` | the same. It is `amd_fidelityfx_upscaler_dx12.dll` under the name that this mod loads | the same | the same | Full |
| `custom\XeMFG XMX\dlssg\rr\OpenNrRrRuntime.dll` and the folder `opennr-rr` | OpenRR (RX 9000, and RX 7000 as an experiment) | [OpenRR 0.2.4](https://github.com/OpenNeuralRendering/OpenRR), `openrr-0.2.4.zip` and `openrr-gfx11-0.2.4.zip` | GPL-3.0-or-later, `licenses\OpenRR`, with its source | Full |

Not in any of them, and what `Get-files.bat` gets when it is double-clicked, from their makers' own pages and with their SHA-256 checked:

- `libxess_fg.dll`, XeFG itself (`github.com/intel/xess`). Intel's license doesn't allow changing how it works while it runs, which this mod does. OptiScaler comes with it.
- `nvngx_dlss.dll` and `nvngx_dlssd.dll` (`github.com/NVIDIA/DLSS`), and NVIDIA Streamline into the folder `streamline` (`github.com/NVIDIA-RTX/Streamline`). NVIDIA's license doesn't let an open
  source project hand its dlls on.

Why there is a folder `rr`: OptiScaler takes the first dll that it finds in `custom\<name>\dlssg` for the mod. AMD's names come before this mod's in the alphabet, so beside it they would be loaded in its place.
