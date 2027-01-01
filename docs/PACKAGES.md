# The full package

`dlssg-to-xefg-<number>-full` is `dlssg-to-xefg-<number>` of the same run with the files of others that some features need beside it. The workflow
takes them from their makers' own pages, checks each against its SHA-256, and changes nothing in them. None is in this repository. Everything that
uses them is off until you turn it on.

| File | For | From | License |
| --- | --- | --- | --- |
| `custom\XeMFG XMX\dlssg\amd_fidelityfx_denoiser_dx12.dll` | FSR Ray Regeneration (RX 9000) | AMD FSR SDK 2.4.0, [FidelityFX-SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) commit `7539ae8`, `Kits/FidelityFX/signedbin` | `licenses\AMD-FSR-SDK.md` |
| `custom\XeMFG XMX\dlssg\amd_fidelityfx_upscaler_dx12_rr.dll` | the same. It is `amd_fidelityfx_upscaler_dx12.dll` under the name that this mod loads | the same | the same |
| `custom\XeMFG XMX\dlssg\OpenNrRrRuntime.dll` and the folder `opennr-rr` | OpenRR (RX 9000, and RX 7000 as an experiment) | [OpenRR 0.2.4](https://github.com/OpenNeuralRendering/OpenRR), `openrr-0.2.4.zip` and `openrr-gfx11-0.2.4.zip` | GPL-3.0-or-later, `licenses\OpenRR`, with its source, `openrr-0.2.4-source.zip` |
| `standalone\XeMFG-SR\libxess.dll` | XeSS in the standalone (`SuperResolution=2`) | Intel XeSS SDK, [intel/xess](https://github.com/intel/xess) commit `8fe81bd` | `licenses\Intel-XeSS.txt` |
| `standalone\XeMFG-SR\amd_fidelityfx_loader_dx12.dll`, `amd_fidelityfx_upscaler_dx12.dll` | FSR in the standalone (`SuperResolution=3`) | AMD FSR SDK 2.4.0, as above | as above |

Not in it:

- `libxess_fg.dll`, XeFG itself. Intel's license doesn't allow changing how it works while it runs, which this mod does. OptiScaler comes with it.
- `nvngx_dlss.dll` and `nvngx_dlssd.dll`. NVIDIA's license doesn't let an open source project hand them on. DLSS, and OpenRR for its network, take the
  game's own or one that you put there.

Put it where the usual package goes: `custom` into OptiScaler's folder, `standalone` into a game's folder without OptiScaler. If `XeMFG-SR` already has
an `amd_fidelityfx_upscaler_dx12.dll` of another make, for example one with faster FSR 4 shaders, keep yours.
