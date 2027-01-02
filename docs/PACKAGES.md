# The two packages

Every build makes two, `XeMFG-OptiScaler-<number>` and `XeMFG-Standalone-<number>`, and a release has the same two. Each has everything that its features can use. (`dlssg-to-xefg-<number>` is what the
build's own tests run with, without guides and without the files of others.)

| Package | For | What is in it |
| --- | --- | --- |
| OptiScaler | games played with OptiScaler | the mod (`custom`), the early loader for Vulkan games (`plugins`), `XeMFG-Host.exe` for Frame Warp, and the files for ray reconstruction |
| Standalone | games without OptiScaler | the standalone for 64 and 32-bit games, the mod (`custom`), and the files for super resolution (`XeMFG-SR`, `UnityUpscalerBridge`) |

In both the menus' languages are in `custom\XeMFG XMX\dlssg\languages`, from the folder [languages](../languages) of this repository, with a `template.pot` that the build makes from the code.

Each has `XeMFG-Guide` with a guide for every feature that it has ([docs/guide](guide)), the changelog and the licenses, `Get-files.bat`, `Get-files.sh`, which is the same for Linux, and `Setup.bat`.

`Setup.bat` puts the package into a game, says what is missing, and takes it out again. In the edition for OptiScaler it goes where OptiScaler looks (`[Libraries] OptiDllPath`, the folder `OptiScaler`, or
beside its dll), and the few lines of `OptiScaler.ini` that it needs are set: `LoadAsiPlugins` always, the choice of frame generation only where the player has made none. A backup and a record make
**Undo** put back what it wrote, unless the player has changed it since. In the standalone edition it picks the `.asi` by the bits of the game's `.exe`. `XeMFG-Guide\files.txt`, which `make_packages.sh`
writes, tells it which files are the package's own. `tests/windows/setup_test.py` plays it through on made-up games in the build.

`tools/package` makes them: `fetch_others.sh` gets the files of others from their makers' own pages (the two for Arc graphics have none) and compares each with the SHA-256 in `others.tsv`, `make_packages.sh` puts them where the mod looks, and
`make_guides.py` writes the guides. None of these files is in the source here, and nothing in them is changed. Everything that uses them is off until you turn it on.

| File | For | From | License | In |
| --- | --- | --- | --- | --- |
| `XeMFG-SR\libxess.dll`, `libxess_dx11.dll` | XeSS in the standalone (`SuperResolution=2`) | Intel XeSS SDK, [intel/xess](https://github.com/intel/xess) commit `8fe81bd` | `licenses\Intel-XeSS.txt` | Standalone |
| `XeMFG-SR\amd_fidelityfx_loader_dx12.dll`, `amd_fidelityfx_upscaler_dx12.dll` | FSR in the standalone (`SuperResolution=3`) | AMD FSR SDK 2.4.0, [FidelityFX-SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) commit `7539ae8`, `Kits/FidelityFX/signedbin` | `licenses\AMD-FSR-SDK.md` | Standalone |
| `XeMFG-SR\fsr4\<card>\exact` and `lossy` | FSR 4 on an RX 6000, RX 7000 or integrated graphics (`FsrShaders=1` or `2`) | [fsr4-shader-performance-overrides](https://github.com/zgauthier2000/fsr4-shader-performance-overrides) `dll-2026-11-22`, AMD's dll with rewritten shaders | AMD's and GPL-2.0-or-later, `licenses\fsr4-shader-performance-overrides`, with its source | Standalone |
| `XeMFG-SR\OpenSrRuntime.dll`, `opensr`, `opensr-gfx11`, `opensr-gfx103` | DLSS's networks on a Radeon (`SuperResolution=4`) | [OpenSR 0.1.6](https://github.com/OpenNeuralRendering/OpenSR) | GPL-3.0-or-later, `licenses\OpenSR`, with its source | Standalone |
| `XeMFG-SR\odd-dlss\nvngx.dll` | quicker kernels for DLSS's networks K and M on an RTX 50 or 40 (`DlssPreset` 1, 14 and 15) | [Odd DLSS 1.2](https://github.com/Oddalliance204/Odd-DLSS) | MIT, `licenses\Odd-DLSS` | Standalone |
| `XeMFG-SR\arc\nvngx.dll` | FSR 4 and DLSS's networks on the matrix units of Intel's Arc graphics (`SuperResolution=3` with `FsrShaders` at 1 or 2, and 4). Taken on Intel's cards that have them only | made for OptiScaler, 4.0.2.2 (test build 6 of 2027-01-02), this repository's branch [files/intel-arc](https://github.com/kedaitinh12/dlssg-to-xefg-xmx/tree/files/intel-arc) | closed, handed on with its author's permission, `licenses\Intel-Arc-files.md` | Standalone |
| `UnityUpscalerBridge` | where super resolution goes in a Unity game | [UnityUpscalerBridge 0.5.2](https://github.com/cdozdil/UnityUpscalerBridge) | GPL-3.0, beside it, with its source | Standalone |
| `custom\XeMFG XMX\dlssg\rr\amd_fidelityfx_denoiser_dx12.dll` | FSR Ray Regeneration (RX 9000) | AMD FSR SDK 2.4.0, as above | as above | OptiScaler |
| `custom\XeMFG XMX\dlssg\rr\amd_fidelityfx_upscaler_dx12_rr.dll` | the same. It is `amd_fidelityfx_upscaler_dx12.dll` under the name that this mod loads | the same | the same | OptiScaler |
| `custom\XeMFG XMX\dlssg\rr\OpenNrRrRuntime.dll` and the folder `opennr-rr` | OpenRR (RX 9000, and RX 7000 as an experiment) | [OpenRR 0.2.4](https://github.com/OpenNeuralRendering/OpenRR), `openrr-0.2.4.zip` and `openrr-gfx11-0.2.4.zip` | GPL-3.0-or-later, `licenses\OpenRR`, with its source | OptiScaler |
| `Intel-Arc\dlss\nvngx.dll`, `Intel-Arc\dlssd\nvngx_dlssd.dll` | FSR 4, DLSS and DLSS Ray Reconstruction on the same, run by OptiScaler. `Get-files.bat arc` puts them into `custom\Arc` | made for OptiScaler, 4.0.2.2 (test build 6 of 2027-01-02) and 0.2.0, the same branch | the same | OptiScaler |

Why there is a folder `Intel-Arc`: OptiScaler takes the first dll that it finds in `custom\<name>\dlssd` for ray reconstruction on every card that isn't NVIDIA's. A Radeon can't run this one. The second
one has the name of NVIDIA's dll, as OptiScaler asks for it, but it isn't NVIDIA's: `make_packages.sh` compares its SHA-256 and lets no other file of that name into a package.

Not in either of them, and what `Get-files.bat` gets when it is double-clicked, from their makers' own pages and with their SHA-256 checked:

- `libxess_fg.dll`, XeFG itself (`github.com/intel/xess`). Intel's license doesn't allow changing how it works while it runs, which this mod does. OptiScaler comes with it.
- `nvngx_dlss.dll` and `nvngx_dlssd.dll` (`github.com/NVIDIA/DLSS`), and NVIDIA Streamline into the folder `streamline` (`github.com/NVIDIA-RTX/Streamline`). NVIDIA's license doesn't let an open
  source project hand its dlls on.

Why there is a folder `rr`: OptiScaler takes the first dll that it finds in `custom\<name>\dlssg` for the mod. AMD's names come before this mod's in the alphabet, so beside it they would be loaded in its place.
