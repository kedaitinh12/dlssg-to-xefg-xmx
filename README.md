# Files for Intel's Arc graphics

Two dlls that the packages of XeMFG have (`tools/package/others.tsv` and `docs/PACKAGES.md` on the main branch). They are here because they have no page of their own. They aren't this project's, their
source isn't here, and nothing in them is changed. The maintainer of this repository has their author's permission to hand them on. The license of XeMFG (GPL-3.0) isn't theirs.

| Archive | In it | Version | SHA-256 of the dll |
| --- | --- | --- | --- |
| `nvngx.7z` | `nvngx.dll`, FSR 4 and DLSS on the matrix units of Intel's Arc graphics, for OptiScaler | 4.0.2.2, test build 6 of 2027-01-02 | `1ab360a3b5657d00316a327fc13416bd6218ae2014a199993eb11309e1061c00` |
| `nvngx_dlssd.7z` | `nvngx_dlssd.dll`, DLSS Ray Reconstruction on the same | 0.2.0 | `76d1da665747562496e1d14fbeae07d06cad78ce27a88c2238199e83e27c52e7` |

By their own messages both read NVIDIA's networks from NVIDIA's own dlls. Those aren't here. Neither file has a signature, so a virus scanner may ask about them. `nvngx.dll` has data of AMD's FSR 4 in it,
whose license is that of the [FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK).

Test build 6, by the `BUILD.txt` in the archive, has everything of the builds 1 to 5. New in it: in a Direct3D 11 or Vulkan game it asks the game's own device what the graphics card has, and makes no
Direct3D 12 device any more, which Luma refused ("The application tried to create a non DirectX 11 device"). `OptiScaler.log` has the answer in a line with `[XMX NGX] D3D11:` or `[XMX NGX] Vulkan:`: "XMX, 16
lanes" on a B-series card or Panther Lake, "XMX, 8 lanes" on an A-series. Its author compared it on an A750 only, where the picture is that of build 5 to the byte. Build 4 is in this branch's commit
`f1844338`, the one before it in `b549d1d1`.

**On Linux** both are for Windows games that run with Proton. By its own messages `nvngx.dll` needs Intel's `igdext64.dll` in Direct3D 11 and 12, which only the Windows driver has. In a Vulkan game it goes by
`VK_KHR_cooperative_matrix`, which Mesa's driver for these cards has too. Nobody has told us yet how it runs there. A program built for Linux can't load a Windows dll.
