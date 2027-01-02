# Files for Intel's Arc graphics

Two dlls that the packages of XeMFG have (`tools/package/others.tsv` and `docs/PACKAGES.md` on the main branch). They are here because they have no page of their own. They aren't this project's, their
source isn't here, and nothing in them is changed. The maintainer of this repository has their author's permission to hand them on. The license of XeMFG (GPL-3.0) isn't theirs.

| Archive | In it | Version | SHA-256 of the dll |
| --- | --- | --- | --- |
| `nvngx.7z` | `nvngx.dll`, FSR 4 and DLSS on the matrix units of Intel's Arc graphics, for OptiScaler | 4.0.2.2 | `b0bdc9b4914f6b56415ddb9886b26644e8b77cca7cd060664af6afa5ce5abfaa` |
| `nvngx_dlssd.7z` | `nvngx_dlssd.dll`, DLSS Ray Reconstruction on the same | 0.2.0 | `76d1da665747562496e1d14fbeae07d06cad78ce27a88c2238199e83e27c52e7` |

By their own messages both read NVIDIA's networks from NVIDIA's own dlls. Those aren't here. Neither file has a signature, so a virus scanner may ask about them. `nvngx.dll` has data of AMD's FSR 4 in it,
whose license is that of the [FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK).
