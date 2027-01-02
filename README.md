# Files for Intel's Arc graphics

Two dlls that the packages of XeMFG have (`tools/package/others.tsv` and `docs/PACKAGES.md` on the main branch). They are here because they have no page of their own. They aren't this project's, their
source isn't here, and nothing in them is changed. The maintainer of this repository has their author's permission to hand them on. The license of XeMFG (GPL-3.0) isn't theirs.

| Archive | In it | Version | SHA-256 of the dll |
| --- | --- | --- | --- |
| `nvngx.7z` | `nvngx.dll`, FSR 4 and DLSS on the matrix units of Intel's Arc graphics, for OptiScaler | 4.0.2.2, test build 4 of 2027-01-02 | `c24bad743d6061ee58002cc9638e01866737f5d86bc52b74c084c311f2e4570f` |
| `nvngx_dlssd.7z` | `nvngx_dlssd.dll`, DLSS Ray Reconstruction on the same | 0.2.0 | `76d1da665747562496e1d14fbeae07d06cad78ce27a88c2238199e83e27c52e7` |

By their own messages both read NVIDIA's networks from NVIDIA's own dlls. Those aren't here. Neither file has a signature, so a virus scanner may ask about them. `nvngx.dll` has data of AMD's FSR 4 in it,
whose license is that of the [FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK).

Test build 4, by the `BUILD.txt` in the archive: a Direct3D 11 game no longer ends two seconds after another network or upscaler was chosen, no white picture on a B580 in Direct3D 11, DLSS-KX took 2.77 ms in
place of 4 on a B580, and errors are in `OptiScaler.log`. Its author compared it on an A750 only. The file before it is in this branch's commit `b549d1d1`.
