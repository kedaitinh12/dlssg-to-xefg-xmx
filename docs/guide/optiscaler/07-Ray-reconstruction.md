# Ray reconstruction on every card

For Direct3D 12 games with DLSS Ray Reconstruction. It takes the noise out of ray tracing and makes the picture larger. Three ways, all experimental and off. None has run on a real card
in this mod yet.

They need an OptiScaler that takes ray reconstruction from plugins (plugin API 3, the nightly builds). The steps are the same for all:

1. Turn the way on in the mod's tab under *Ray reconstruction*, save, and restart the game.
2. Pick it in OptiScaler's list of upscalers for ray reconstruction.
3. Turn ray reconstruction on in the game. Until the driver is ready with the shaders, the picture is only made larger, and the tab says so.

## Open Image Denoise: any newer card

A GTX 10, RX 5000, Arc or newer. Everything is in this package. Needs 0.3 GB of video memory at 1080p, 0.6 at 1440p and 1.3 at 4K. The tab has the time that a picture takes.

## FSR Ray Regeneration: RX 9000

AMD's denoiser, and FSR for the size.

<!-- slim -->
It needs AMD's `amd_fidelityfx_denoiser_dx12.dll` and `amd_fidelityfx_upscaler_dx12.dll`. The Full edition of this mod has them. Else take them from AMD's page,
https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK, folder `Kits/FidelityFX/signedbin`, and put them into a new folder `custom\XeMFG XMX\dlssg\rr`.

Not beside the mod's dll itself: OptiScaler loads the first dll that it finds there, and AMD's names come first in the alphabet.
<!-- /slim -->
<!-- full -->
AMD's two files are in this package already.
<!-- /full -->

- **The denoiser's stability**: lower is sharper and follows changing light faster, higher flickers less. 50 at first.
- **Detail that isn't denoised**: keeps hair, foliage and ripples, and some of the noise.
- **Rain and sparks that aren't denoised**: only where the game marks them.

## OpenRR: RX 9000, and RX 7000 as an experiment

NVIDIA's own ray reconstruction network, run on a Radeon by OpenRR.

<!-- slim -->
1. From https://github.com/OpenNeuralRendering/OpenRR/releases put `OpenNrRrRuntime.dll` and the folder `opennr-rr` into the same
   folder `rr`. The Full edition has them.
<!-- /slim -->
<!-- full -->
1. OpenRR's files are in this package already.
<!-- /full -->
2. It reads the network from NVIDIA's `nvngx_dlssd.dll` 310.7.128, 310.9.0, 310.9.1 or 310.9.16. The game has one; if it is another version, run `Get-files.bat` and choose NVIDIA's DLSS
   dlls.
3. The first start takes a while, as the network is made ready for your card.

- **OpenRR's kernels**: *New*, *Fast* or *Legacy*.
- **The game's mask for rain and sparks**: what the game marks is held on to for a shorter time.
- **The game's guide for skin**: try 1 or 2 if there is noise on glass and in reflections, as in Resident Evil Requiem.
- **Less slow flicker**: evens out light that wanders over walls in path traced games.
