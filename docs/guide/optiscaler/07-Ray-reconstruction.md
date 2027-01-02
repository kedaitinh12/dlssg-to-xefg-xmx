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

AMD's two files are in this package already, in `custom\XeMFG XMX\dlssg\rr`. Newer ones go there as well, never beside the mod's dll itself: OptiScaler loads the first dll that it finds
there, and AMD's names come first in the alphabet.

- **The denoiser's stability**: lower is sharper and follows changing light faster, higher flickers less. 50 at first.
- **Detail that isn't denoised**: keeps hair, foliage and ripples, and some of the noise.
- **Rain and sparks that aren't denoised**: only where the game marks them.

## OpenRR: RX 9000, and RX 7000 as an experiment

NVIDIA's own ray reconstruction network, run on a Radeon by OpenRR.

1. OpenRR's files are in this package already.
2. It reads the network from NVIDIA's `nvngx_dlssd.dll` 310.7.128, 310.9.0, 310.9.1 or 310.9.16. The game has one; if it is another version, run `Get-files.bat` and choose NVIDIA's DLSS
   dlls.
3. The first start takes a while, as the network is made ready for your card.

- **OpenRR's kernels**: *New*, *Fast* or *Legacy*.
- **The game's mask for rain and sparks**: what the game marks is held on to for a shorter time.
- **The game's guide for skin**: try 1 or 2 if there is noise on glass and in reflections, as in Resident Evil Requiem.
- **Less slow flicker**: evens out light that wanders over walls in path traced games.

## Intel Arc

Open Image Denoise above runs on an Arc. The package also has an `nvngx_dlssd.dll` that runs NVIDIA's own network on the matrix units of an Arc A or B card, or of a processor's graphics that has them
(Arc 130T, 140T, 130V, 140V and newer). OptiScaler runs it, not this mod:

1. Double-click `Get-files.bat`, choice *Intel Arc*. It copies the folder `Intel-Arc` to `custom\Arc`, where OptiScaler looks, and gets NVIDIA's files that the networks are in.
2. Restart the game, turn its ray reconstruction on, and choose `Arc` in OptiScaler's menu as the upscaler for it.

Don't do this on other cards: OptiScaler takes what is in `custom` for ray reconstruction on every card that isn't NVIDIA's, and a Radeon can't run this one. It isn't made by this mod's author, has no
signature, so a virus scanner may ask about it, and hasn't been tried here on a card. NVIDIA's file has to be 310.9.1 (`dlssd-def.dll`), or 310.3.0 (`dlssd-abc.dll`) for the older networks.

## If a picture looks wrong

The log has a line *the game gives ...* for each of them, with every texture that the game handed over and how it was taken. Send it with a picture of what is wrong.

## If the game ends with one of them

FSR Ray Regeneration and OpenRR are left out at the next start if the game ended while one was new to it. The tab says so. Untick it and tick it again to let it try once more, and restart the
game. A newer file in the folder `rr` is tried by itself.
