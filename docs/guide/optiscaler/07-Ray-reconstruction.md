# Ray reconstruction on every card

For games with DLSS Ray Reconstruction: Direct3D 12 with all three ways, Vulkan with OpenRR. It takes the noise out of ray tracing and makes the picture larger. Three ways, all experimental and off. None has run on a real card
in this mod yet. Two mods of other authors, d4r and OtterRR, can do it beside this one.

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
- **The game's picture before particles**: *Don't use it* if the whole picture stays noisy. *Auto* does that in Cyberpunk 2077, whose picture before particles is far too dark.
- **Reflections**: *Without their ray lengths* if reflections lag behind or are noisy. *Auto* does that in Cyberpunk 2077, which gives lengths that are all 0.
- **Diffuse light**: *Estimated ray lengths* for games with path tracing that give none. *As direct light* leaves the game's own out. Try them if this light stays noisy or is smeared.

The grey line under these three says what of the game's is used. What is known of Cyberpunk 2077 is from d4r's author, this mod hasn't run there yet.

If the tab says that AMD's FSR Ray Regeneration doesn't see what your RX 9000 can do: set `Fsr4GpuSupport=auto` in `OptiScaler.ini`.

## OpenRR: RX 9000, and RX 7000 as an experiment

NVIDIA's own ray reconstruction network, run on a Radeon by OpenRR.

1. OpenRR's files are in this package already.
2. It reads the network from NVIDIA's `nvngx_dlssd.dll` 310.7.128, 310.9.0, 310.9.1 or 310.9.16. The game has one; if it is another version, run `Get-files.bat` and choose NVIDIA's DLSS
   dlls.
3. The first start takes a while, as the network is made ready for your card.

- **OpenRR's kernels**: *New*, *Fast* or *Legacy*.
- **The game's mask for rain and sparks**: what the game marks is held on to for a shorter time.
- **The game's guide for skin**: try 1 or 2 if there is noise on glass and in reflections, as in Resident Evil Requiem.
- **Less slow flicker**: evens out light that wanders over walls in path traced games. Direct3D 12 only.

### In Vulkan games, and RTX Remix

New, and only run on a software renderer so far. OpenRR works on the game's own Vulkan device, and what it needs can only be asked for while the game makes that device:

1. `dlssg_to_xefg_loader.asi` has to be in OptiScaler's folder `plugins`, and `LoadAsiPlugins=true` in `OptiScaler.ini`. `Setup.bat` does both.
2. Use an OptiScaler from November 10, 2026 or later. An older one only offers ray reconstruction from plugins in Direct3D 12 games.
3. Turn OpenRR on, save, and restart the game. Turning it on while the game runs is too late for it.

OpenRR needs a queue of the graphics card for itself. The driver has only so many, and some games take them all. The game then runs as always, without OpenRR, and the tab says
*Not on this game's Vulkan device: the graphics card's driver has no queue left for OpenRR*. Nothing can be set against that.

The log has one of these lines:

- *OpenRR: the game's Vulkan device on ... has what it needs, and queue ... of family ... for itself*: it can run. *OpenRR: ready* comes once the game's ray reconstruction is on.
- *OpenRR: not on the game's Vulkan device: ...*: why not.
- Neither of them: the mod wasn't there when the game made its device. See step 1.

## Intel Arc

Open Image Denoise above runs on an Arc. The package also has an `nvngx_dlssd.dll` that runs NVIDIA's own network on the matrix units of an Arc A or B card, or of a processor's graphics that has them
(Arc 130T, 140T, 130V, 140V and newer). OptiScaler runs it, not this mod:

1. Double-click `Get-files.bat`, choice *Intel Arc*. It copies the folder `Intel-Arc` to `custom\Arc`, where OptiScaler looks, and gets NVIDIA's files that the networks are in.
2. Restart the game, turn its ray reconstruction on, and choose `Arc` in OptiScaler's menu as the upscaler for it.

Don't do this on other cards: OptiScaler takes what is in `custom` for ray reconstruction on every card that isn't NVIDIA's, and a Radeon can't run this one. It isn't made by this mod's author, has no
signature, so a virus scanner may ask about it, and hasn't been tried here on a card. NVIDIA's file has to be 310.9.1 (`dlssd-def.dll`), or 310.3.0 (`dlssd-abc.dll`) for the older networks.

## d4r: RX 9000 and RX 7000, a mod of its own

d4r runs NVIDIA's ray reconstruction on a Radeon too, and its frames can come from this mod. It isn't in this package. Guide 09 says how to put both into one game. Then pick *D4R* in OptiScaler's list of
upscalers for ray reconstruction, and leave the three ways above off: only one is asked for a picture, and each takes video memory.

## OtterRR: RX 9000 and RX 7000, a plugin of its own

The same for OtterRR, which does ray reconstruction and nothing else. It isn't in this package either. Guide 09 says how to put both into one game.

## If a picture looks wrong

The log has a line *the game gives ...* for each of them, with every texture that the game handed over and how it was taken. Send it with a picture of what is wrong.

Two more lines say what was done about a game that gives something else than it should:

- *the game draws 2272x1280, more than the 2258x1270 that there was room for*: it said less when it started. That is taken as it is. Before, ray reconstruction didn't run in such a game, Crimson Desert
  by another author's notes.
- *the camera is from what the game tells Streamline*: it didn't give its camera with the picture. *The game doesn't give its camera* means that there is none there either. FSR Ray Regeneration can't take
  the noise out then, and the other two do it less well when the view moves.

## If the game ends with one of them

FSR Ray Regeneration and OpenRR are left out at the next start if the game ended while one was new to it. The tab says so. Untick it and tick it again to let it try once more, and restart the
game. A newer file in the folder `rr` is tried by itself.
