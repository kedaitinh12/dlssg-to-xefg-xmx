# Vulkan games, RTX Remix and Linux

## Vulkan games

XeFG has no Vulkan of its own. The mod runs it on the game's Vulkan device, and it has to be there before the game makes that device:

1. Keep `plugins\dlssg_to_xefg_loader.asi` in OptiScaler's folder `plugins`, and set `LoadAsiPlugins=true` in `OptiScaler.ini`.
2. Start the game and turn frame generation on. The **Vulkan** block of the mod's tab says *Ready* or *Active*.
3. If it says *Unavailable*, the reason is beside it. "The game created its VkDevice before" means that the loader didn't run: check step 1.

Settings for Vulkan games:

- **Vulkan hooks**: off leaves the game's Vulkan device alone.
- **Vulkan warp options on any GPU**: lets the faster warp, *Warp colors in composition* and *Cleaner UI* run on Windows and on all cards. Experimental.
- **Game's ray queries 32 lanes wide (AMD)**: can speed up ray tracing on Radeon cards. Compare the frame rate.

### What works in them

| | Direct3D 12 | Vulkan |
|---|---|---|
| Frames 2x to 6x, all network paths | yes | yes |
| Sharper motion, Cleaner UI, HUD protection, frames along the camera's turn | yes | yes |
| GhostBuster with MV edge fix | yes | yes |
| Cuts told by the picture, HUD panels that slide, HUD by the frame's alpha, lens distortion | yes | yes, new |
| Find the picture without HUD | yes | yes, where the game draws its HUD in a pass of its own |
| Light and reflections | yes | yes, new |
| Record 8 frames | yes | yes, new |
| Make a report to send | yes, new | yes, new |
| FG overlap, DRED | yes | no: Direct3D 12's own queues and reports |
| Ray reconstruction of the mod | yes | OpenRR, new: where the game leaves a queue for it (guide 07) |
| ACO's kernels (RX 7000/9000) | yes | yes, new: on Windows with AMD's own driver, from the next start of the game |
| Network in one chain, constant warp weights | yes | no: they are made of Direct3D 12 drivers' own code |
| Skip unneeded waits | yes, with DP4A and WMMA | yes |
| Anti-Lag 2 by the mod | not needed | yes |

What is new there was tested with a software renderer and a made-up game, not on a graphics card yet.

## RTX Remix (Portal with RTX, Half-Life 2 RTX)

Two settings, both off, both count from the next start of the game:

- **Game's ray queries 32 lanes wide**: on a Radeon, Remix then traces rays for only a part of the pixels, as on RTX cards. The author of the idea measured 48 instead of 39 frames per
  second in Portal with RTX (RX 9070 XT, 4K). The mod makes no frames then.
- **Frames in games with RTX Remix**: new in test 18. The mod gets ready for Remix as for a Vulkan game, for the frame generation that Remix asks for. Tested with a made-up game only. If
  the game doesn't start any more, set `RemixFrames=false` in the mod's section of `OptiScaler.ini`.

Remix itself can trace the rays of its three large steps in different ways, and what it picks by itself isn't always the fastest on a Radeon. Another author tried them on an RX 9070 XT: with the lines
below it was 29.6 to 30 frames per second, and 28.4 to 28.7 with Remix's own choice. They go into the file `rtx.conf` beside the game's exe, and have nothing to do with this mod:

```
rtx.raytraceModePreset = 0
rtx.renderPassGBufferRaytraceMode = 2
rtx.renderPassIntegrateDirectRaytraceMode = 1
rtx.renderPassIntegrateIndirectRaytraceMode = 2
```

The first one turns Remix's own choice off. 0 traces with ray queries in a compute shader, 1 with ray queries in a ray generation shader, 2 with TraceRay. Keep a copy of the file, and compare in your game: on
another card, or together with *Game's ray queries 32 lanes wide*, it can be the other way round. Nobody has measured the two together.

## Linux (Wine, Proton)

- Direct3D 12 games with vkd3d-proton 3.2 or later: if one crashes, start it with `VKD3D_CONFIG=no_descriptor_heap %command%`. If that doesn't help, with
  `XEFG_VKD3D_INTEROP=0 %command%`. Please send the log of both.
- FSR Ray Regeneration, OpenRR and ACO's kernels are for AMD's Windows driver.
