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
| Ray reconstruction of the mod | yes | not yet |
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

## Linux (Wine, Proton)

- Direct3D 12 games with vkd3d-proton 3.2 or later: if one crashes, start it with `VKD3D_CONFIG=no_descriptor_heap %command%`. If that doesn't help, with
  `XEFG_VKD3D_INTEROP=0 %command%`. Please send the log of both.
- FSR Ray Regeneration, OpenRR and ACO's kernels are for AMD's Windows driver.
- A game that is made for Linux has an edition of its own, `XeMFG-Linux`. It can't load a Windows dll, so nothing of this package goes into it.

### FSR 4 and DLSS on an Arc under Proton

New, and nobody has told us yet how it runs. The `nvngx.dll` in the folder `Intel-Arc` (test build 6) is for **Vulkan** games here: there it asks for `VK_KHR_cooperative_matrix`, which Mesa's driver has for the
Arc A and B cards. In Direct3D 11 and 12 games it needs a part of Intel's Windows driver, so leave it out of those: by its own messages it stops there, and the picture can turn magenta.

`Get-files.bat` doesn't run on Linux. In a terminal, in the folder where `Intel-Arc` is:

```
mkdir -p custom/Arc/dlss
cp Intel-Arc/dlss/nvngx.dll custom/Arc/dlss/
curl -Lo custom/Arc/dlss/nvngx_dlss.dll https://raw.githubusercontent.com/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689/lib/Windows_x86_64/rel/nvngx_dlss.dll
sha256sum custom/Arc/dlss/nvngx_dlss.dll
```

The last line has to say `d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e`. That file is NVIDIA's, and by downloading it you accept NVIDIA's license. Restart the game and choose `Arc` among
the upscalers in OptiScaler's menu. `OptiScaler.log` then has a line with `[XMX NGX] Vulkan:`: "XMX, 16 lanes" on a B-series card, "XMX, 8 lanes" on an A-series. Please send the log if it says anything else.
To undo it, delete `custom/Arc`.
