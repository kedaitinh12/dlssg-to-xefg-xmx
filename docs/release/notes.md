# XeMFG Test 18

Frame generation with Intel's XeFG, up to 6x, for graphics cards of AMD, NVIDIA and Intel.

## Which one?

| Download | For |
| --- | --- |
| **OptiScaler** | games that you play with OptiScaler. With FSR Ray Regeneration and OpenRR for ray reconstruction. About 90 MB |
| **Standalone** | games without OptiScaler. With XeSS, FSR, FSR 4 for RX 6000/7000, OpenSR, Odd DLSS and UnityUpscalerBridge for super resolution. Needs an ASI loader, for example [Ultimate ASI Loader](https://github.com/ThirteenAG/Ultimate-ASI-Loader). About 420 MB, most of it FSR 4 for four kinds of cards |

Take one of them for a game, never both.

Unzip it, double-click `Setup.bat` and choose **Install**: it puts the mod into the game and says what is missing. `XeMFG-Guide\00-START-HERE.txt` has the steps in full. There is a guide for each feature beside it.

**Double-click `Get-files.bat`** in the folder that Setup names for what may not be included: NVIDIA Streamline (into the folder `streamline`), NVIDIA's DLSS dlls and Intel's `libxess_fg.dll`. It takes them from NVIDIA's and
Intel's own pages.

Single-player games only: anti-cheat software can take a changed dll for tampering.

## New since test 17

- **Standalone**: frame generation without OptiScaler, for Direct3D 9 to 12, OpenGL and Vulkan, 32 and 64-bit. With super resolution for games that have none, from outside the game if you like, and with the frames on a
  second graphics card as an experiment.
- **DP4A Performance**: a new, faster network path for cards without matrix cores. On RX 7000 and 9000, WMMA runs in Direct3D 12 directly.
- **Faster shaders that prove themselves**: several kinds take turns in the first seconds, and each network keeps its fastest on your card. They are compared with the usual ones first.
- **Cleaner UI**: the game's interface is separated from the scene, also where the game gives no picture without it. Crosshairs, scopes and markers stay whole.
- **Sharper motion, Cleaner trails, Sharper edge, Shadows that stand still**, and frames along the camera's turn.
- **Frame Warp**: each frame is turned to where the mouse points right before it is shown.
- **OptiScaler's FG Output = XeFG**: the mod works inside of Intel's swap chain, with its own pacing and low latency.
- **Ray reconstruction on other cards** (Open Image Denoise, FSR Ray Regeneration, OpenRR), **light and reflections** for games without ray tracing, **NVIDIA DLSS** presets, **RTX Remix**: experimental, off at first.
- **Default Settings, Max Performance, Quality and Undo** in the menu, and "Measure features" for your own card.
- **Fixed**: crashes when a game ends, with ReShade and other overlays, and with vkd3d-proton 3.2, and more. After a crash only the shader that it happened in is left out.

The whole list is in `Changelog.txt`.

## Please note

Most of this was tested with Windows' and Mesa's software renderers and made-up games, and only parts of it on graphics cards. Ray reconstruction, light and reflections, RTX Remix's frames, ACO's kernels and the second graphics
card haven't run on a card or in a real game yet. If something doesn't work, set **Network path** to *Fallback (DP4a)* or press **Default Settings**, and send the log with the name of your card and the game.

If you had put `amd_*.dll` beside the mod's dll in `custom\XeMFG XMX\dlssg`, delete them: OptiScaler could load them in place of the mod. They belong into the folder `rr` there, where the package has them.
