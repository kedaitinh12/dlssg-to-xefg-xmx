# NVIDIA's files, and changing the game's DLSS

NVIDIA's license doesn't let this mod hand on NVIDIA's dlls. `Get-files.bat` gets them from NVIDIA's own pages on GitHub and checks them, so that you don't have to look for them.

## Get-files.bat

Double-click it and choose:

1. **NVIDIA Streamline**: the newest release goes into the folder `streamline` beside `OptiScaler.ini`. OptiScaler needs these files for *DLSSG via Streamline*.
2. **NVIDIA DLSS**: `nvngx_dlss.dll` (super resolution) and `nvngx_dlssd.dll` (ray reconstruction) go beside the mod's dll.
3. **Intel XeFG**: `libxess_fg.dll`, if OptiScaler's folder has none.
4. All of them.
5. Deletes what it has downloaded.
6. **Intel Arc**: FSR 4, DLSS and ray reconstruction on the Arc's matrix units, see below. Not for other cards.

A file that you have put there yourself stays as it is.

If Windows warns about a file from the internet, choose *More info*, then *Run anyway*. The file is plain text: open it with Notepad to see what it does.

## A newer DLSS in any game: RTX cards

**Change the game's DLSS** under *NVIDIA DLSS: dll and presets*. Off until you turn it on, and the game has to be restarted once then.

- **Use the newer dll from the mod's folder**: loads the one from step 2 instead of the game's, if it is newer and signed by NVIDIA. The game's files stay as they are.
- **Preset**: the network. J, K, L or M for super resolution, D, E or F for ray reconstruction. *Game's* leaves it alone. What the NVIDIA app sets goes first.
  If a car or a figure that the camera follows leaves a ghost with ray reconstruction, try D or F: E keeps the most of it (Tequila's measurement on an RTX 4080).

The line below says which version runs and with which preset, or why not.

Games with an online anti-cheat may not allow a changed dll.

## FSR 4 and DLSS on Intel Arc

The folder `Intel-Arc` has an `nvngx.dll` for OptiScaler that runs FSR 4 and DLSS's networks on the matrix units of an Arc A or B card, or of a processor's graphics that has them (Arc 130T, 140T, 130V,
140V and newer). Run `Get-files.bat`, choice 6, restart the game, and choose `Arc` among the upscalers in OptiScaler's menu. It adds a tab of its own there. Guide 07 has ray reconstruction, which the
same choice puts there.

XeSS is made for an Arc: compare with it. This file isn't made by this mod's author, has no signature, so a virus scanner may ask about it, and hasn't been tried here on a card. Only in games without
anti-cheat.

## DLSS on a Radeon: d4r beside this mod

d4r, a mod by countervolts, runs NVIDIA's DLSS and ray reconstruction on an RX 7000 or 9000. Its plugin package works in the same OptiScaler as this mod: d4r makes the picture larger, and XeMFG makes the
frames. It isn't in this package, as its networks are made from NVIDIA's files on your own computer: https://github.com/countervolts/d4r

1. Take a current nightly build of OptiScaler. Older ones don't load d4r as a plugin.
2. Install the newest `d4r-<version>-windows-asi.zip` first: unpack it anywhere, run its `install.cmd`, and choose the game. It downloads about 1 GB from NVIDIA once. Say **no** to *DLSS Frame Generation*, or
   start it as `install.cmd -NoFrameGeneration`. Two mods can't make the frames.
3. Then `Setup.bat` of this package, **Install**.
4. In the game choose DLSS. In OptiScaler's menu the upscaler is *D4R*, and the FG Output *XeMFG XMX*.

Did you say yes to its frame generation before? Then `FGNvngxReplacement` is `D4R`, and **Check** of `Setup.bat` says so. Choose *XeMFG XMX* in OptiScaler's menu.

- Direct3D 12 games only. In Vulkan games on Windows d4r's DLSS still lacks something in OptiScaler.
- Both need time on the graphics card. If the frame rate falls, take d4r's network K, or a smaller one here (guide 02).
- d4r's log is `plugins\d4r\d4r_nvngx.log` in OptiScaler's folder. This mod's log has a line *d4r is in the game*.
- By d4r's author few people have played with the plugin yet. The two together haven't been tried on a card here: please tell how it went.

## Ray reconstruction on a Radeon: OtterRR beside this mod

OtterRR is a plugin for OptiScaler by another author. It runs NVIDIA's ray reconstruction on an RX 7000 or 9000, and nothing else, so the frames can come from this mod. It isn't in this package, and its
licence doesn't allow commercial use.

1. Put OptiScaler and this mod into the game as guide 00 says, and see that the frames work.
2. Then add OtterRR as its own readme says. Its file is `OtterRR.asi`.
3. In this mod's tab, under *Ray reconstruction*, leave all three ways off: *Open Image Denoise*, *FSR Ray Regeneration* and *OpenRR*. Only one is asked for a picture, and each takes video memory.
4. Turn ray reconstruction on in the game, and pick OtterRR in OptiScaler's list of upscalers for ray reconstruction. The FG Output stays *XeMFG XMX*.

- Both need time on the graphics card. By OtterRR's author a picture takes 4.87 ms in Cyberpunk 2077 at 4K Performance and 6.39 ms in Crimson Desert at 4K Balanced, on an RX 9070 XT. If the frame rate
  falls, take a smaller network for the frames (guide 02).
- This mod's log has a line *OtterRR is in the game*. Send both logs if something is wrong.
- d4r has ray reconstruction too. Take one of the two.
- The two together haven't been tried on a card here: please tell how it went.
