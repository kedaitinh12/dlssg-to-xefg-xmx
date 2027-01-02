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
