# Super resolution in games that have none

The game draws fewer pixels, and an upscaler makes the full picture from it and the ones before. Direct3D 11 and 12, for games without an upscaler of their own. Experimental: few games
have been tried.

1. In the menu: **Super resolution**, and choose one.
2. **The game draws**: *Quality* is a good start. Unity, Unreal and some other engines are asked for the smaller size by themselves. With others it only smooths the edges.
3. Restart the game. The menu's line says what runs, and from which size to which.

| Choose | For | Files in `XeMFG-SR` |
| --- | --- | --- |
| DittoSR | every card, 32-bit games too | none |
| XeSS | every newer card, best on Arc | `libxess.dll`, and `libxess_dx11.dll` for Unity games on Arc. In this package |
| FSR | every newer card. FSR 4 on an RX 9000, FSR 3.1 on the others | AMD's two dlls. In this package |
| DLSS | RTX cards | `nvngx_dlss.dll`. `Get-files.bat`, choice *NVIDIA DLSS* |

NVIDIA's license doesn't let this mod hand on its dll, so `Get-files.bat` gets it from NVIDIA's own page and checks it.

If the game ends while an upscaler is new to it, the next start leaves that one out and takes the one that worked last, or DittoSR. The menu's line says so. To try it once more, pick another
one in the menu and then it again. A newer dll in `XeMFG-SR` is tried by itself. What has been tried is in `XeMFG-SR\XeMFG-tried.txt`.

## FSR 4 on an RX 6000, RX 7000 and integrated graphics

This package has fsr4-shader-performance-overrides (folder `XeMFG-SR\fsr4`), AMD's FSR 4.1.2 with faster shaders, for all four kinds of cards. The mod takes the one for yours. Choose FSR, and
then **FSR's shaders**:

- *Exact*: AMD's own picture in less time. By its author 3.14 instead of 4.83 ms (RX 7800 XT, 4K).
- *Lossy*: faster again and a little softer.

On an RX 9000 leave it at *AMD's*. An RX 5000 or older only gets a black picture from it. These are changed files of AMD's: never in a game with anti-cheat.

## FSR 4 and DLSS on Intel Arc

XeSS is made for an Arc: try it first. The package also has an `nvngx.dll` (`XeMFG-SR\arc`) that runs FSR 4 and DLSS's networks on the Arc's matrix units. It is for the Arc A and B cards and for the
graphics of processors that have these units (Arc 130T, 140T, 130V, 140V and newer). The mod takes it on those only. An *Arc Graphics* of a Core Ultra 100 has none.

- FSR 4: choose FSR, and **FSR's shaders** *Exact*. If it doesn't run, the package's own FSR 4 does it.
- DLSS: double-click `Get-files.bat`, choice *Intel Arc*, and choose DLSS. It reads the networks from NVIDIA's `nvngx_dlss.dll`, which has to be beside it in `XeMFG-SR\arc`.

On Linux (Proton) the mod leaves this file out and takes the package's own FSR 4: it needs a part of Intel's driver for Windows.

It isn't made by this mod's author and hasn't been tried with this mod on a card yet. It has no signature, so a virus scanner may ask about it. Only in games without anti-cheat.

## DLSS on a Radeon

OpenSR is in this package (`XeMFG-SR\OpenSrRuntime.dll`). It runs NVIDIA's network on an RX 9000, and as an experiment on an RX 7000 and RX 6000. It reads the network from
`nvngx_dlss.dll`, so run `Get-files.bat` first. Then choose DLSS, and **DLSS preset** K, L or M: K is the fastest, and the only one for an RX 6000. The first start takes a while.

**d4r** is another way, by countervolts (https://github.com/countervolts/d4r), and isn't in this package. It is made for OptiScaler, and hasn't been tried here. To try it, take its full release for Windows:

1. Unpack it into an empty folder, and run its `install.cmd` there. It gets NVIDIA's files, about 1 GB, and makes its networks from them on your computer.
2. Copy its **whole** folder `d4r` into `XeMFG-SR`, so that there is `XeMFG-SR\d4r\nvngx.dll`, with `nvngx_dlss.dll`, `gx` and `engine` beside it. Its `nvngx.dll` alone isn't enough any more. Leave its
   `dxgi.dll` and its folder `OptiScaler` out.
3. Take `OpenSrRuntime.dll` out of `XeMFG-SR` for the test: it is asked first. Then choose DLSS.

## Unity games

`UnityUpscalerBridge` (its own folder in this package) finds the place in a Unity game where an upscaler belongs. Put its `.asi` and `.ini` beside `XeMFG-Standalone64.asi`, choose an upscaler
here, and pick TAA in the game's settings. Games: https://github.com/cdozdil/UnityUpscalerBridge/blob/master/COMPATIBILITY.md

## More settings

- **Sharpen what it makes** (`SrSharpness`).
- **Less of a trail behind what moves fast** (`SrTrails`), **Fewer blinking dots** (`SrSteady`).
- **Sharper textures** (`SharperTextures`): the game takes its textures as for the full size, on decals, leaves and glass too.
- **In place of the game's own anti-aliasing (TAA)** (`GameTaa=0`): leave the game's on in its settings, the mod takes its place.
- `SrClean` (on, ini only): pixels that are no number don't make black squares any more.

## Quicker DLSS on an RTX 50 or 40

Odd DLSS is in this package. Run `Get-files.bat` for NVIDIA's DLSS, choose DLSS, and **DLSS preset** *A* (network K), *N* or *O* (network M). By its author they are 1.2 to 1.5 times as fast
as NVIDIA's own on an RTX 5060 for laptops. Not tried here on a card. For an RTX 20 or 30 `Reference.txt` names another one.
