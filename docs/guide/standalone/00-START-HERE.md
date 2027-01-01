# XeMFG Standalone: start here

Frame generation for games that have none, without OptiScaler. It takes the finished picture where the game shows it, and puts new ones between two of them, up to 6x. It works for
Direct3D 9 to 12, OpenGL and Vulkan, in 32 and 64-bit games. Don't use it together with OptiScaler in the same game.

**Only for games without anti-cheat.** It turns itself off where it finds one. It has been tested with small test programs and a software renderer, not yet with many real games and
cards: tell how it went.

## What you need

- Windows 10 2004 or later and a graphics card with Direct3D 12.
- **An ASI loader**, which loads `.asi` files into a game. Ultimate ASI Loader by ThirteenAG:
  - Page: https://github.com/ThirteenAG/Ultimate-ASI-Loader
  - For a 64-bit game: https://github.com/ThirteenAG/Ultimate-ASI-Loader/releases/download/x64-latest/dinput8-x64.zip
  - For a 32-bit game: https://github.com/ThirteenAG/Ultimate-ASI-Loader/releases/download/Win32-latest/dinput8-Win32.zip
- Intel's `libxess_fg.dll`. `Get-files.bat` gets it. Without it another generator, Frayxel, makes the frames.

32 or 64 bits? Start the game, open the Task Manager, *Details*, right click on a column's head, *Select columns*, *Platform*.

## Install

Everything goes beside the game's `.exe`. In Unreal games that is the one in `<Game>\Binaries\Win64`.

1. **The ASI loader**: unzip it and put its `dinput8.dll` beside the game's `.exe`. If the game doesn't load that one, rename it to `version.dll`, `winmm.dll`, `winhttp.dll` or
   `dxgi.dll` and try again.
2. **From this package**:
   - 64-bit game: `XeMFG-Standalone64.asi`
   - 32-bit game: `XeMFG-Standalone32.asi`
   - for both: `XeMFG-Host.exe`, `XeMFG-Standalone.ini`, `Get-files.bat`, and the folders `custom` and `XeMFG-SR`
3. Double-click `Get-files.bat` there and choose **Intel XeFG**. On an RTX card you can take **NVIDIA DLSS** as well, for guide 03.
4. Set the game to **borderless** or **windowed**, and start it.

Can't a dll go beside the game? Guide 07 has a way from outside.

## Use

- **End** turns the frames on and off. **Insert** opens the menu. Both can be changed in `XeMFG-Standalone.ini` (`ToggleKey`, `MenuKey`).
- Start with **Default Settings** at the top of the menu's own tab. **Max Performance** and **Quality** are beside it, **Undo** takes the last one back.
- Settings are kept when the menu is closed. The ini file explains every one.

If a game doesn't get to its first picture, the next start goes without the standalone. To remove it, delete the files again.

## The other guides

01 the frames, 02 pacing and latency, 03 super resolution, 04 the game's interface, 05 Frame Warp, 06 light and reflections, 07 from outside the game, 08 two graphics cards, 09 measuring and
problems. `Reference.txt` has every setting in full, and `Changelog.txt` what is new.
