# XeMFG, the Full edition

Frame generation with Intel's XeFG for graphics cards of AMD, NVIDIA and Intel, with everything that its features can use. There are two folders. **Take one of them for a game, never both.**

| Your game | Take | Copy what is in it |
| --- | --- | --- |
| Games with OptiScaler | the folder `1-OptiScaler` | into the folder that has `OptiScaler.ini` |
| Games without OptiScaler, also those that have no upscaler at all | the folder `2-Standalone` | beside the game's `.exe` |

Then open `XeMFG-Guide\00-START-HERE.txt` in that folder. The other files there are about one feature each.

- `2-Standalone` needs an ASI loader in the game: https://github.com/ThirteenAG/Ultimate-ASI-Loader
  - For a 64-bit game: https://github.com/ThirteenAG/Ultimate-ASI-Loader/releases/download/x64-latest/dinput8-x64.zip
  - For a 32-bit game: https://github.com/ThirteenAG/Ultimate-ASI-Loader/releases/download/Win32-latest/dinput8-Win32.zip
- `1-OptiScaler` needs OptiScaler 0.10 or a nightly build: https://github.com/optiscaler/OptiScaler-nightly/releases/latest
- NVIDIA's dlls and Intel's `libxess_fg.dll` may not be in this package. Double-click `Get-files.bat` in the folder that you took: it gets them from NVIDIA's and Intel's own pages and puts them where
  they belong.

## What is only in this edition

- In `1-OptiScaler`: AMD's FSR Ray Regeneration and OpenRR, for ray reconstruction on a Radeon.
- In `2-Standalone`: FSR 4 for the RX 6000, RX 7000 and integrated graphics, OpenSR (DLSS's networks on a Radeon), and UnityUpscalerBridge for Unity games.

Each maker's license, and the source of what is under the GPL, is in `XeMFG-Guide\licenses` of the folder that has the files, and in `2-Standalone\UnityUpscalerBridge`.

Only for games without anti-cheat.
