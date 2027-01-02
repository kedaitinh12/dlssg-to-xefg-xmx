# XeMFG XMX for OptiScaler: start here

XeMFG takes the place of DLSS Frame Generation and makes the frames with Intel's XeSS Frame Generation (XeFG), up to 6x, on graphics cards of AMD, NVIDIA and
Intel. This edition is a plugin for OptiScaler. For games without OptiScaler there is the Standalone edition.

Use it in single-player games. Anti-cheat software can take any changed dll for tampering.

## What you need

- OptiScaler 0.10 or a nightly build of 2026-11-04 or later: https://github.com/optiscaler/OptiScaler
  (nightly builds: https://github.com/optiscaler/OptiScaler-nightly/releases/latest)
- `libxess_fg.dll` 1.3.1 or 1.3.4 from Intel. OptiScaler's package has it. If yours lacks it, `Get-files.bat` gets it from Intel.
- A graphics card with Direct3D 12 and a current driver.

## Install

1. Install OptiScaler into the game and start the game once, so that its menu opens with **Insert**. Then close the game.
2. Unpack the whole zip beside `OptiScaler.ini`, or anywhere else. Double-click `Setup.bat` in it and choose **Install**. If it asks for the game, drag the folder with `OptiScaler.ini` into its
   window. It puts the mod where your OptiScaler looks for it, sets what has to be set in `OptiScaler.ini`, and says what is still missing. With an RX 9000 you can choose the second install
   instead: guide 05 says for which games.
3. Double-click `Get-files.bat`, in the folder that Setup named, and choose what you want. It downloads from NVIDIA's and Intel's own pages and checks every file:
   - NVIDIA Streamline, into the folder `streamline`: for games with DLSS Frame Generation by Streamline.
   - NVIDIA's DLSS dlls, for guide 09.
   - Intel's `libxess_fg.dll`, if it is missing.
   - On an Intel Arc: FSR 4, DLSS and ray reconstruction on its matrix units, for guides 07 and 09.

   On Linux it is `bash Get-files.sh`, in a terminal in that folder, with the same choices. `Setup.bat` is for Windows: there you copy `custom` and `plugins` into the folder in which your OptiScaler looks
   (`OptiScaler`, beside the game's `.exe`) and set the lines below by hand.
4. Start the game and press **Insert**.

`Setup.bat` changes only these lines of `OptiScaler.ini`, and keeps the file as it was in `OptiScaler.ini.before-XeMFG`:

- `LoadAsiPlugins=true`: Vulkan games and OptiScaler's output `XeFG` need it.
- `FGNvngxReplacement`, `FGInput`, `FGOutput` and `Enabled` in `[FrameGen]`, only where you haven't chosen anything: for a game with DLSS Frame Generation the first line of the table below, for another
  one the second.

Its **Check** says what is missing at any time, and **Undo** takes everything out again. What you changed yourself after it stays.

**By hand:** newer versions of OptiScaler keep their files in a folder `OptiScaler` beside `OptiScaler.ini`. If yours has one, everything from this zip goes in there, otherwise beside
`OptiScaler.ini`. The mod is then in `custom\XeMFG XMX\dlssg` of that folder, and so are all the paths in these guides. Set `LoadAsiPlugins=true` in the section `[Plugins]` yourself. Don't rename the
mod's files, and don't put other dlls beside them that you weren't told to.

## Choose the frame generation in OptiScaler's menu

| Your game | FG Input | FG Output |
| --- | --- | --- |
| Games with DLSS Frame Generation | `DLSSG via NVNGX`, or `DLSSG via Streamline` if that one isn't there | `XeMFG XMX` |
| Games without frame generation, but with an upscaler | `OptiFG` | `DLSSG`, and `XeMFG XMX` as the replacement |
| RX 9000, Direct3D 12 games with DLSS Frame Generation | `DLSSG via Streamline` | `Flip Meter`, and `XeMFG XMX` as the replacement. AMD's driver times the frames: guide 05 |
| Any of them, by XeFG's own swap chain | as above | `XeFG`. The mod then works inside of Intel's swap chain, and guide 05 and 06 count |

Press **Save Settings** and restart the game. Turn frame generation on in the game if it has the option.

## Is it running?

- OptiScaler says *Current DLSSG state: ON* with the number of frames that you chose.
- `Setup.bat`, **Check**, says that nothing is missing.
- **Language** under *Settings* in the mod's tab: English or Vietnamese (Tiếng Việt). OptiScaler's font lacks some Vietnamese letters, so they are shown with fewer marks. For all of them
  set `TTFFontPath=C:\Windows\Fonts\segoeui.ttf` under `[Menu]` in `OptiScaler.ini`. How to add a language: `README.txt` in `custom\XeMFG XMX\dlssg\languages`.
- The mod's own tab under **PLUGINS** says which network path runs, and every setting has a line beside it that says what it does right now.
- `custom\XeMFG XMX\dlssg\dlssg_to_xefg_intel_is_better.log` has a line *Creating XeFG context* with the size and the model.

## First settings

1. Press **Default Settings** at the end of the mod's tab, then **Save Settings**, and restart the game.
2. Limit the frame rate to one that the game always reaches: a card that is always full lets pictures wait, and the mouse feels slow.
3. Want more speed or a better picture? **Max Performance** and **Quality** are beside it. **Undo** takes the last button back.

## The other guides

Each is about one part of the mod: 01 network paths, 02 speed, 03 the game's interface, 04 picture quality, 05 pacing and latency, 06 Frame Warp, 07 ray
reconstruction, 08 light and reflections, 09 NVIDIA DLSS, 10 Vulkan, RTX Remix and Linux, 11 measuring and problems.

What is new since test 17 is in `Changelog.txt`. Most of it was tested with Windows' and Mesa's software renderers in made-up games, not on a graphics card. Where a guide says
*not tried on a card*, yours may be the first: please tell how it went.
