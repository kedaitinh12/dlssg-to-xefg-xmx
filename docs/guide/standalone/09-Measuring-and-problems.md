# Measuring and problems

## Measure

- **Measurements** in the menu: a table on the screen with the times of the game, the graphics card and the frames, the delay, and how busy and hot the card is. **Into a file** writes them
  for every frame.
- **Record a test**: two minutes. Close the menu, stay in one place and look around slowly. `XeMFG-Test-<date>.zip` beside the ini then has the results, the settings and the logs, without
  your name. Nothing is sent by itself. **This is the best thing to send with a report.**
- **Test the latency**: moves the mouse twenty times and measures how long the view takes.

## Nothing happens

- Double-click `Setup.bat` beside the game and choose **Check**: it says which file is missing, or whether the ASI loader has the wrong number of bits.
- No `XeMFG-Standalone.log` beside the game's `.exe`: the ASI loader doesn't run. Give its dll another name (guide 00, step 1), or check 32 and 64 bits.
- The log says *anti-cheat* or *OptiScaler*: it stays off there.
- Only some frames a second: *No frames under* (guide 01), or the graphics card can't keep up (guide 02).
- "XeFG can't make the frames here": run `Get-files.bat`, choice *Intel XeFG*. Until then Frayxel makes them.

## The game crashes or the picture is wrong

1. Turn off *The game's own depth and motion* (`SceneData=0`) and super resolution (`SuperResolution=0`).
2. Take other overlays out (RTSS, Steam, Discord, ReShade), and put them back one at a time.
3. Set **Made by** to *Frayxel*. If that helps, try another network path in the mod's second tab.
4. `Enabled=0` in the ini turns everything off.

## What to send

The game, 32 or 64-bit, its API, your card and driver, and the file of *Record a test*, or `XeMFG-Standalone.log` and `custom\XeMFG XMX\dlssg\dlssg_to_xefg_intel_is_better.log`. If the game went
down and you started it again, `XeMFG-Standalone.previous.log` is the one to send.

**Make a report to send** under *Diagnostics* in the mod's own tab puts the logs of both, the ini, the mod's newest crash dumps, your card and driver and the files' checksums into one zip, without your name
and the computer's. The line below the button says where it is. A crash dump has pieces of the game's memory, in which something else of yours can be.

If the whole screen froze or went black, start the game once more before you send the log: it then has what Windows wrote of the graphics driver in the last 30 minutes, in the lines with *Windows' log*.
The names of your computer and account aren't in them.
