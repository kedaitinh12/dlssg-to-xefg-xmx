# Measuring, recording and problems

## What does a setting bring on my card?

**Measure features (about 1 minute)** under *Diagnostics*:

1. Turn off V-Sync and every frame limit.
2. Press the button, close the menu and stand still for a minute. The mod turns each setting off and on by itself.
3. **Copy the results** puts one line on the clipboard, with your card, the driver, the size and each setting's effect. Paste it into your report.

A result that says *not_sure* had two sides with different clocks. Measure again.

## It isn't there, or does nothing

Double-click `Setup.bat` and choose **Check**. It looks at the files and at `OptiScaler.ini`, changes nothing, and says what is missing and how to get it.

## The game crashes, freezes or looks wrong

1. Set **Network path** to *Fallback (DP4a)*. If that helps, the other path is the problem: say which one.
2. Press **Default Settings**, save, restart.
3. Take other overlays and mods out (RTSS, ReShade, Steam's overlay) and put them back one at a time.
4. After a crash the mod leaves out what it crashed in at the next start, and the tab names it.
5. If the game closes at once when frame generation starts and no log says why, start it with the environment variable `XEFG_STACK_ROOM=1`: all of the mod's start then
   runs on threads with a large stack of their own. By itself it does that only where the game's thread has too little left, and the log says so (*Room on the stack*).

Known beside OptiScaler, and not by this mod:

- The game closes while it starts with Steam's overlay and REFramework: `DisableOverlays=true` in `OptiScaler.ini`.
- The game closes with OptiScaler's menu when DLSSTweaks is there as `xinput9_1_0.dll`: take that one out.
- Stutter with Reflex: turn *Use Game's Reflex Markers* in OptiScaler off and on again.
- DLSS Frame Generation falls back: try *Force enable* in the force state below OptiScaler's low latency box.

## What to send

- **Make a report to send** under *Diagnostics* makes one zip, `XeMFG-Report-<date>.zip`, beside the log in `custom\XeMFG XMX\dlssg`. The line below the button says where it is, and **Copy where it is**
  copies that. After a crash or a freeze start the game once more and press it then: the log of the start before is in it. It has the mod's logs, `OptiScaler.ini`, OptiScaler's log (with
  `LogToFile=true` below `[Log]` in the ini), the newest crash dumps of the mod, your card and driver, and the version and checksum of the mod's files and of what is loaded in the game.
  - Your name and the computer's are taken out of all of it. A crash dump has pieces of the game's memory. Your name is written over in it, but something else of yours, as the name of an
    account, can still be in there: take the folder `dumps` out of the zip if you don't want to send that.
  - OptiScaler's own dumps (`CreateDumps`) and what *Record 8 frames* wrote stay out. Its `report.txt` names them.
- Without the menu, the log itself: `custom\XeMFG XMX\dlssg\dlssg_to_xefg_intel_is_better.log`. Its first lines say which build it is.
- The game, its API, your card and driver, the multiplier and the network path.
- For a game that stops for a moment: turn on **Log every thread when the game freezes** first. The log then says what each part of the game was waiting for.
- For a crash: **Crash minidump**, and in Direct3D 12 **Force DRED crash diagnostics**.
- If the whole screen froze or went black: start the game once more before you send the log. It then has what Windows wrote of the graphics driver in the last 30 minutes, in the lines with
  *Windows' log*. The names of your computer and account aren't in them.

## A frame looks wrong

- **Split-screen compare**: with and without the mod's own steps, side by side.
- **Debug lines**: a line at the screen's edge for each generated frame.
- **Record 8 frames** (Direct3D 12): keeps eight pictures with everything that the game hands over, in the folder `recordings` beside the log. The wrong frame can be made again from
  that without the game. It shows what was on your screen: look at the files before you pass them on.

## Take it out again

Double-click `Setup.bat` and choose **Undo**: the mod's files go, and the lines of `OptiScaler.ini` that Setup wrote become what they were. Your logs and recordings stay in
`custom\XeMFG XMX`. By hand: delete `custom\XeMFG XMX`, `plugins\dlssg_to_xefg_loader.asi` and the files that `Get-files.bat` brought (its choice 5 does that), and choose another FG Output in OptiScaler.
