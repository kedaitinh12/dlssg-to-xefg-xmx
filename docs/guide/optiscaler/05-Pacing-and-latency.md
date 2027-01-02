# Pacing and latency

Even frames and little delay. Everything is under *Pacing & latency* in the mod's tab.

## For every game

- **Limit the frame rate** to one that the game always reaches, in the game or with RTSS. With a full graphics card pictures wait in line. In one plugin author's measurements the
  latency went from 66 to about 40 ms that way, at 2x.
- Use the game's Reflex, Anti-Lag 2 or XeLL where it has one.
- On Radeon cards, if the game stops for a moment again and again at 4x and more: turn Anti-Lag off in the game, in OptiScaler and in AMD's driver, or use 3x.
- RivaTuner (RTSS) can hold generated frames back when its overlay is in the game. The mod's tab says when it is.

## With FG Output = DLSSG or XeMFG XMX

- **Even frame pacing with FG overlap**: no more than one picture waits. Smoother, may cost a little frame rate.
- **Auto VRR pacing (Hz - 3)**: for displays with a variable refresh rate. Not together with another limit.
- **Vulkan MFG 3x+ source pacing**, **AMD Anti-Lag 2 (Vulkan)**: for Vulkan games, off.
- **Pacing spinlock sleep**: less work for the processor while it waits.

## With FG Output = XeFG

Intel's swap chain shows the frames, and the mod works inside of it. **XeFG output host** at *Auto* does that by itself.

- **Host pacing**: *Auto* has the mod time the frames, *XeFG Native* leaves it to Intel.
- **Don't hold the game back (3x and more)**: if the game itself gets slower at 3x and more. One gap in each group gets a little longer then.
- **Tell XeFG a steady frame time**: if the frames come unevenly although the game runs evenly.
- **Keep the game from working ahead**: for games without Reflex, XeLL or Anti-Lag 2 that the graphics card holds up. Less delay, about 1 % fewer frames.
- **Tell Reflex which frames are generated**, on, for NVIDIA's cards: with the card at its limit Reflex holds the game back as it should again. Another mod's author measured about 50 ms in
  place of 75 in a test program on an RTX 3080. If the delay gets longer with it, turn it off and tell us.
- **The mod's passes in XeFG's XMX network**: Intel Arc, 3x and 4x.
- Frame Warp: guide 06.

With OptiScaler's **FG Output = XeFG** the mod's tab has a line *Shown by Intel's swap chain*, by that swap chain's own count. A yellow one with pictures without a generated frame is worth
sending with the log.

## RX 9000: let AMD's driver time the frames

AMD's driver can hold each frame until it is due, which is more even than any program and needs less waiting. It is OptiScaler's output *Flip Meter*, with this mod making the frames. For Direct3D 12
games with their own DLSS Frame Generation.

`Setup.bat`, the second install, makes the first three choices for you. In OptiScaler's menu they are:

1. **FG Input**: `DLSSG via Streamline`.
2. **FG Output**: `Flip Meter`, and `XeMFG XMX` as the replacement.
3. **Low Latency**, the output: `FSR Anti-Lag 2.0`. With LatencyFleX the delay was twice as long.
4. Press **Save Settings** and restart the game. Play in full screen or borderless, with V-Sync off and nothing over the game: with an overlay or a window on top the driver shows the game's own
   frames only.
5. For more than 2x, also press **Apply 6x FlipMeter (Admin)** in the mod's tab and restart the computer. Then choose the number of frames under OptiScaler's **Flip Meter Settings**.

The mod's tab says which of these are saved already, and OptiScaler's **Flip Meter Settings** whether the driver times the frames.

d4r's author measured it on an RX 9070 XT at 2x, with DLSS-G's frames: in Cyberpunk 2077 they were 2 % off even in place of 13 to 15 %, and on the screen after 53 ms in place of 61. More than 2x,
and this mod's frames with it, nobody has measured yet.

## Memory and 6x

- **Adaptive VRAM guard**, on: with little video memory left, 4x becomes 3x and then 2x, instead of a game that stutters. It goes up again when there is room.
  Windows promises a game less memory while you click on another screen. That alone doesn't lower it any more.
- **AMD RDNA 4 Flip Meter**: an RX 9000 needs a setting in Windows' registry for more than 2x by the driver. **Apply 6x FlipMeter (Admin)** sets it, **Revert** takes it back.
  Restart the computer after it.

New in test 18: the log says what a game was waiting for when it stands still for a moment, and frames of games that give no camera are no longer lost.
