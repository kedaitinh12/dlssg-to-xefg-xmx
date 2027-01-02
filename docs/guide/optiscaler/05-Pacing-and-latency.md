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
- **The mod's passes in XeFG's XMX network**: Intel Arc, 3x and 4x.
- Frame Warp: guide 06.

With OptiScaler's **FG Output = XeFG** the mod's tab has a line *Shown by Intel's swap chain*, by that swap chain's own count. A yellow one with pictures without a generated frame is worth
sending with the log.

## Memory and 6x

- **Adaptive VRAM guard**, on: with little video memory left, 4x becomes 3x and then 2x, instead of a game that stutters. It goes up again when there is room.
  Windows promises a game less memory while you click on another screen. That alone doesn't lower it any more.
- **AMD RDNA 4 Flip Meter (6x)**: an RX 9000 needs a setting in Windows' registry for more than 2x by the driver. **Apply 6x FlipMeter (Admin)** sets it, **Revert** takes it back.
  Restart the computer after it.

New in test 18: the log says what a game was waiting for when it stands still for a moment, and frames of games that give no camera are no longer lost.
