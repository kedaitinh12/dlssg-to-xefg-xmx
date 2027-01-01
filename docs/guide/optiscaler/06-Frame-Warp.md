# Frame Warp: looking around without the delay

Right before a frame is shown, it is turned to where the mouse points by then. Turning the view has next to none of the game's and of frame generation's delay. Walking and shooting
stay as they are. Experimental, and off until you turn it on.

## What it needs

- OptiScaler's **FG Output** set to **XeFG**, in a Direct3D 12 game.
- `XeMFG-Host.exe`, which is beside the mod's dll in this package. It follows the mouse.

## Turn it on

1. **Turn the frames with the mouse (Frame Warp)** under *Pacing & latency*. Save and restart the game.
2. Look around for a few seconds. The mod finds out how the view follows the mouse, and the line below the box says when it knows.

It pauses while there is a cursor on the screen. A gamepad's right stick works as well, if Windows has it as an Xbox controller.

## Settings

- **A frame is turned by at most** (3 to 25 degrees, 15 at first): more follows a flick closer, and more of the screen's edge is stretched then.
- **What is nearer than this stays still**: for a weapon or hands that sway as the view turns. 0.75 is a good start in most engines, 75 in Unreal Engine.
- **Measure how near the weapon is**: finds that limit by itself within a second or two of looking around.
- **Turn around the hero in third-person games**: for a camera behind the hero, where what is near moves less than the sky.
- **Remember what was at the edges**: fills the edge of a frame from the last second's pictures, so that less is stretched. 32 MB of video memory.
- **Read the mouse as late as possible**: new in test 18. The turn is worked out again until the graphics card gets to the frame. Helps when the card is full.

## Something is wrong?

- The interface swims along: it needs to stand still for a moment while the view turns until it is known. A game that hands over a picture without its interface does best.
- The view trembles: turn it off, and send the log with the name of the game.
- OptiScaler has a reprojection of its own. Use only one of the two.
