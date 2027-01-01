# Frame Warp: looking around without the delay

Every frame, the game's own and the generated ones, is turned to where the mouse points right before it is shown. Turning the view then has next to none of the delay. Walking and shooting
stay as they are. Off until you turn it on.

1. `XeMFG-Host.exe` has to be beside the `.asi`.
2. **Turn the frames with the mouse** in the menu (`FrameWarp=1`).
3. Look around for a few seconds. The menu says when it knows how the view follows the mouse.

- **Strength** (`WarpStrength`): 100 is all of the way.
- **Turned by at most** (`WarpMost`, 3 to 25 degrees): more follows a flick closer, and stretches more of the screen's edge.
- **What is nearer stays still** (`WarpNear`, with *The game's own depth and motion*): for a weapon that sways. Try 75.
- **Read the mouse as late as possible** (`WarpLate`): new in test 18, for a full graphics card.

It pauses while there is a cursor. A gamepad's right stick works too, if Windows has it as an Xbox controller. *Get every frame ready before its moment* rests meanwhile.
