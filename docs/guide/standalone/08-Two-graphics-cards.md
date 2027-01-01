# Frames on a second graphics card

New in test 18, experimental. For a computer with two graphics cards: one draws the game, the other makes the frames and shows them. **Nobody has run it on two cards yet.** It was tested with a
software renderer in the place of both. If you have two, please tell how it went.

1. **Connect the display to the second card.** Otherwise Windows brings every frame back to the first one.
2. Make sure that the game runs on the faster card (*Settings, System, Display, Graphics* in Windows).
3. In the menu: **Graphics card for the frames**, *the one the display is connected to*. Restart the game. (`FramesOn=1`; `2` is another card than the game's, wherever the display is.)

Every picture goes through the computer's memory once: 15 MB at 2560x1440, which takes at least 2 ms on each side over PCIe 4.0 x4, and 1 ms with eight lanes. The menu says how long it takes to
leave the game's card, and `XeMFG-Standalone.log` on which card the frames are made, or why not.

The author of the mGPU plugin for OptiScaler, where the idea is from, got 32 to 40 % more frames with an RTX 3080 and an RX 6600 at 3x than with the RTX 3080 alone, for more delay.
