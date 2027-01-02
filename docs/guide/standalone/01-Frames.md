# The frames

- **How many** in the menu, or `Multiplier` and `TargetFps` in the ini:
  - *A multiple of the game's*: 2x to 6x.
  - *A multiple, picked by itself* (`Multiplier=0`): 2x to 4x, as many as the display can show, and fewer when the graphics card can't keep up.
  - *As many as the display shows* (`TargetFps=1`), or *A number a second* (`TargetFps=144`, for example): frames at a steady rate, whatever the game manages.
    While the game reaches that rate by itself no frames are made, which is quicker and leaves the graphics card more room.
- **No frames under** (`LeastFps`, 10): a game that shows fewer pictures a second than this is shown as it is.
- **Leave out repeated pictures** (`SkipRepeats`, on): for games that show every picture twice, as many do that are held to 30.
- **Fill in the frames' edges** (`MendEdges`): what comes into the view while it turns is taken from the picture that has it.

## Made by: XeFG or Frayxel

**XeFG** is Intel's network, as in the OptiScaler edition. Its settings are in the mod's second tab of the same menu: the network path for your card (CUDA for RTX, WMMA for RX 7000 and
9000, XMX for Arc, DP4A Performance for the others) and everything about speed and quality. It needs `libxess_fg.dll`.

**Frayxel** (`Generator=1`) searches the two pictures for the motion and needs no network and no dll of Intel's. It runs on every card, and takes over by itself where XeFG can't run. Its
extras are on and in the ini only:

- `FrayxelRank`, new in test 18: picks the motion of a place from nine, by a formula that was fitted to pictures of games. 1.0 to 1.7 % less error for 0.1 to 0.2 ms.
- `FrayxelRails`: railings, fences and stripes that go by don't break. New: in HDR as well.
- `FrayxelParts` and `FrayxelSharp`: leaves, gravel and wires stay sharp.
- `FrayxelStill`: an interface that is drawn into the picture stays in place.
- **Two frames at once** (`FrayxelPairs`): a little faster from 3x on.

Frayxel is a little slower with each of them. On a slow card set the last ones to 0.

## V Motion

**V Motion** (`VMotion`, on) finds how everything moved between two of the game's pictures, for XeFG's frames and for Frayxel's. It is put together from the best of four searches, Optical
F5Low, Frayxel, Laminar and AeonSR, and takes less time than F5Low or Frayxel's search. With it there is less torn and smeared at the edges of things, behind what moves and at the picture's rim in
a quick turn. It works in every game and needs nothing from it. Where the game's own motion vectors are found (below) XeFG goes by those.

It was measured on drawn scenes on a processor, not on a graphics card yet. If something looks wrong, turn it off in the menu while you play: then Optical F5Low does it for XeFG, and Frayxel for
itself. Please tell which one looks better.

## The game's own depth and motion

**The game's own depth and motion** (`SceneData=1`, counts from the next start) looks for what the game draws with, in Direct3D 11, 12 and Vulkan games. Cleaner edges, and less work where it
finds them. The menu says what it found. It hooks the game's drawing: turn it off if the game crashes.

**Search for what moves by itself** (`FindMovers`, on) helps where there is only depth and a camera.

**Check the game's motion vectors** (`TwoMotions`, off, experimental) helps where shadows, smoke or what is behind glass is dragged along in the frames. The motion is looked for in the
pictures as well, and each place goes by the one of the two that fits them. With XeFG it costs one more search for each picture, with Frayxel next to nothing.

## The picture's size

**Fill the window** (`Upscale`, on): a game that draws fewer pixels than its window has is made larger with FSR 1, or with MAKO (`Scaler=1`), and sharpened (`Sharpness`). That works for every
game. For a better picture from fewer pixels see guide 03.
