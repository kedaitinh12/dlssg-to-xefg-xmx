# Picture quality

Press **Quality** in the mod's tab to get what is worth its time. These are the parts:

- **Sharper motion**: moving textures stay sharper. Costs about 0.5 ms for each of the game's pictures at 4x and 1440p (RX 6700M). Needs *Warp colors in composition*, except on Arc.
  In Vulkan games with AMD's Windows driver it is off, as it left columns of black pixels there; **Sharper motion with AMD's Windows driver** is another form of it to try.
- **GhostBuster** (`CleanTrails`; it was called *Cleaner trails* up to test 18): for the blurred trail behind something in front, such as a car on a road, and for the screen's edges while
  the camera turns. Such a place is only in one of the two pictures, and it is taken from that one. Where the game's motion vectors don't fit the pictures nothing is changed.
  - **GhostBuster: show** colors what is mended, for a look at what it does: red behind something that moves, blue at the screen's edges, yellow where the game's motion vectors are wrong
    and it does nothing. Or only the right half of the picture is mended, to compare.
  - **GhostBuster: start anew after a very quick turn** (`GhostBuster`, off): one frame less after a turn of more than 45 degrees or a scope, instead of a smeared one. Not for shooters.
- **Shadows that stand still**: the shadow of a car that the camera follows has one edge instead of two. Only beside *Sharper motion*.
- **Generated frames along the camera's turn**: while the camera turns, the scene moves along curves, and the frames are put on them. Costs nothing. For games that hand over their camera.
  The mod compares that camera with the motion in the picture now and then. If it is mirrored or another one's, it isn't used, and the menu says so.
- **Finer optical flow (DP4A models)**: motion is searched for at half of the picture's size instead of a quarter. For small, thin things that move by themselves. Half as much more work
  for the networks.

## If a game shows trails or ghosts

Try them in this order, one at a time:

1. **GhostBuster**.
2. **MV edge fix** below it at 2. GhostBuster goes by the game's motion vectors, and brings 1 with it, which mends those at the rim of what is in front.
3. **GhostBuster: start anew after a very quick turn**. Costs a frame each time, so not for shooters.

## If a game flashes or smears after a cut

- **Camera cut detection**, on: no frames between two scenes that have nothing to do with each other.
- **Ignore game Reset signals**: for games that ask for a new start with every picture. The frames then never get going without it.
- **No generated frames in the game's menus** (`PauseInMenus`), on: a game can tell DLSS that it shows a menu or a film. Nothing is generated then, so the
  pointer and the text stay sharp. Turn it off if a game's films should run with generated frames. It does nothing in a game that says nothing.
- **Depth inverted** and **Jittered motion vectors**: *Auto* goes by what the game says. Try *On* and *Off* if everything that moves is torn.
