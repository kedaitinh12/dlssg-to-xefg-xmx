# Picture quality

Press **Quality** in the mod's tab to get what is worth its time. These are the parts:

- **Sharper motion**: moving textures stay sharper. Costs about 0.5 ms for each of the game's pictures at 4x and 1440p (RX 6700M). Needs *Warp colors in composition*, except on Arc.
  In Vulkan games with AMD's Windows driver it is off, as it left columns of black pixels there; **Sharper motion with AMD's Windows driver** is another form of it to try.
- **Cleaner trails**: for the blurred trail behind something in front, such as a car on a road, and for the screen's edges while the camera turns. Such a place is only in one of the two
  pictures, and it is taken from that one.
- **Shadows that stand still**: the shadow of a car that the camera follows has one edge instead of two. Only beside *Sharper motion*.
- **Generated frames along the camera's turn**: while the camera turns, the scene moves along curves, and the frames are put on them. Costs nothing. For games that hand over their camera.
- **Finer optical flow (DP4A models)**: motion is searched for at half of the picture's size instead of a quarter. For small, thin things that move by themselves. Half as much more work
  for the networks.

## If a game shows trails or ghosts

Try them in this order, one at a time:

1. **Cleaner trails**.
2. **MV edge fix** at 1, then at 2. It mends motion vectors at the rim of what is in front.
3. **3D Ghost Clamp**. Scenes with fine detail can get worse with it.
4. **GhostBuster**: starts anew after very quick turns. Costs a frame each time, so not for shooters.

## If a game flashes or smears after a cut

- **Camera cut detection**, on: no frames between two scenes that have nothing to do with each other.
- **Ignore game Reset signals**: for games that ask for a new start with every picture. The frames then never get going without it.
- **Depth inverted** and **Jittered motion vectors**: *Auto* goes by what the game says. Try *On* and *Off* if everything that moves is torn.
