# The game's interface

Without help the interface is moved along with what is behind it in the frames between two pictures.

- **Leave the game's interface out of the frames** (`FindInterface`): looks for the picture as it is before the game draws its interface over it. The interface then stands still. It
  needs *The game's own depth and motion* or super resolution, in Direct3D 9 and 10 and in OpenGL it works by itself.
  - Direct3D 11 and 12: also where the interface has a texture of its own.
  - Vulkan: only where it is drawn in a render pass of its own.
  - `XeMFG-Standalone.log` says when it is found.
- With **Frayxel**, `FrayxelStill` (on) does it from the two pictures alone.
- The mod's second tab has the settings of the OptiScaler edition for it: **HUD protection tier** at *Auto* is right for most games.
- `HideQueue=1` (in the ini): for games whose overlay (Rockstar's, for one) doesn't show up with the standalone.

Something else is drawn over the game, like another mod's window? New in test 18: it isn't taken for the game's picture any more.
