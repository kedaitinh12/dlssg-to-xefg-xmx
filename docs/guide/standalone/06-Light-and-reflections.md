# Light and reflections for games without ray tracing

They work on the picture before super resolution gets it, so turn that on first (guide 03). To keep all of the game's pixels, set **The game draws** to *DLAA*. Off at first, and no game has
been tried with them yet.

- **Light from surface to surface (SSRTGI)** (`Ssgi`): a lit red wall makes the floor beside it red, corners get darker.
  - **Light** and **Shade**: how much of either. **How far it looks**. **How much it looks**: less is faster.
  - **Relief**: bricks and joints as well. **Less of it in the distance**: for fog. **No shade on what is bright**: for lamps and signs.
  - **The game's own relief (Unreal Engine)**: takes the game's own normals and roughness, for finer light and for walls that mirror.
- **Reflections on level ground (SSR)** (`Ssr`): floors, streets and water mirror what stands on them. **How strong** and **How blurred**.
- **Show** has the shade, the light or the reflections alone, to see what they do.

Only what is on the screen gives light and is mirrored.
