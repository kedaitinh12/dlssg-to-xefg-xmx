# Scene feed

The part of **MFG-Unlocker** 1.8.1 (dashdogy, Copyright (c) 2026 Michael Robles, MIT, see `LICENSE`) that finds the depth, the motion vectors and
the camera a Direct3D 11 or 12 game draws its picture with: `source/native/scene_feed`, `source/native/game_inputs` and the headers that they
use. The standalone hands them to the generator (`src/standalone/front/Scene.h`).

Two changes, both in `game_inputs/game_inputs.cpp` with `XEMFG_READ_GAME_INPUTS`: a game's DLSS that runs through Streamline is read, too (in
MFG-Unlocker that Streamline is its own), and the dlls in the folder `XeMFG-SR` are the standalone's, not the game's.

Not here: its presentation chain, its Streamline, NGX, and the Vulkan side. What the code asks of them is answered in `src/standalone/scene`.
