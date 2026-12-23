# Scene feed

The part of **MFG-Unlocker** 1.8.1 (dashdogy, Copyright (c) 2026 Michael Robles, MIT, see `LICENSE`) that finds the depth, the motion vectors and
the camera a Direct3D 11 or 12 game draws its picture with: `source/native/scene_feed`, `source/native/game_inputs` and the headers that they
use. The standalone hands them to the generator (`src/standalone/front/Scene.h`).

One change: in `game_inputs/game_inputs.cpp` a game's DLSS that runs through Streamline is read, too (`XEMFG_READ_GAME_INPUTS`). In MFG-Unlocker
that Streamline is its own.

Not here: its presentation chain, its Streamline, NGX, and the Vulkan side. What the code asks of them is answered in `src/standalone/scene`.
