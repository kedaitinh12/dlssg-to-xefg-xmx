# Scene feed

The part of **MFG-Unlocker** 1.8.1 (dashdogy, Copyright (c) 2026 Michael Robles, MIT, see `LICENSE`) that finds the depth, the motion vectors and
the camera a Direct3D 11 or 12 game draws its picture with: `source/native/scene_feed`, `source/native/game_inputs` and the headers that they
use. The standalone hands them to the generator (`src/standalone/front/Scene.h`).

Two changes, both in `game_inputs/game_inputs.cpp` with `XEMFG_READ_GAME_INPUTS`: a game's DLSS that runs through Streamline is read, too (in
MFG-Unlocker that Streamline is its own), and the dlls in the folder `XeMFG-SR` are the standalone's, not the game's.

One in `scene_feed/live_d3d11.cpp` with `XEMFG_KNOWN_TAA`, and in `RefindGameJitter` of `scene_feed/live_policy.h`: the temporal anti-aliasing of
a game in `src/standalone/scene/KnownTaa.h` is recognized by its shader, with the camera's offset at the place and the way round that the table
says.

The scene without the interface, for games that draw the interface into a texture of its own and lay it over the scene last: `Apart` in
`scene_feed/layer_policy.h` finds that pass, `live_d3d11.cpp` and `live_d3d12.cpp` do it once more with an empty interface into a texture of their own,
and `opti::SeekInterface` and `opti::WithoutInterface` of `scene_feed/live.h` turn it on and hand it over.

For 32-bit games: `engine_module.h`, `overlay_native.h`, `overlay_slots.h`, `game_inputs/game_inputs_abi.h` and `scene_feed/game_files.h` have the places of
fields and functions for either size of a pointer, and `scene_feed/creation_screen.cpp` and `scene_feed/ue3_screen.cpp`, which read 64-bit engine code, say
that they have nothing for a 32-bit one.

Not here: its presentation chain, its Streamline, NGX, and the Vulkan side. What the code asks of them is answered in `src/standalone/scene`.
