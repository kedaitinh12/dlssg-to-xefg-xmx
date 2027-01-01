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
and `opti::SeekInterface` and `opti::WithoutInterface` of `scene_feed/live.h` turn it on and hand it over. In Direct3D 12 also where the interface is on
other command lists than the scene: `Between` in `layer_policy.h`. In Vulkan `vulkan_observer.cpp` finds the pass that begins with interface
(`BackPicture` in `layer_policy.h`), and `vulkan_input_ring.cpp` copies the picture before it into a texture that Direct3D 12 shares (`RecordShown`).

The game's own normals and roughness: `scene_feed/surfaces_hook.h` with `XEMFG_SURFACES` is new. `live_d3d11.cpp` and `live_d3d12.cpp` tell it what a
game draws to and when it is done with that, and `src/standalone/front/Surfaces.cpp` copies them there.

The texture bias (`scene_feed/mip_bias_policy.h`) is only for the feed's own DLSS in MFG-Unlocker, because OptiScaler has one itself. The standalone's
super resolution comes in the way OptiScaler's does and has none: `opti::BiasTextures` lets it have the feed's. Clamped textures are left alone there; here those
that are filtered anisotropically are biased as well, which is what decals, leaves and glass have and no pass.

For 32-bit games: `engine_module.h`, `overlay_native.h`, `overlay_slots.h`, `game_inputs/game_inputs_abi.h` and `scene_feed/game_files.h` have the places of
fields and functions for either size of a pointer, and `scene_feed/creation_screen.cpp` and `scene_feed/ue3_screen.cpp`, which read 64-bit engine code, say
that they have nothing for a 32-bit one.

From MFG-Unlocker 1.8.2 (commit `e9ac94c`): the search for what moves by itself, `scene_feed/movers.h` and `scene_feed/shaders/movers.hlsl`, which
`src/standalone/Movers.h` runs in the host. The shaders are as they are there. In `movers.h` the caller has the compiled programs (`Offer`) and says what
format the brightness has.

From **MFG Unlock** 2.1.1 (ImDreamt, Copyright (c) 2026 ImDreamt, MIT, see `LICENSE-MFG-Unlock`; commit `069406c`,
`src/addons/mfgunlock/scene_feed/vendor`), which goes on from the same 1.8.1:

- An FSR 2 that is built into a Direct3D 12 game, without a dll to hook: its passes are recognized, and what they read is handed on like the
  call of an upscaler (`OnBuiltUpscaler` and `ReadBuiltConstants` in `live_d3d12.cpp`, `ReadFsr2` in `live_policy.h`).
- Depth and motion vectors that another queue of a Direct3D 12 game is reading are read where they are, by a shader and without a barrier
  (`RecordReadLocked`, `EnsureReaderLocked`, `shaders/depth.hlsl`). 1.8.1 left them out.
- An aliasing barrier on a compute list that names no texture doesn't mean any more that every target is gone (`live_d3d12.cpp`).
- The camera's motion that is estimated from the two pictures is exact to a few percent of a texel (`Refined` in `shaders/compose.hlsl`).

The Vulkan side, for games that draw with Vulkan themselves and older ones on DXVK: `vulkan_observer.*`, `vulkan_observer_policy.h`,
`vulkan_input_ring.*`, `vulkan_newer.h` and `../xess/vulkan` are 1.8.1's. `vulkan_captures.h`, `vulkan_front_device.*`, `vulkan_game_inputs.*` and
`vulkan_calls.h` are the parts of larger files there that these need, the last one as MFG Unlock 2.1.1 has it (`feed_vulkan.cpp`). The feed's own
Vulkan front, which puts a chain of its own in the place of the game's, isn't here: the standalone leaves the game its chain, and
`src/standalone/front/VulkanScene.cpp` answers what the shared code asks of that front. `live.cpp` takes the way there that it takes for OptiScaler.

MFG Unlock looks for a 32-bit game's depth and motion in its own way (`scene_feed/game32`): with DXVK's `vulkan-1.dll` in the game and the feed and
the generator in a 64-bit process beside it, as NVIDIA's files are 64-bit only. None of it is here. The standalone's generator is in a 64-bit
process of its own already (`XeMFG-Host.exe`), and what a 32-bit Direct3D 11 or 12 game draws is found in the game itself. What its way
has beyond that is Direct3D 9 games on DXVK, and DLSS for 32-bit games.

Not here: its presentation chain, its Streamline and NGX. What the code asks of them is answered in `src/standalone/scene`.
