# Light and reflections for games without ray tracing

Under *Light and reflections (SSRTGI, SSR)*. Direct3D 12 and Vulkan, any graphics card, by compute shaders. Both are off and can be used alone or together. No game has been tried with them yet.

They work on the picture right before the game's upscaler gets it, so **an upscaler has to be on in the game** (DLSS, FSR or XeSS). It also evens out the noise. Restart the game after you
turn them on for the first time; after that the sliders work at once.

## Light and shade between what is on the screen

A lit red wall makes the floor beside it red, and corners get darker. Only what is on the screen gives light.

- **Light** 0 to 200, **Shade** 0 to 100: how much of either. Turn the game's ambient occlusion off, or *Shade* down, if corners get too dark.
- **Reach**: how far it looks. **Quality**: 0 is the fastest.
- **Relief**: lets the light go by bricks and joints as well. It is guessed from the picture's brightness.
- **Less of it in the distance**: for games with fog. **At most so many times its own color**: something dark beside a bright floor isn't veiled.
- **Show**: only the shade, the light or the reflections, to see what it does.

It takes about 75 bytes of video memory for each pixel that the game draws: 70 MB at 1280x720, 270 MB at 2560x1440.

## Reflections on level ground

Floors, streets and still water mirror what stands on them, as if they were wet. A game doesn't say how smooth its ground is, so dry stone mirrors as well: turn it off where that is wrong.

- **Strength** 0 to 200, 100 is as much as water does. **Blur** 0 to 100.

## Something is wrong?

- Blocks or wrong colors in an Unreal game: set `SsgiStates` to 1, then to 2, in the mod's section of `OptiScaler.ini`.
- Leave it off where OptiScaler's `RestoreComputeSignature` is on.
- The same in a Vulkan game: set `SsgiStates` to 2, for a game that leaves its textures in Vulkan's general layout.
