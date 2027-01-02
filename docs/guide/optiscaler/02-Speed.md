# Speed

Everything here is under *Performance* in the mod's tab. The line beside a setting says whether it runs and, where the mod measures it, what came of it.

## The mod measures these itself

They don't change the picture. In the first seconds of a game the old and the new way take turns, and the one that takes less time on your card stays. Leave them on.

- **Faster networks (DX12, RDNA 2)**, for RX 6000: four kinds of shaders compete, each of the three networks keeps its fastest. Before one is used, the mod compares
  what it writes with what the usual one writes, byte for byte. New in test 18: kernels in waves of 64, and kernels with their loops left as loops, which fit into these cards'
  instruction cache.
- **Faster networks (DX12, RDNA 3)**, for RX 7000 with *DP4A Performance*: 32 or 64 pixels side by side, and the kernels that were made for the RX 6000.
- **Faster networks (DX12)**, for every other card once *DP4A Performance* or the setting below runs: the kernels that were made for the RX 6000, compared and timed in the same way.
  Nobody has measured them on NVIDIA's or Intel's cards yet. Where they aren't faster, the usual ones stay.
- **Faster networks (Vulkan, RDNA 2)** and **Faster networks (Vulkan)**: the same in Vulkan games.
- **Faster networks for the XMX model**: the large model on RX 6000, RTX and integrated graphics goes through buffers instead of textures. Each of its three networks is timed.
- **Rewritten warp (DX12, AMD)**: the pass that moves both pictures, written anew. Turned on by *Default Settings*. **Rewritten warp for all models** is for games with an
  8-bit picture as well.
- **Constant warp weights (DX12, RTX)**: lets NVIDIA's driver build the warp's weights into the program. Only works beside the rewritten warp.

## Faster with the same picture

- **FG overlap (DX12)**, on: the game begins its next picture while the frames of the last one are made.
- **Share flow nets between fake frames**, on: from 3x on the motion is searched for once for all frames.
- **Faster 3x and 4x, cleaner edges (XMX native)**, on, Intel Arc: the same, and for two of the game's pictures at a time.
- **Skip the last copy of generated frames (DX12, 3x and up)**, on: the last step writes into the game's picture at once. Turn it off if old pictures flash.
- **Skip the last copy of generated frames (Vulkan, Experimental)**, off: the same for Vulkan games, at 2x too. Turn it off again if the game crashes or its picture stays black.
- **Skip unneeded waits** and **Warp colors in composition**: turned on by *Default Settings*. The first is new in Direct3D 12, for DP4A and WMMA: XeFG lets the card wait twice for each of its passes, and
  both waits become one. Same picture, bit for bit, in the tests. Not measured on a card yet: *Measure features* tells what it brings on yours.

## Faster, with a slightly other picture

All off. For slow cards, and best in games that hand over a picture without their interface (the line of *HUD protection tier* says so).

- **Size of the U-Net**, 3/4 or 1/2: the largest network runs on a smaller picture. Without a picture that lacks the interface, letters and thin lines waver.
- **Side frames' U-Net at 1/2 (3x and up)**: only for the frames next to one of the game's own.
- **The U-Net's inner layers**, *For every 2nd* to *4th* picture: what they find hardly changes from picture to picture. In made-up scenes the frames were as good.
- **The coarse motion network**, *For every 2nd* to *6th* picture: new in test 18, for 2x and 3x. It always runs when the scene is cut and when the camera begins or ends a turn.
- **Faster motion splat**: half the work for the motion vectors, less clean edges.
- **Half-res MVs and depth**: about 10 % faster in games that draw at the output's full size.

## Which ones should I try?

1. *Default Settings*. Stand still in one place and write down the frame rate.
2. *Max Performance*. If the picture is good enough for you, stay there.
3. Still too slow: in a game with a picture without its interface, *Size of the U-Net* at 3/4, then *The coarse motion network* at *For every 2nd*.
4. **Measure features** (guide 11) says in a minute what each of them brings on your card.
