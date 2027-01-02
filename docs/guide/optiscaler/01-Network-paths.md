# Network paths: which part of your card makes the frames

**Network path** in the mod's tab picks how XeFG's network runs. All of them make the same kind of frames. The mod picks one for your card, and if the one you choose
doesn't run there it takes another and says so in yellow. It counts at once.

| Graphics card | Take | Why |
| --- | --- | --- |
| Intel Arc | `XMX (native)` | XeFG's own network on Intel's matrix cores |
| NVIDIA RTX 20, 30, 40, 50 | `CUDA` | the network on the tensor cores |
| AMD RX 9000, RX 7000 | `WMMA` | the network on AMD's matrix cores. In Direct3D 12 directly, or over Vulkan where the driver lacks it |
| AMD RX 6000 | `WMMA` or `DP4A Performance` | dot products. Try both and keep the faster one |
| anything else with Direct3D 12 | `DP4A Performance`, or `Fallback (DP4a)` | dot products |

- `DP4A Performance` uses XeFG's smaller model (18) with the mod's own shaders. It is the fastest way without matrix cores.
- `Fallback (DP4a)` is XeFG's own small model as Intel made it. Take it when a game freezes or crashes: you don't have to delete anything.
- `XMX Port` is the large model (16) in plain shaders, without matrix cores. Good for comparing.

## Settings of the paths

- **Hardware WMMA acceleration (D3D12)**, on: an RX 7000 or 9000 in a Direct3D 12 game may use Vulkan's matrix shaders where Direct3D 12 has none.
- **D3D12 Native WMMA**: the matrix shaders of Direct3D 12 itself. On by default on RX 7000 and 9000.
  An RX 7000 has two sets of them, with the same picture: the second one works in smaller pieces, which suits these cards' slower matrix units. In the first seconds of a game both take
  turns, and the quicker one stays. Nobody has measured it on a card yet; the log says what came of it (`small_tiles`).
- **WMMA GPU queue**: leave it at *Auto*. *Async Compute* and *Graphics* are for comparing.
- **Retry next launch**: after a crash the mod leaves out the part that it crashed in, and says which one. This button tries it again.

## Two that are experiments

Both are off, both leave the picture as it is, and nobody has run them on a card yet.

- **Network in one chain (DX12, RTX)**: the largest part of the network goes from layer to layer in memory of its own. Your card's result is compared with the usual one first;
  one different pixel, and it stays off. Needs 42 MB at 1080p, 71 at 1440p, 158 at 4K.
- **Network by ACO's kernels (DX12, RX 7000/9000)**: machine code from the compiler of Linux' AMD driver. Integrated chips of RDNA 3 and 3.5 (780M, 880M, 890M, 8060S) have it, too, if AMD's
  driver gives Direct3D 12 their matrix cores. The mod compares every step with the usual one, then times both for
  about ten seconds and keeps the faster one. After that it tries two layers *row by row*, one behind the other and in the same way: a wave keeps its weights and reads each
  row of the picture once instead of up to three times. Where that is faster the line beside the option ends with *2 layers row by row*. **Its last step with the composition** goes further, and needs *Warp colors in composition (DX12)*.
  In a Vulkan game the same option works with AMD's own driver for Windows, from the next start of the game on, without the last step. No card has tried it yet.
  On RX 6000 and the graphics of processors with RDNA 2 it is called **Networks by ACO's kernels (DX12, RX 6000)** and covers all three networks. It needs
  *Faster networks (DX12, RDNA 2)*, which compares and times it with the other sets and keeps the fastest for each network.
