# XeMFG for Linux

Intel's XeSS Frame Generation (XeFG) in Vulkan games that run on Linux by themselves, without Wine or Proton, through [NativeScaler](https://github.com/optiscaler/NativeScaler). For a
Windows game with Proton take the Windows edition and OptiScaler.

It is made from [dlssg-to-xefg-linux](https://github.com/FakeMichau/dlssg-to-xefg-linux) by FakeMichau (GPL-3.0, commit `1a0c593`), whose work most of it is. See [NOTICE.md](NOTICE.md).

**Nobody has run it in a game yet.** It is tested without one: `tests/frames.cpp` gives the library a scene that is known at every moment, on Mesa's software renderer, and compares what it
generates with the scene.

## What it does

- Up to 6x frame generation, SDR and HDR (10 and 16 bits).
- Kernels of its own where the GPU has what they need: int8 matrices on RX 7000 and 9000, int8 dot products on RX 6000, tensor cores on NVIDIA RTX. Other GPUs run XeFG's own shaders.
- Two networks, chosen in the tab. **Model 18** is what XeFG runs on other GPUs than Intel's, and the default. **Model 16** is what it runs on Intel's XMX, made for 3x and 4x: better in
  most of our tests, and slower. Try both in your game. A game whose motion vectors have the jitter in them gets model 18 either way.
- Cleaner UI, sharper edges, and the test that measures each part on your GPU.

## Installing

1. You need a GPU and driver with Vulkan 1.3, glibc 2.38 or newer (Ubuntu 24.04, Debian 13, Fedora 39, Arch), and a native Vulkan game that works with NativeScaler's frame generation.
2. Unpack the zip into the `OptiScaler` folder next to the game's executable (create it if there is none), or into `~/.local/lib/nativescaler` for all games.
3. Put `libxess_fg.dll` from XeFG 1.3.1 or 1.3.4 next to the `custom` folder. OptiScaler comes with it, and so does Intel's [XeSS SDK](https://github.com/intel/xess). The network and XeFG's
   shaders are read from this file on your computer. None of its code runs, and nothing of it is in this package. `bash Get-files.sh`, in a terminal in that folder, gets it from Intel's page and puts
   it there.

   ```
   Get-files.sh
   libxess_fg.dll
   custom/
     XeMFG/
       dlssg/
         libnvidia-ngx-dlssg.so
         vulkan_requirements.ini
         xefg_mfg_programs/
   ```

4. Start the game with NativeScaler (`NATIVESCALER=1 %command%` in Steam), open its menu with Insert, go to **Frame Gen**, turn it on and pick `XeMFG` as the provider. Save and restart the game.

After that there is an **XeMFG** tab. It says whether frames are generated and how much GPU time they take.

When something is wrong, `XeMFG.log` next to the library says more, or `~/.local/state/XeMFG/XeMFG.log` if that folder can't be written to.

## Building

CMake, Ninja, Python 3 and GCC 14 or Clang 18. `package/make.sh` fetches the other projects at the commits that they were tested at and makes `bin/XeMFG-Linux.zip`.

```sh
linux/package/make.sh
```

The test needs `libxess_fg.dll` where the library looks for it, and any Vulkan driver (`mesa-vulkan-drivers` has one for the CPU):

```sh
cmake --build linux/bin/build --target frames
linux/bin/build/frames custom/XeMFG/dlssg/libnvidia-ngx-dlssg.so -frames 3 -atmost 8
```
