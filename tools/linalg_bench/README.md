# XeFG 17-Layer SM 6.10 LinAlg Benchmark — RDNA 4 Tester Guide

This benchmark measures all 17 XeFG INT8 layers on D3D12 using GPU timestamps, comparing **SM 6.10 LinAlg Wave Matrix** (`dx::linalg::Matrix`) against **SM 6.6 `dot4add_i8packed`** across **1080p, 1440p, and 4K**.

## Requirements
- **GPU:** AMD Radeon RX 9000 series (RDNA 4, e.g. RX 9070 XT)
- **Driver:** AMD Software: Agility SDK Retail Edition **26.20.12.04** (or newer with SM 6.10 LinAlg support)
- **Mod build:** `dlssg-to-xefg-329` installed in your game folder

---

## Step 1 — Run the mod in-game (Vulkan WMMA baseline)
1. Delete any old `dlssg_to_xefg.log` in your game folder.
2. Launch the game with WMMA GPU profiling enabled:
   - **Steam Launch Options:**
     ```
     cmd /c "set XEFG_WMMA_GPU_BENCH=1 && set XEFG_COOP_MATRIX_LAYER_BENCH=1 && %command%"
     ```
   - *(Or enable **WMMA GPU Bench / GPU Profiler** in the OptiScaler menu.)*
3. Load into gameplay, enable **Frame Generation (WMMA)** at your usual resolution (`1080p`, `1440p`, or `4k`), and play or idle for **30–60 seconds**.
4. Exit the game cleanly and save **`dlssg_to_xefg.log`** from the game folder.

---

## Step 2 — Run the standalone 17-layer benchmark (1080p + 1440p + 4K)
1. Unzip the CI artifact **`xefg-linalg-17layer-bench-win64`** anywhere (e.g. `C:\xefg-bench\`).
   - `xefg_linalg_bench.exe`, `D3D12\D3D12Core.dll` (Agility SDK 1.621), and all 34 `.dxil` shaders are already bundled.
2. Double-click **`run_bench.bat`** — it automatically runs **1080p, 1440p, and 4K** in sequence.
   - *(Optional: run `run_bench.bat 1440p` from Command Prompt to test a single resolution.)*
3. Wait until it prints `Saved logs` and press any key to close.

### Extra commands (Command Prompt in the bench folder)
- Easiest: double-click **`run_probe_verify.bat`** — it writes `probe.txt` and `verify.txt` next to the exe (send both back).
- `xefg_linalg_bench.exe --probe-only > probe.txt` — LinAlg capability only: tier, the Wave32 s8×s8→s32 16×16×16 check, and every supported wave-MMA tile/wave-size combination (feature 80). No benchmark is run.
- `xefg_linalg_bench.exe --verify --res 1440p --iters 20 > verify.txt` — runs a small exact-match check of all 17 dot4 and LinAlg shaders against a CPU reference (`VERIFY SUMMARY` line), then the normal benchmark.
- `--warp` uses the software WARP adapter (needs `d3d10warp.dll` next to the exe); used by CI only.

---

## Step 3 — Send back these files
Zip and send these files (along with your **game name** and **in-game resolution**):
1. **`dlssg_to_xefg.log`** (from the game folder)
2. **`bench_output.log`** (from the benchmark folder)
3. **`xefg_linalg_17layer_1080p.tsv`**, **`xefg_linalg_17layer_1440p.tsv`**, and **`xefg_linalg_17layer_4k.tsv`** (from the benchmark folder)

## `--verify-layer <program>|phase0|all`

`xefg_linalg_bench.exe --verify-layer all [--res 1440p] [--warmup N] [--iters N]`

Runs the production dot4 override (`src/MfgPort/Wmma/xefg_wmma_layers.hlsl`, cs_6_6) as the reference and compares
every candidate byte for byte on Intel-style bindings: root table 0 = (t0 `Texture2DArray<uint4>`, [t4 skip,] u0),
table 1 = (t1..t3 `StructuredBuffer<uint4>`), root constants b0 = `cWords` (12 DWORDs for Flow, 4 otherwise).

- `phase0`, `3452733`, `3ed03daf`: `shaders\phase0\<prog>_{dot4,w32,w64,amd_ext,amd_ext_rdna3,amd_ext_rdna3_emu}.dxil`.
- `all` and every other program: the 17-layer sets from `tools/GenerateXeFgNativeWmma17.ps1` in
  `shaders\native17\{dot4,linalg,amd_ext,amd_ext_rdna3,amd_ext_rdna3_emu}\<prog>.dxil` (LinAlg = Wave64).

The AMD ext variants run with their embedded root signature plus the root UAV for the intrinsics, only after
`IAmdExtD3DShaderIntrinsics::Enable()` and the matching self-test (`xefg_amd_ext_selftest{,_rdna3,_rdna3_emu}.dxil`)
reached 256/256 for its layout; `amd_ext_rdna3` therefore only runs on RX 7000.

Verification uses a 333x197 output (partial tiles on both edges, 0xCD sentinel). Timing uses render / 2 for every layer
except 3ed03daf (render / 1); only 3452733 and 3ed03daf sizes are known from game captures, the rest are assumed.
Timing is interleaved: each round dispatches every variant once, in a rotated, alternating order (A B C, C B A, B C A, A C B, ...: every variant takes every position equally often), with a UAV
barrier before and after each timed dispatch; rounds are submitted 25 at a time. The printed and summary times are p50,
and `(N.NNNx vs dot4)` is the median over rounds of dot4 / variant within the same round, so clock and thermal drift no
longer favour whichever variant runs first.
Exit code 0 = every variant that ran is exact, 3 = a mismatch, 4 = no candidate ran.
`run_phase0_verify.bat` writes `phase0_verify.txt` and `verify_all17.txt`.
SM 6.10 (cs_6_10 LinAlg: phase0 `w32`/`w64`, native17 `linalg_w64`, and the legacy `--verify`/bench linalg set) is only
created when the device reports HighestSM >= 0x6A, otherwise it is listed as `needs SM 6.10`; `--force-sm610` overrides
that. On Wine/Proton, vkd3d-proton's dxil-spirv aborts the process on cs_6_10 DXIL instead of failing the PSO.
