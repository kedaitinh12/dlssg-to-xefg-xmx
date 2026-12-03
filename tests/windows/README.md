# Standalone Windows / Wine D3D12 FG Harness (`fg_switch_harness`)

Inspired by Darner's `upscaler-check --present` probe. Runs `dlssg_to_xefg_intel_is_better.dll` directly on a real D3D12 device with stand-in 1920x1080 color/HUD-less/depth/motion-vector textures, without launching a full game.

## Build (Windows x64 MSVC Developer Prompt)
```powershell
cl /std:c++20 /EHsc /O2 /W3 fg_switch_harness.cpp d3d12.lib dxgi.lib /Fe:fg_switch_harness.exe
```

## Run (Windows or Linux Wine/Proton)
```powershell
.\fg_switch_harness.exe --dll path\to\dlssg_to_xefg_intel_is_better.dll --frames 90 --gen 2 --queue compute
```

## What it validates
- D3D12 device creation + Shader Model 6.6 capability readout.
- `NVSDK_NGX_D3D12_Init` -> `CreateFeature(FrameGeneration)` -> multi-frame `EvaluateFeature` loop on COMPUTE or DIRECT queue.
- Detects GPU fence timeouts (5s) and `DXGI_ERROR_DEVICE_REMOVED` immediately per frame.
- Verifies clean `ReleaseFeature` -> GPU drain -> `NVSDK_NGX_D3D12_Shutdown1` exit (code `0`, no `0x40000015` / `0xC0000409`).
