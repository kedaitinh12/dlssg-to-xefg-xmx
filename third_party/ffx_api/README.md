# FidelityFX API headers

`ffx_api.h`, `ffx_api_types.h`, `dx12/ffx_api_dx12.h`, `ffx_upscale.h` and `ffx_denoiser.h` of the **AMD FidelityFX SDK** (`Kits/FidelityFX`, commit `7539ae8`, Copyright (C)
2026 Advanced Micro Devices, Inc., MIT, the text is at the top of each file). As they are, but for line ends. The standalone calls FSR's dll through
them (`src/standalone/front/UpscalerFsr.cpp`), and ray reconstruction its denoiser (`src/rr/RayReconstruction.cpp`); the dlls themselves aren't here.
