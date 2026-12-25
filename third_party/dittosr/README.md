# DittoSR

The upscaler of **DittoSR** (https://github.com/Vancete/DittoSR, commit `fa2b9ed`, Copyright (c) 2026 Vancete, MIT, see `LICENSE`): its convert,
motion and upscale passes as they are, and `constants.h`, which holds their constants and the settings that fill them. `convert.hlsl` comes from
Snapdragon GSR 2 (Qualcomm, BSD 3-Clause, `LICENSE-snapdragon-gsr.txt`).

What runs them in the standalone is `src/standalone/front/UpscalerDitto.cpp`. Not here: the rest of DittoSR (its sharpening pass, Relight, frame
generation, its Direct3D 11 and Vulkan sides, and the dlls that stand in for other upscalers).
