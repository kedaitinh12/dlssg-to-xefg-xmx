// SPDX-License-Identifier: GPL-3.0-or-later
// FSR 1's sharpening (RCAS, third_party/fsr1, MIT) over what an upscaler made, before the game goes on with it (front/UpscalerSharpen.cpp).
Texture2D<float4> Upscaled : register(t0);
RWTexture2D<float4> Sharp : register(u0);
cbuffer Constants : register(b0)
{
    uint4 rcas;
    uint2 size;
    uint linearLight; // values over 1, which RCAS doesn't take: they go through a curve for it and back
    uint unused;
};

#define A_GPU 1
#define A_HLSL 1
#include "../../../third_party/fsr1/ffx_a.h"
#define FSR_RCAS_F 1
AF4 FsrRcasLoadF(ASU2 p)
{
    AF4 c = Upscaled.Load(int3(clamp(p, 0, int2(size) - 1), 0));
    if (linearLight != 0)
    {
        c.rgb = max(c.rgb, 0.0);
        c.rgb /= max(c.r, max(c.g, c.b)) + 1.0;
    }
    return c;
}
void FsrRcasInputF(inout AF1 r, inout AF1 g, inout AF1 b) {}
#include "../../../third_party/fsr1/ffx_fsr1.h"

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    AF3 c;
    FsrRcasF(c.r, c.g, c.b, id, rcas);
    if (linearLight != 0)
        c /= max(1.0 / 32768.0, 1.0 - max(c.r, max(c.g, c.b)));
    Sharp[id] = float4(c, Upscaled.Load(int3(id, 0)).a);
}
