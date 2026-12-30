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
// Its own is up to 0.3 % too small. Of a value near 1, which is a bright one behind the curve, that leaves far less: 24 % of 100, 6 % of 20
#define APrxMedRcpF1(a) rcp(a)
#define FSR_RCAS_F 1
static AF3 brightest = 0.0; // of the five points, each of red, green and blue by itself
AF4 FsrRcasLoadF(ASU2 p)
{
    AF4 c = Upscaled.Load(int3(clamp(p, 0, int2(size) - 1), 0));
    if (linearLight != 0)
    {
        // Red, green and blue each have a curve of their own. One by the brightest of the three has a kink where two are equally bright, and RCAS
        // takes that for an edge
        c.rgb = max(c.rgb, 0.0);
        brightest = max(brightest, c.rgb);
        c.rgb /= c.rgb + 1.0;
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
    // Up to 1 behind the curve is up to everything on the way back, so a bright point has a limit by what is there
    if (linearLight != 0)
        c = min(max(c, 0.0) / max(1.0 / 32768.0, 1.0 - c), brightest * (5.0 / 3.0));
    Sharp[id] = float4(c, Upscaled.Load(int3(id, 0)).a);
}
