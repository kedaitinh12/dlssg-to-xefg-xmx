// SPDX-License-Identifier: GPL-3.0-or-later
// A frame onto the surface that is shown. Four ways, by EASU, RCAS and MAKO: as it is (or bilinear), scaled up with FSR 1's EASU, sharpened
// with its RCAS, or scaled up by MAKO in one pass. third_party/fsr1 has AMD's FSR 1 (MIT).
Texture2D<float4> Frame : register(t0);
SamplerState Linear : register(s0);
cbuffer Constants : register(b0)
{
    uint4 easu0, easu1, easu2, easu3;
    uint4 rcas;
    float2 toShare; // 1 / the size of what is drawn to
    float sharpness; // MAKO's, 0 to 1
    uint halfFloats;
};

struct Pixel
{
    float4 position : SV_Position;
};

Pixel VSMain(uint id : SV_VertexID)
{
    Pixel p;
    p.position = float4(float2((id << 1) & 2, id & 2) * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return p;
}

#if defined(EASU) || defined(RCAS)
#define A_GPU 1
#define A_HLSL 1
#include "../../../third_party/fsr1/ffx_a.h"
#endif

#ifdef EASU
#define FSR_EASU_F 1
AF4 FsrEasuRF(AF2 p) { return Frame.GatherRed(Linear, p, int2(0, 0)); }
AF4 FsrEasuGF(AF2 p) { return Frame.GatherGreen(Linear, p, int2(0, 0)); }
AF4 FsrEasuBF(AF2 p) { return Frame.GatherBlue(Linear, p, int2(0, 0)); }
#include "../../../third_party/fsr1/ffx_fsr1.h"

float4 PSMain(Pixel p) : SV_Target
{
    AF3 c;
    FsrEasuF(c, AU2(p.position.xy), easu0, easu1, easu2, easu3);
    return float4(c, 1.0);
}
#elif defined(RCAS)
#define FSR_RCAS_F 1
AF4 FsrRcasLoadF(ASU2 p) { return Frame.Load(int3(p, 0)); }
void FsrRcasInputF(inout AF1 r, inout AF1 g, inout AF1 b) {}
#include "../../../third_party/fsr1/ffx_fsr1.h"

float4 PSMain(Pixel p) : SV_Target
{
    AF3 c;
    FsrRcasF(c.r, c.g, c.b, AU2(p.position.xy), rcas);
    return float4(c, 1.0);
}
#elif defined(MAKO)
#include "Mako.hlsli"
float4 PSMain(Pixel p) : SV_Target { return float4(Mako(p.position.xy), 1.0); }
#else
float4 PSMain(Pixel p) : SV_Target
{
    return float4(Frame.SampleLevel(Linear, p.position.xy * toShare, 0).rgb, 1.0);
}
#endif
