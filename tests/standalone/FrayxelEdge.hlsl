// SPDX-License-Identifier: GPL-3.0-or-later
// Where Frayxel says that a place is outside of the picture, at each of its four edges, and when it mends one: asked of its shader itself, with the
// defines that the frames have. After tests/edge_precision.hlsl of Frayxel (shiquc, MIT, Copyright (c) 2026 shiquc)
#define FX_FLOW_ONLY 1
#include "../../src/standalone/shaders/Frayxel.hlsli"

[numthreads(8, 4, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    // How far inside of the picture. Two of them are what one graphics card's rounding left of 0
    const float inside[8] = { -0.25, -0.001, -2.38418579e-7, -5.96046448e-8, 0.0, 0.00005, 0.001, 0.25 };
    const float d = inside[id.x];
    const float2 p = id.y == 0 ? float2(d, 10.0) : id.y == 1 ? float2(10.0, d) : id.y == 2 ? float2(size.x - 1 - d, 10.0) : float2(10.0, size.y - 1 - d);
    const float3 raw = float3(0.125, 0.5, 0.875), off = id.x < 4 ? float3(0.0, 0.0, 1.1920929e-7) : float3(0.0, 0.001, 0.0);
    outputImage[id] = float4(outside(p), insideForReplacement(p), needsBorderRepair(raw + off, raw, raw), needsBorderRepair(raw, raw - off, raw));
}
