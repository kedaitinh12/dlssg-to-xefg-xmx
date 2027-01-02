// SPDX-License-Identifier: GPL-3.0-or-later
// Whether the two pictures have nothing to do with each other: most places are others, and there is another share of each brightness in the picture, which a fast turn of
// the view doesn't change. Or all of it has another color. The test and its limits are Frayxel's (third_party/frayxel, detectCut; MIT, Copyright (c) 2026 shiquc)
#include "VMotion.hlsli"
RWTexture2D<uint> Answer : register(u1);
groupshared int gBins[16];
groupshared float4 gSum[256]; // the brightness that differs, the two parts of the color, and how many places differ

[numthreads(16, 16, 1)]
void main(uint2 p : SV_GroupThreadID, uint lane : SV_GroupIndex)
{
    if (lane < 16)
        gBins[lane] = 0;
    const float2 uv = (p + 0.5) / 16.0;
    const float3 a = Here.SampleLevel(Linear, uv, 0), b = There.SampleLevel(Linear, uv, 0);
    const float off = abs(a.x - b.x);
    gSum[lane] = float4(off, a.yz - b.yz, off > 0.08 ? 1.0 : 0.0);
    GroupMemoryBarrierWithGroupSync();
    InterlockedAdd(gBins[min(uint(a.x * 16.0), 15)], 1);
    InterlockedAdd(gBins[min(uint(b.x * 16.0), 15)], -1);
    [unroll] for (uint by = 128; by > 0; by >>= 1)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane < by)
            gSum[lane] += gSum[lane + by];
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane != 0)
        return;
    int apart = 0;
    [unroll] for (uint i = 0; i < 16; ++i)
        apart += abs(gBins[i]);
    const float4 sum = gSum[0] / 256.0;
    // Red, green and blue, without what they have in common
    const float3 tint = float3(sum.y, 2.0 * sum.z, -sum.y);
    Answer[uint2(0, 0)] = (sum.x > 0.115 && gSum[0].w >= 140.0 && apart >= 108) || max(tint.r, max(tint.g, tint.b)) - min(tint.r, min(tint.g, tint.b)) > 0.32 ? 1 : 0;
}
