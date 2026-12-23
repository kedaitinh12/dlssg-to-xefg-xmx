// SPDX-License-Identifier: GPL-3.0-or-later
// Based on Valarck82/Delta-FG Build 64 (kernels/DeltaSplat.comp, GPL-3.0) and Codex's single-column splat.
// D3D12 motion vector splat for inverted depth (4004B) or standard depth (4000B, -DSTANDARD_DEPTH) -> cs_6_4.
// Writes a 2-cell column per vector into root UAV u12 (stride outSize.x + 1, two planes of uint).

#include "DeltaMotionMap.hlsli"

cbuffer SplatParams : register(b0)
{
    uint2 inSize;
    uint2 outSize;
    float2 scale;
    int2 vectorBase;
    int2 depthBase;
    uint2 pad0;
};

Texture2D<float2> motion : register(t0);
Texture2D<float> depths : register(t1);
RWByteAddressBuffer splat : register(u12);

// XeFG's float to half: ties away from zero, and everything past the largest finite half becomes NaN's word.
uint halfBits(float v)
{
    const uint a = asuint(v) + 4096u;
    const uint e = (a >> 23u) & 255u;
    const uint m = a & 0x7FFFFFu;
    const uint h = (e > 112u)
        ? (((a >> 13u) + 16384u) & 32767u)
        : ((e >= 102u) ? ((((m + 8384512u) >> ((125u - e) & 31u)) + 1u) >> 1u) : 0u);
    return ((a >> 16u) & 32768u) | ((e > 143u) ? 32767u : h);
}

void putCell(int2 cell, uint2 words)
{
    const uint row = outSize.x + 1u;
    const uint i = uint(cell.y) * row + uint(cell.x);
    splat.InterlockedMax(i * 4u, words.x);
    splat.InterlockedMax((i + row * outSize.y) * 4u, words.y);
}

[RootSignature(DELTA_OPTICAL_SPLAT_ROOT_SIG)]
[numthreads(16, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const int2 id = int2(dispatchThreadId.xy);
    const int2 size = int2(outSize);
    if (any(id >= size))
        return;

    const float2 raw = motion.Load(int3(id + vectorBase, 0)).xy;
    if (((asuint(raw.x) & 0x7F800000u) == 0x7F800000u) ||
        ((asuint(raw.y) & 0x7F800000u) == 0x7F800000u))
        return;

    precise const float2 v = raw * scale;
    const int2 at = id + int2(floor(v + 0.5f));
    if (any(at < int2(-1, -1)) || any(at >= size))
        return;

#ifdef STANDARD_DEPTH
    precise const float depth = 1.0f - depths.Load(int3(id + depthBase, 0));
#else
    precise const float nearer = 1.0f - depths.Load(int3(id + depthBase, 0));
    precise const float depth = 1.0f - nearer;
#endif

    const uint depthBits = 0x80000000u | (min(uint(depth * 32767.0f), 32767u) << 16u);
    const uint2 words = uint2(halfBits(v.x), halfBits(v.y)) | depthBits;
    putCell(int2(at.x + 1, max(at.y, 0)), words);
    putCell(int2(at.x + 1, min(at.y + 1, size.y - 1)), words);
}
