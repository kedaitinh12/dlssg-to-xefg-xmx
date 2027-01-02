// SPDX-License-Identifier: GPL-3.0-or-later
// The next smaller size
#include "VMotion.hlsli"
RWTexture2D<unorm float4> Light : register(u1);

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    float3 c = 0.0;
    [unroll] for (uint i = 0; i < 4; ++i)
        c += 0.25 * HereAt(float2(id) + 0.5 * kCorner[i]);
    Light[id] = float4(c, 1.0);
}
