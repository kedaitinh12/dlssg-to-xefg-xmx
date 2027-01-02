// SPDX-License-Identifier: GPL-3.0-or-later
// Vectors that were found already, in the place of Frayxel's search. Where the two pictures have nothing to do with each other there are none
#include "FrayxelOwn.hlsli" // Older is the cut's texel here
RWTexture2D<float4> Taken : register(u1);

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= (size + 3) / 4))
        return;
    const float4 v = Vectors[id];
    Taken[id] = Older[uint2(0, 0)].x != 0.0 ? kCut : all(isfinite(v)) ? v : 0.0;
}
