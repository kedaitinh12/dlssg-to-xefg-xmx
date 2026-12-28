// SPDX-License-Identifier: GPL-3.0-or-later
// Smaller pictures of the distance and the light, for the looks that go far
#include "Ssgi.hlsli"
Texture2D<float> FarAbove : register(t0);
Texture2D<float4> LightAbove : register(t1);
RWTexture2D<float> Far : register(u0);
RWTexture2D<float4> Light : register(u1);

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    uint2 above, here;
    FarAbove.GetDimensions(above.x, above.y);
    Far.GetDimensions(here.x, here.y);
    if (any(id >= here))
        return;
    // One of the four, a different one from pixel to pixel: a distance between two things is a place where nothing is
    const uint pick = (id.x + id.y * 2 + reach) & 3;
    float z = FarAbove.Load(int3(min(id * 2 + uint2(pick & 1, pick >> 1), above - 1), 0));
    float3 sum = float3(0.0, 0.0, 0.0);
    [unroll] for (uint i = 0; i < 4; ++i)
        sum += LightAbove.Load(int3(min(id * 2 + uint2(i & 1, i >> 1), above - 1), 0)).rgb;
    Far[id] = z;
    Light[id] = float4(sum * 0.25, 1.0);
}
