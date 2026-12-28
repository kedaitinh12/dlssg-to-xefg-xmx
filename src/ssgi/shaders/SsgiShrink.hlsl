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
    // The textures may be larger than the picture
    const uint2 above = max(size >> (reach - 1), 1), here = max(size >> reach, 1);
    if (any(id >= here))
        return;
    // One of the four and always the same, so that it is known where it was. A distance between two things is a place where nothing is
    const float z = FarAbove.Load(int3(id * 2, 0));
    float3 sum = float3(0.0, 0.0, 0.0);
    [unroll] for (uint i = 0; i < 4; ++i)
        sum += LightAbove.Load(int3(min(id * 2 + uint2(i & 1, i >> 1), above - 1), 0)).rgb;
    Far[id] = z;
    Light[id] = float4(sum * 0.25, 1.0);
}
