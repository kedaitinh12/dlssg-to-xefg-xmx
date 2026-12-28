// SPDX-License-Identifier: GPL-3.0-or-later
// Evens out what is left of the noise, along surfaces and not over their edges
#include "Ssgi.hlsli"
Texture2D<float4> In : register(t0);
Texture2D<float> Far : register(t1);
Texture2D<float4> Facing : register(t2);
Texture2D<float4> TowardIn : register(t3); // with kRelief
RWTexture2D<float4> Out : register(u0);
RWTexture2D<float4> TowardOut : register(u1);

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    const float z = Far.Load(int3(id, 0));
    const float4 own = In.Load(int3(id, 0));
    const bool relief_ = (flags & kRelief) != 0;
    float3 toward = float3(0.0, 0.0, 0.0);
    [branch] if (relief_)
        toward = TowardIn.Load(int3(id, 0)).xyz * 4.0;
    if (z >= kSky)
    {
        Out[id] = own;
        [branch] if (relief_)
            TowardOut[id] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    const float3 here = Place(float2(id) + 0.5, z);
    const float3 normal = Unpack(Facing.Load(int3(id, 0)).xyz);
    float4 sum = own * 4.0;
    float count = 4.0;
    [unroll] for (int i = 0; i < 9; ++i)
    {
        if (i == 4)
            continue;
        const int2 by = int2(i % 3, i / 3) - 1;
        const int2 at = int2(id) + by * int(reach);
        if (any(at < 0) || any(at >= int2(size)))
            continue;
        const float there = Far.Load(int3(at, 0));
        const float off = abs(dot(normal, Place(float2(at) + 0.5, there) - here)) / (z * 0.01); // from the plane that this pixel is on
        const float turned = saturate(dot(normal, Unpack(Facing.Load(int3(at, 0)).xyz)) * 4.0 - 3.0);
        const float w = (by.x == 0 || by.y == 0 ? 2.0 : 1.0) * exp2(-off) * turned;
        sum += In.Load(int3(at, 0)) * w;
        [branch] if (relief_)
            toward += TowardIn.Load(int3(at, 0)).xyz * w;
        count += w;
    }
    Out[id] = sum / count;
    [branch] if (relief_)
        TowardOut[id] = float4(toward / count, 0.0);
}
