// SPDX-License-Identifier: GPL-3.0-or-later
// First of the passes: how far away everything is, which way it faces, and the light that comes from it
#include "Ssgi.hlsli"
Texture2D<float> Depth : register(t0);
Texture2D<float4> Color : register(t1);
RWTexture2D<float> Far : register(u0);
RWTexture2D<float4> Facing : register(u1);
RWTexture2D<float4> Light : register(u2);

float Distance(int2 at)
{
    const float d = Depth.Load(int3(clamp(at, 0, int2(size) - 1), 0));
    const bool sky = (flags & kReversed) != 0 ? !(d > 0.0) : !(d < 1.0);
    const float w = d * depthTo.x + depthTo.y;
    return sky || !(w > 1.0 / kSky) ? kSky : 1.0 / w;
}

// Along one axis, from the side whose three pixels lie on a line: the other one has an edge in it
float3 Along(int2 id, int2 by, float z, float3 here)
{
    const float a1 = Distance(id - by), a2 = Distance(id - by * 2), b1 = Distance(id + by), b2 = Distance(id + by * 2);
    // On a plane 1 / z is what grows evenly over the picture
    const float offA = abs(2.0 / a1 - 1.0 / a2 - 1.0 / z), offB = abs(2.0 / b1 - 1.0 / b2 - 1.0 / z);
    const float2 middle = float2(id) + 0.5;
    return offA < offB ? here - Place(middle - float2(by), a1) : Place(middle + float2(by), b1) - here;
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    const float z = Distance(int2(id));
    float3 n = float3(0.0, 0.0, -1.0);
    if (z < kSky)
    {
        const float3 here = Place(float2(id) + 0.5, z);
        const float3 across = cross(Along(int2(id), int2(0, 1), z, here), Along(int2(id), int2(1, 0), z, here));
        const float length2 = dot(across, across);
        if (length2 > 0.0 && length2 < 1e30)
            n = across * rsqrt(length2);
        if (dot(n, here) > 0.0)
            n = -n;
    }
    float3 c = max(Color.Load(int3(id, 0)).rgb, 0.0);
    c = all(isfinite(c)) ? min(c, 60000.0) : float3(0.0, 0.0, 0.0);
    if ((flags & kLinear) == 0)
        c = pow(c, 2.2);
    Far[id] = z;
    Facing[id] = float4(Pack(n), 0.0);
    Light[id] = z < kSky ? float4(c, 1.0) : float4(0.0, 0.0, 0.0, 0.0); // the sky's light is in the game's own ambient light already
}
