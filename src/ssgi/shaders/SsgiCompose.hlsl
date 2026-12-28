// SPDX-License-Identifier: GPL-3.0-or-later
// Last of the passes: the picture with the light, the shade and what is mirrored
#include "Ssgi.hlsli"
Texture2D<float4> Color : register(t0);
Texture2D<float4> Found : register(t1);
Texture2D<float> Far : register(t2);
Texture2D<float4> Mirrored : register(t3);
RWTexture2D<float4> Out : register(u0);

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    const float4 is = Color.Load(int3(id, 0));
    float4 found = float4(0.0, 0.0, 0.0, 1.0), mirrored = float4(0.0, 0.0, 0.0, 0.0);
    if ((flags & kBounce) != 0)
        found = Found.Load(int3(id, 0));
    if ((flags & kMirrors) != 0)
        mirrored = Mirrored.Load(int3(id, 0));
    const bool sky = Far.Load(int3(id, 0)) >= kSky;
    float3 c = is.rgb;
    if ((flags & kLinear) == 0)
        c = pow(max(c, 0.0), 2.2);
    if (show == 1)
        c = found.aaa;
    else if (show == 2)
        c = found.rgb;
    else if (show == 3)
        c = mirrored.a > 0.0 ? mirrored.rgb : float3(0.0, 0.0, 0.0);
    else if (!sky)
    {
        // What the surface sends back of the light isn't known. Its hue is the picture's
        const float strongest = max(max(c.r, c.g), c.b);
        const float3 surface = strongest > 1e-5 ? lerp(float3(1.0, 1.0, 1.0), max(c, 0.0) / strongest, 0.7) * 0.5 : float3(0.5, 0.5, 0.5);
        c = c * lerp(1.0, found.a, shade) + surface * found.rgb * light;
        c = lerp(c, mirrored.rgb, min(mirrored.a * mirrors, 0.9));
    }
    if ((flags & kLinear) == 0)
        c = pow(max(c, 0.0), 1.0 / 2.2);
    Out[id] = float4(all(isfinite(c)) ? c : is.rgb, show == 3 ? mirrored.a : is.a); // how much of it is mirrored, for tests/ssgi
}
