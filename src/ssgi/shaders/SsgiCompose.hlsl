// SPDX-License-Identifier: GPL-3.0-or-later
// Last of the passes: the picture with the light, the shade and what is mirrored
#include "Ssgi.hlsli"
Texture2D<float4> Color : register(t0);
Texture2D<float4> Found : register(t1);
Texture2D<float> Far : register(t2);
Texture2D<float4> Mirrored : register(t3);
Texture2D<float4> Facing : register(t4);
Texture2D<float4> Tilted : register(t5); // with kRelief: SsgiRelief's
Texture2D<float4> Toward : register(t6);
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
    // The light was looked for and evened out along the surface without its relief, which would be lost in that. Of what comes from each way, though, a
    // surface gets as much more as it is turned to it: Toward is the sum of the ways, each times the light from there, so that its share along a
    // normal is the light that comes to it. What would come from below the surface's own horizon then isn't counted out, hence the 0.85
    [branch] if ((flags & kBounce) != 0 && (flags & kRelief) != 0)
    {
        const float3 toward = Toward.Load(int3(id, 0)).xyz;
        const float level = dot(toward, Unpack(Facing.Load(int3(id, 0)).xyz)), tilted = dot(toward, Tilted.Load(int3(id, 0)).xyz);
        if (level > 1e-6)
            found.rgb *= lerp(1.0, clamp(tilted / level, 0.0, 3.0), 0.85);
    }
    if ((flags & kMirrors) != 0)
        mirrored = Mirrored.Load(int3(id, 0));
    const float away = Far.Load(int3(id, 0));
    const bool sky = away >= kSky;
    float3 c = is.rgb;
    if ((flags & kLinear) == 0)
        c = pow(max(c, 0.0), 2.2);
    if (show == 1)
        c = found.aaa;
    else if (show == 2)
        c = found.rgb;
    else if (show == 3)
        c = mirrored.a > 0.0 ? mirrored.rgb : float3(0.0, 0.0, 0.0);
    else if (show == 4)
        c = sky ? float3(0.0, 0.0, 0.0) : Pack((flags & kRelief) != 0 ? Tilted.Load(int3(id, 0)).xyz : Unpack(Facing.Load(int3(id, 0)).xyz));
    else if (!sky)
    {
        // What the surface sends back of the light isn't known. Its hue is the picture's
        const float strongest = max(max(c.r, c.g), c.b);
        const float3 surface = strongest > 1e-5 ? lerp(float3(1.0, 1.0, 1.0), max(c, 0.0) / strongest, 0.7) * 0.5 : float3(0.5, 0.5, 0.5);
        // The three that follow are after aocompose.hlsl of DittoSR (MIT, Copyright (c) 2026 Vancete, third_party/dittosr/LICENSE).
        // Fog has the light and the depth of what is behind it: in the distance there is less of all of this, and at twice of where that begins none
        const float here = fadeFrom > 0.0 ? 1.0 - smoothstep(fadeFrom, 2.0 * fadeFrom, away) : 1.0;
        // What is bright by itself, or in the sun, has little of the light that corners lack
        const float dim = bright > 0.0 ? 1.0 - smoothstep(0.55, 0.9, pow(max(Luma(c), 0.0), 1.0 / 2.2)) : 1.0;
        float3 gets = surface * found.rgb * light * here;
        if (ceiling > 0.0)
        {
            // As it is while it's little, and never above so many times the surface's own: something dark beside a bright floor isn't veiled by it
            const float3 top = ceiling * max(c, 0.0) + 1e-6;
            gets = top * (1.0 - exp(-gets / top));
        }
        c = c * lerp(1.0, found.a, shade * here * dim) + gets;
        c = lerp(c, mirrored.rgb, min(mirrored.a * mirrors, 0.9) * here);
    }
    if ((flags & kLinear) == 0)
        c = pow(max(c, 0.0), 1.0 / 2.2);
    Out[id] = float4(all(isfinite(c)) ? c : is.rgb, show == 3 ? mirrored.a : is.a); // how much of it is mirrored, for tests/ssgi
}
