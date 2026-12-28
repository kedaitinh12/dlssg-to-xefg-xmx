// SPDX-License-Identifier: GPL-3.0-or-later
// What level ground mirrors of the picture. A game doesn't say how smooth its surfaces are, so only what is flat for some pixels around and faces up
// does it, as if it were wet: a floor, a street, still water. Not grass or rubble, which face everywhere, nor walls. Where the game's own roughness was
// found (SsgiRelief.hlsl) that says it instead, for walls, too.
// One way for each pixel and not a random one, so nothing has to be collected over frames, where it would move with the ground and not with what is
// mirrored.
#include "Ssgi.hlsli"
Texture2D<float> Far : register(t0);
Texture2D<float4> Facing : register(t1);
Texture2D<float4> Light : register(t2);
Texture2D<float4> Color : register(t3);
Texture2D<float4> Tilted : register(t4); // with kRelief: SsgiRelief's
RWTexture2D<float4> Mirrored : register(u0); // and how much of it is seen

float2 Pixel(float3 place) { return (place.xy / (place.z * tangent) * 0.5 + 0.5) * float2(size); }

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    Mirrored[id] = float4(0.0, 0.0, 0.0, 0.0);
    const float z = Far.Load(int3(id, 0));
    if (z >= kSky)
        return;
    const float3 facing = Unpack(Facing.Load(int3(id, 0)).xyz);
    float4 tilted = float4(facing, -1.0);
    [branch] if ((flags & kRelief) != 0)
        tilted = Tilted.Load(int3(id, 0));
    const bool known = tilted.w >= 0.0; // how rough it is
    const float up = known ? smoothstep(0.45, 0.25, tilted.w) : smoothstep(0.7, 0.85, -facing.y); // of a camera that looks up or down by less than 45 degrees
    if (up <= 0.0)
        return;

    // Flat: what is around faces the same way. All of that together says more exactly which way it is. A thing that stands there may hide most of it
    float3 normal = facing;
    float same = 0.0;
    [unroll] for (uint i = 0; i < 16; ++i)
    {
        const float turn = float(i) * (kPi / 4.0) + (i < 8 ? 0.0 : kPi / 8.0);
        const int2 at = int2(id) + int2(round(float2(cos(turn), sin(turn)) * (i < 8 ? 4.0 : 10.0)));
        if (any(at < 0) || any(at >= int2(size)) || Far.Load(int3(at, 0)) >= kSky)
            continue;
        const float3 theirs = Unpack(Facing.Load(int3(at, 0)).xyz);
        if (dot(theirs, facing) > 0.98)
        {
            normal += theirs;
            same += 1.0 / 16.0;
        }
    }
    const float flat_ = known ? 1.0 : saturate((same - 0.2) / 0.15);
    if (flat_ <= 0.0)
        return;
    // Relief that is only guessed shall not tear apart what is mirrored
    normal = known ? tilted.xyz : normalize(normalize(normal) + (tilted.xyz - facing) * (tilted.w < -1.5 ? 1.0 : 0.35));
    const float blurred = known ? min(tilted.w * tilted.w * 10.0, 1.0) : blur;

    const float2 middle = float2(id) + 0.5;
    const float3 here = Place(middle, z), view = -normalize(here);
    const float facesEye = saturate(dot(normal, view));
    const float3 away = 2.0 * facesEye * normal - view;
    if (dot(away, facing) < 1e-3) // into the surface itself
        return;

    // The way of the light is a line on the screen, too, and along it 1 / z grows evenly. To the picture's border, or to where it goes in the end
    const float3 end = here + away * (away.z < 0.0 ? min(z * 0.9 / -away.z, z * 1000.0) : z * 1000.0);
    const float2 way = Pixel(end) - middle;
    const float2 room = float2(way.x > 0.0 ? float(size.x) - 0.5 - middle.x : 0.5 - middle.x, way.y > 0.0 ? float(size.y) - 0.5 - middle.y : 0.5 - middle.y);
    const float most_ = min(1.0, min(abs(way.x) > 1e-3 ? room.x / way.x : 1.0, abs(way.y) > 1e-3 ? room.y / way.y : 1.0));
    const float pixels = length(way) * most_;
    if (pixels < 2.0)
        return;
    const float nearness = 1.0 / z, farthest = 1.0 / end.z - nearness;

    const float2 p = float2(id) + 5.588238 * float(frame & 63);
    const float noise = frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
    float before = 0.0, zBefore = z, thereBefore = kSky, hit = -1.0;
    [loop] for (uint s = 0; s <= steps; ++s)
    {
        const float t = max(min((float(s) + noise) / float(steps), 1.0) * most_, 2.0 * most_ / pixels);
        const float is = 1.0 / (nearness + farthest * t), there = Far.Load(int3(middle + way * t, 0));
        // Behind something, and it was not far behind that already, as it is when it goes past at the back of a thing
        [branch] if (there < kSky && is > there && zBefore - there < thickness * there)
        {
            float low = before, high = t;
            [unroll] for (uint k = 0; k < 5; ++k)
            {
                const float half_ = 0.5 * (low + high);
                if (1.0 / (nearness + farthest * half_) > Far.Load(int3(middle + way * half_, 0)))
                    high = half_;
                else
                    low = half_;
            }
            const float surface = Far.Load(int3(middle + way * high, 0));
            if (surface < kSky && 1.0 / (nearness + farthest * high) - surface < thickness * surface)
            {
                hit = high;
                break;
            }
        }
        // Or it went through what was there a look ago and is past its border now: below the upper edge of a wall, with the sky behind that
        [branch] if (thereBefore < kSky && zBefore < thereBefore && is > thereBefore)
        {
            const float through = (1.0 / thereBefore - nearness) / farthest;
            const int3 where_ = int3(middle + way * through, 0);
            const float surface = Far.Load(where_);
            if (surface < kSky && abs(thereBefore - surface) < thickness * surface && dot(Unpack(Facing.Load(where_).xyz), away) < -0.02)
            {
                hit = through;
                break;
            }
        }
        before = t;
        zBefore = is;
        thereBefore = there;
    }

    float3 color;
    float2 at = middle + way * most_;
    [branch] if (hit < 0.0)
    {
        // Nothing on the way: the sky, if the way ends in it and not at the picture's border
        if (most_ < 1.0 || away.z <= 0.0 || Far.Load(int3(at, 0)) < kSky)
            return;
        color = max(Color.Load(int3(at, 0)).rgb, 0.0);
        color = all(isfinite(color)) ? min(color, 60000.0) : float3(0.0, 0.0, 0.0);
        if ((flags & kLinear) == 0)
            color = pow(color, 2.2);
    }
    else
    {
        at = middle + way * hit;
        if (dot(Unpack(Facing.Load(int3(at, 0)).xyz), away) > -0.02) // its back, which isn't in the picture
            return;
        // The farther what is mirrored is, the more a surface that isn't quite smooth blurs it
        const float wide = 1.0 + length(at - middle) * blurred * 0.2;
        const float level = clamp(log2(wide) - 1.0, 0.0, 4.0);
        float3 texels;
        Light.GetDimensions(0, texels.x, texels.y, texels.z);
        float4 sum = float4(0.0, 0.0, 0.0, 0.0);
        [unroll] for (uint j = 0; j < 4; ++j)
        {
            const float2 by = float2(j & 1, j >> 1) - 0.5;
            const float2 inside = clamp(at + by * (wide - 1.0) * 0.7, 0.5, float2(size) - 0.5);
            sum += Light.SampleLevel(Smooth, inside / texels.xy, level);
        }
        if (sum.a < 0.01)
            return;
        color = sum.rgb / sum.a;
    }
    // It ends at the picture's border, and there it goes gradually
    const float2 inward = min(at, float2(size) - at) / float2(size);
    const float seen = saturate(min(inward.x, inward.y) / 0.06);
    // As much as water does
    const float slanted = 1.0 - facesEye, slanted2 = slanted * slanted;
    Mirrored[id] = float4(color, up * flat_ * seen * (0.02 + 0.98 * slanted2 * slanted2 * slanted));
}
