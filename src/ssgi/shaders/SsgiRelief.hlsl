// SPDX-License-Identifier: GPL-3.0-or-later
// Which way the surfaces face with their relief, that the depth doesn't have: joints between bricks, the grain of a floor.
//
// From the game's own normals, where they were found and agree with the depth (SsgiTurn.hlsl). Otherwise it is guessed: what is brighter than what is
// beside it counts as higher. That is right for joints and holes, which are dark, less so for what the sun lights from the side, and wrong for what
// is only painted on. Letters and the borders of shadows differ more than relief does, so great differences count less again.
// The height turns the normal as in "Bump Mapping Unparametrized Surfaces on the GPU" (Mikkelsen 2010).
#include "Ssgi.hlsli"
Texture2D<float> Far : register(t0);
Texture2D<float4> Facing : register(t1);
Texture2D<float4> Light : register(t2);
Texture2D<float4> Given : register(t3);    // Unreal Engine's: a normal in the world
Texture2D<float4> Material : register(t4); // metallic, specular, roughness, and which way of shading
Texture2D<float4> Turned : register(t5);
RWTexture2D<float4> Tilted : register(u0); // and how rough it is. -1: not known, -2: that isn't, but it is the game's own normal

// What a line through a pixel's middle meets of the plane that a pixel is on
float3 OnPlane(float2 pixel, float3 normal, float away)
{
    const float3 way = Place(pixel, 1.0);
    return way * (away / min(dot(normal, way), -1e-3));
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    const float z = Far.Load(int3(id, 0));
    const float3 normal = Unpack(Facing.Load(int3(id, 0)).xyz);
    if (z >= kSky)
    {
        Tilted[id] = float4(normal, -1.0);
        return;
    }
    const float2 middle = float2(id) + 0.5;
    [branch] if ((flags & kOwn) != 0)
    {
        const float4 trust = Turned.Load(int3(3, 0, 0));
        [branch] if (trust.x > 0.6)
        {
            const float rough = (flags & kRough) != 0 ? Material.Load(int3(id, 0)).z : -2.0;
            const float3 theirs = Given.Load(int3(id, 0)).xyz * 2.0 - 1.0;
            const float3 turned = float3(dot(Turned.Load(int3(0, 0, 0)).xyz, theirs), dot(Turned.Load(int3(1, 0, 0)).xyz, theirs), dot(Turned.Load(int3(2, 0, 0)).xyz, theirs));
            const float length2 = dot(turned, turned);
            if (length2 > 0.8 && length2 < 1.2 && dot(turned, normal) > 0.25) // not of another thing, and not of a leaf's other side
            {
                Tilted[id] = float4(normalize(lerp(normal, turned * rsqrt(length2), trust.y)), rough);
                return;
            }
            Tilted[id] = float4(normal, rough);
            return;
        }
    }
    if (relief <= 0.0)
    {
        Tilted[id] = float4(normal, -1.0);
        return;
    }

    const float3 here = Place(middle, z);
    float3 texels;
    Light.GetDimensions(0, texels.x, texels.y, texels.z);
    const float little = Luma(Light.SampleLevel(Smooth, min(middle, float2(size) - 8.0) / texels.xy, 4.0).rgb) * 0.02 + 1e-5; // in the dark there is only noise
    const float own = log2(Luma(Light.Load(int3(id, 0)).rgb) + little);
    // How much brighter it gets with each pixel to the right and down, by the eight around. One that is on another surface counts as this one
    float2 grows = float2(0.0, 0.0);
    [unroll] for (int i = 0; i < 9; ++i)
    {
        const int2 by = int2(i % 3, i / 3) - 1, at = int2(id) + by;
        if (i == 4 || any(at < 0) || any(at >= int2(size)))
            continue;
        const float there = Far.Load(int3(at, 0));
        if (there >= kSky || abs(dot(normal, Place(float2(at) + 0.5, there) - here)) > 0.01 * z)
            continue;
        const float weight = by.x == 0 || by.y == 0 ? 0.25 : 0.125;
        grows += float2(by) * ((log2(Luma(Light.Load(int3(at, 0)).rgb) + little) - own) * weight);
    }
    grows *= exp2(-4.0 * dot(grows, grows));
    // That high, in the size of a pixel there
    const float high = relief * 2.0 * z * 2.0 * tangent.y / float(size.y), away = dot(normal, here);
    const float3 right = OnPlane(middle + float2(1.0, 0.0), normal, away) - here, down = OnPlane(middle + float2(0.0, 1.0), normal, away) - here;
    const float3 a = cross(down, normal), b = cross(normal, right);
    const float turns = dot(right, a);
    const float3 slope = (a * grows.x + b * grows.y) * (turns < 0.0 ? -high : high);
    const float3 tilted = normal * abs(turns) - slope;
    const float length2 = dot(tilted, tilted);
    Tilted[id] = float4(length2 > 0.0 && length2 < 1e30 ? tilted * rsqrt(length2) : normal, -1.0);
}
