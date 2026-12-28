// SPDX-License-Identifier: GPL-3.0-or-later
// What light comes to a pixel from the others, and how much of the sky above it they hide.
//
// After "Screen Space Indirect Lighting with Visibility Bitmask" (Therrien, Levesque, Gilet 2023): the half circle above a point is cut into 32
// sectors, each thing on the way covers some of them, from its front to its back, and only what covers a sector first gives light through it. Here
// each sector has the same share of the light that a matt surface gets, by the integral of "Practical Realtime Strategies for Accurate Indirect
// Occlusion" (Jimenez et al. 2016). So a count of sectors is the light, without another cosine.
#include "Ssgi.hlsli"
Texture2D<float> Far : register(t0);
Texture2D<float4> Facing : register(t1);
Texture2D<float4> Light : register(t2);
RWTexture2D<float4> Found : register(u0); // the light, and what is seen of the sky

// Evenly spread over neighbours, and over frames
float2 Noise(uint2 id)
{
    const float2 p = float2(id) + 5.588238 * float(frame & 63);
    const float a = frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
    const float b = frac(52.9829189 * frac(dot(p + 47.13, float2(0.00583715, 0.06711056))));
    return float2(a, b);
}

float Acos(float x) // within 0.0003 or so, for -1 to 1
{
    const float a = abs(x);
    const float y = sqrt(max(1.0 - a, 0.0)) * (1.5707288 + a * (-0.2121144 + a * (0.0742610 - 0.0187293 * a)));
    return x < 0.0 ? kPi - y : y;
}

// The share of a matt surface's light between the way to the eye and an angle from it, in a plane where the surface's normal is n away from that way
float Up(float angle, float n)
{
    const float f = 0.25 * (cos(n) - cos(2.0 * angle - n)) + 0.5 * angle * sin(n);
    return angle < 0.0 ? -f : f;
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    const float z = Far.Load(int3(id, 0));
    if (z >= kSky)
    {
        Found[id] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    const float2 middle = float2(id) + 0.5;
    const float3 here = Place(middle, z) * 0.9995; // a little nearer, so that a surface doesn't hide itself
    const float3 view = -normalize(here);
    const float3 normal = Unpack(Facing.Load(int3(id, 0)).xyz);
    const float2 noise = Noise(id);
    const float across = radius * float(size.y);
    // One dot in the dark must not light the whole room
    const float usual = Luma(Light.SampleLevel(Smooth, middle / float2(size), 4.0).rgb) * 16.0 + 1e-4;

    float3 light = float3(0.0, 0.0, 0.0);
    float open = 0.0, all_ = 0.0;
    [loop] for (uint s = 0; s < slices; ++s)
    {
        const float turn = (float(s) + noise.x) * kPi / float(slices);
        const float2 way = float2(cos(turn), sin(turn));
        // The plane through the eye that this line on the screen is in
        const float3 along = float3(way, 0.0) - dot(float3(way, 0.0), view) * view;
        const float3 axis = normalize(cross(along, view));
        const float3 flat = normal - axis * dot(normal, axis);
        const float weight = length(flat);
        if (weight < 1e-3)
            continue;
        const float n = (dot(along, flat) < 0.0 ? -1.0 : 1.0) * Acos(clamp(dot(flat, view) / weight, -1.0, 1.0));
        const float first = Up(n - kPi * 0.5, n), whole = Up(n + kPi * 0.5, n) - first;
        uint covered = 0;
        float3 sum = float3(0.0, 0.0, 0.0);
        [unroll] for (int side = -1; side <= 1; side += 2)
        {
            [loop] for (uint i = 0; i < steps; ++i)
            {
                const float t = (float(i) + noise.y) / float(steps);
                const float far = 1.0 + t * t * across; // most of them near by
                const float2 at = middle + way * far * float(side);
                if (any(at < 0.0) || any(at >= float2(size)))
                    break;
                const float level = clamp(log2(far) - 3.5, 0.0, 4.0);
                const float there = Far.SampleLevel(Nearest, at / float2(size), floor(level + 0.5));
                if (there >= kSky)
                    continue;
                const float2 exact = level < 0.5 ? floor(at) + 0.5 : at;
                const float3 place = Place(exact, there);
                const float3 to = place - here, behind = to - view * thickness * there;
                const float reach2 = dot(to, to);
                const float3 toward = to * rsqrt(max(reach2, 1e-12));
                // Which sectors it covers, from its front to its back
                float2 angle = float(side) * float2(Acos(clamp(dot(toward, view), -1.0, 1.0)), Acos(clamp(dot(normalize(behind), view), -1.0, 1.0)));
                angle = clamp(angle, n - kPi * 0.5, n + kPi * 0.5);
                float2 share = saturate((float2(Up(angle.x, n), Up(angle.y, n)) - first) / whole);
                share = float2(min(share.x, share.y), max(share.x, share.y)) * 32.0;
                const uint begin = uint(share.x + 0.5), end = uint(share.y + 0.5);
                if (end <= begin)
                    continue;
                const uint mask = (end - begin >= 32 ? 0xFFFFFFFF : ((1u << (end - begin)) - 1u)) << begin;
                const uint fresh = mask & ~covered;
                covered |= mask;
                if (fresh == 0)
                    continue;
                float3 comes = Light.SampleLevel(Smooth, at / float2(size), level).rgb;
                comes *= min(1.0, usual / max(Luma(comes), 1e-6));
                const float3 theirs = Unpack(Facing.SampleLevel(Nearest, at / float2(size), 0.0).xyz);
                sum += comes * (saturate(-dot(theirs, toward) * 8.0) * float(countbits(fresh)) / 32.0); // its back is dark
            }
        }
        light += sum * weight * whole;
        open += (1.0 - float(countbits(covered)) / 32.0) * weight * whole;
        all_ += weight * whole;
    }
    Found[id] = all_ > 0.0 ? float4(light / all_, open / all_) : float4(0.0, 0.0, 0.0, 1.0);
}
