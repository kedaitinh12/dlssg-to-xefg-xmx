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
RWTexture2D<float4> Toward : register(u1); // with kRelief: where the light comes from, see SsgiCompose.hlsl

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
void main(uint2 into : SV_DispatchThreadID)
{
    const bool half_ = (flags & kHalf) != 0;
    if (any(into >= (half_ ? HalfSize() : size)))
        return;
    const uint2 id = half_ ? Looks(into) : into;
    const float z = Far.Load(int3(id, 0));
    if (z >= kSky)
    {
        Found[into] = float4(0.0, 0.0, 0.0, 1.0);
        [branch] if ((flags & kRelief) != 0)
            Toward[into] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    const float2 middle = float2(id) + 0.5;
    const float3 here = Place(middle, z) * 0.9995; // a little nearer, so that a surface doesn't hide itself
    const float3 view = -normalize(here);
    const float3 normal = Unpack(Facing.Load(int3(id, 0)).xyz);
    const float2 noise = Noise(id);
    const float across = radius * float(size.y);
    // One dot in the dark must not light the whole room
    float3 texels;
    Light.GetDimensions(0, texels.x, texels.y, texels.z);
    const float usual = Luma(Light.SampleLevel(Smooth, min(middle, float2(size) - 8.0) / texels.xy, 4.0).rgb) * 16.0 + 1e-4;

    float3 light = float3(0.0, 0.0, 0.0), whence = float3(0.0, 0.0, 0.0);
    float open = 0.0, all_ = 0.0;
    [loop] for (uint s = 0; s < slices; ++s)
    {
        const float turn = (float(s) + noise.x) * kPi / float(slices);
        const float2 way = float2(cos(turn), sin(turn));
        // The plane through the eye that this line on the screen is in
        const float3 along = float3(way, 0.0) - dot(float3(way, 0.0), view) * view;
        const float3 axis = normalize(cross(along, view)), onward3 = normalize(along);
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
            // As far as the picture goes
            const float2 onward = way * float(side);
            const float2 border = float2(abs(onward.x) > 1e-4 ? (onward.x > 0.0 ? float(size.x) - middle.x : middle.x) / abs(onward.x) : 1e6,
                abs(onward.y) > 1e-4 ? (onward.y > 0.0 ? float(size.y) - middle.y : middle.y) / abs(onward.y) : 1e6);
            const float furthest = max(min(across, min(border.x, border.y) - 1.01), 0.0);
            // The look before: at first the surface itself, at its horizon
            float3 placeBefore = here, normalBefore = normal;
            float angleBefore = n + float(side) * kPi * 0.5;
            bool any_ = true;
            [loop] for (uint i = 0; i <= steps; ++i)
            {
                const float t = min((float(i) + noise.y) / float(steps), 1.0);
                const float far = 1.0 + t * sqrt(t) * furthest; // more of them near by
                const float2 at = clamp(middle + onward * far, 0.0, float2(size) - 0.01);
                // The smaller pictures have every second pixel of the ones above, so where it is stays exact
                const uint level = uint(clamp(log2(far) - 3.0, 0.0, 4.0));
                const int2 pixel = int2(min(uint2(at) >> level, (size >> level) - 1));
                const float there = Far.Load(int3(pixel, level));
                if (there >= kSky)
                {
                    any_ = false;
                    continue;
                }
                const int2 whole_ = pixel << level;
                const float3 theirs = Unpack(Facing.Load(int3(whole_, 0)).xyz);
                const float3 place = Place(float2(whole_) + 0.5, there);
                const float3 to = place - here, behind = to - view * thickness * there;
                const float3 toward = to * rsqrt(max(dot(to, to), 1e-12));
                const float faces = -dot(theirs, toward);
                const float front = float(side) * Acos(clamp(dot(toward, view), -1.0, 1.0));
                float from = front, until = float(side) * Acos(clamp(dot(normalize(behind), view), -1.0, 1.0));
                if (any_)
                {
                    // Between two looks there is what both are on, if it is one surface or two that meet: each sees the other in front of itself, in
                    // a corner, or behind, over an edge. Otherwise the second one begins somewhere between them
                    const float3 step_ = place - placeBefore;
                    const float little = length(step_) * 0.02;
                    const float a = dot(normalBefore, step_), b = -dot(theirs, step_);
                    const bool joined = (a > -little && b > -little) || (a < little && b < little);
                    if (joined || faces > 0.05)
                    {
                        const float begins = joined ? angleBefore : lerp(front, angleBefore, 0.75);
                        const float low = min(min(from, until), begins), high = max(max(from, until), begins);
                        from = low;
                        until = high;
                    }
                }
                placeBefore = place;
                normalBefore = theirs;
                angleBefore = front;
                any_ = true;

                // Which sectors that covers
                const float2 angle = clamp(float2(from, until), n - kPi * 0.5, n + kPi * 0.5);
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
                float3 comes = Light.Load(int3(pixel, level)).rgb;
                comes *= min(1.0, usual / max(Luma(comes), 1e-6));
                comes *= saturate(faces * 8.0) * float(countbits(fresh)) / 32.0; // its back is dark
                sum += comes;
                const float middle_ = 0.5 * (angle.x + angle.y);
                const float3 from_ = view * cos(middle_) + onward3 * sin(middle_);
                whence += from_ * (Luma(comes) * weight * whole / max(dot(normal, from_), 0.3));
            }
        }
        light += sum * weight * whole;
        open += (1.0 - float(countbits(covered)) / 32.0) * weight * whole;
        all_ += weight * whole;
    }
    Found[into] = all_ > 0.0 ? float4(light / all_, open / all_) : float4(0.0, 0.0, 0.0, 1.0);
    [branch] if ((flags & kRelief) != 0)
        Toward[into] = all_ > 0.0 ? float4(whence / all_, 0.0) : float4(0.0, 0.0, 0.0, 0.0);
}
