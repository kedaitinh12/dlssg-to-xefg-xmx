// SPDX-License-Identifier: GPL-3.0-or-later
// MAKO's spatial scaler: a sharpened cubic over 4x4 pixels, held between the four nearest and eased towards bilinear where it would ring, then
// sharpened by the contrast around. From engine/mako-render/src/shaders/spatial_scaling.comp of github.com/eugeniosegala/MAKO (commit a77e578,
// Copyright (C) 2025-2026 Eugenio Segala and contributors, GPL-3.0-or-later) with Longshot's limits for light past 1
// (gpu/vk/shaders/mako_scale.comp, GPL-3.0-or-later). Changed here: half floats are linear light, so they're worked on as their square root,
// which takes a load per pixel instead of filtered samples, and colours outside Rec. 709 stay (they're negative there).

float Luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
float Top(float3 c) { return max(c.r, max(c.g, c.b)); }

float3 Texel(int2 at, int2 last)
{
    float3 c = Frame.Load(int3(clamp(at, int2(0, 0), last), 0)).rgb;
    if (halfFloats == 0)
        return c;
    c = (asuint(c) & 0x7FFFFFFFu) > 0x7F800000u ? 0.0 : clamp(c, -65000.0, 65000.0); // not a number
    return sign(c) * sqrt(abs(c));
}

// Catmull-Rom has a tension of 0.5. More of it is crisper, and the limits below keep the halos away
float4 Weights(float f)
{
    const float f2 = f * f, f3 = f2 * f, tension = 0.8;
    return float4(tension * (-f + 2.0 * f2 - f3), 1.0 + (tension - 3.0) * f2 + (2.0 - tension) * f3,
        tension * f + (3.0 - 2.0 * tension) * f2 + (tension - 2.0) * f3, tension * (-f2 + f3));
}

float3 Mako(float2 pixel)
{
    uint2 size;
    Frame.GetDimensions(size.x, size.y);
    const int2 last = int2(size) - 1;
    const float2 from = floor(pixel) * asfloat(easu0.xy) + asfloat(easu0.zw); // EASU's constants: the pixel's place in the frame
    const int2 base = int2(floor(from));
    const float2 f = from - floor(from);
    const float4 wx = Weights(f.x), wy = Weights(f.y);

    float3 near4[4], cubic = 0.0;
    [unroll] for (int y = 0; y < 4; ++y)
    {
        [unroll] for (int x = 0; x < 4; ++x)
        {
            const float3 c = Texel(base + int2(x - 1, y - 1), last);
            cubic += c * (wx[x] * wy[y]);
            if (x > 0 && x < 3 && y > 0 && y < 3)
                near4[(y - 1) * 2 + x - 1] = c;
        }
    }
    const float3 a = near4[0], b = near4[1], c = near4[2], d = near4[3];
    const float3 bilinear = lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
    const float3 low = min(min(a, b), min(c, d)), high = max(max(a, b), max(c, d));
    cubic = clamp(cubic, low, high);

    // What 1 stands for around the pixel: 1, or the brightest of the four nearest past it
    const float range = max(1.0, Top(high));
    const float la = Luma(a), lb = Luma(b), lc = Luma(c), ld = Luma(d);
    const float contrast = (max(max(la, lb), max(lc, ld)) - min(min(la, lb), min(lc, ld))) / range;
    const float ringing = smoothstep(0.06, 0.30, contrast);
    const float3 plain = lerp(cubic, bilinear, ringing * 0.22);

    const float3 average = 0.25 * (a + b + c + d);
    const float across = (abs(lb - la) + abs(ld - lc)) / range, down = (abs(lc - la) + abs(ld - lb)) / range;
    const float edge = abs(across - down) / (across + down + 0.0001);
    const float3 sharp = plain + (plain - average) * (3.0 * sharpness * lerp(0.18, 0.32, edge) * lerp(1.0, 0.55, ringing));

    // Scaled with the contrast, and never past the brightest around: that would be a halo around text
    const float envelope = range * 3.0 * (0.02 + contrast * 0.08);
    const float3 result = clamp(clamp(sharp, low - envelope, high + envelope), min(low, 0.0), max(high, 1.0));
    return halfFloats != 0 ? result * abs(result) : result;
}
