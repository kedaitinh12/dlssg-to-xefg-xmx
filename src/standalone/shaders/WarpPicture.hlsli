// SPDX-License-Identifier: GPL-3.0-or-later
// Frame Warp: a frame, turned to where the mouse points by now, in the picture's own size. For WarpPs.hlsl and src/warp/shaders/HostWarpDraw.hlsl.
#include "WarpTurn.hlsli"
Texture2D<float4> Frame : register(t0);
Texture2D<float> Wide : register(t1); // WarpHold.hlsl
SamplerState Linear : register(s0);
cbuffer Constants : register(b0)
{
    float2 size;
    float2 unused;
    float4 turn;
    float focal;
    float3 unused2;
};

float Held(float2 at) { return smoothstep(0.35, 0.65, Wide.SampleLevel(Linear, at / size, 0)); }

// Catmull-Rom in five bilinear samples, kept to what the four pixels around the place have
float3 Sharp(float2 at)
{
    const float2 whole = floor(at - 0.5) + 0.5, f = at - whole;
    const float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f), w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
    const float2 w12 = w1 + w2, p0 = (whole - 1.0) / size, p3 = (whole + 2.0) / size, p12 = (whole + w2 / w12) / size;
    const float4 middle = float4(Frame.SampleLevel(Linear, p12, 0).rgb, 1.0) * (w12.x * w12.y);
    const float4 sum = middle + float4(Frame.SampleLevel(Linear, float2(p12.x, p0.y), 0).rgb, 1.0) * (w12.x * w0.y) +
        float4(Frame.SampleLevel(Linear, float2(p0.x, p12.y), 0).rgb, 1.0) * (w0.x * w12.y) +
        float4(Frame.SampleLevel(Linear, float2(p3.x, p12.y), 0).rgb, 1.0) * (w3.x * w12.y) +
        float4(Frame.SampleLevel(Linear, float2(p12.x, p3.y), 0).rgb, 1.0) * (w12.x * w3.y);
    const int2 last = int2(size) - 1, a = clamp(int2(whole), 0, last), b = clamp(int2(whole) + 1, 0, last);
    const float3 c0 = Frame.Load(int3(a, 0)).rgb, c1 = Frame.Load(int3(b.x, a.y, 0)).rgb, c2 = Frame.Load(int3(a.x, b.y, 0)).rgb, c3 = Frame.Load(int3(b, 0)).rgb;
    return clamp(sum.rgb / sum.a, min(min(c0, c1), min(c2, c3)), max(max(c0, c1), max(c2, c3)));
}

// at: the middle of a pixel
float4 Picture(float2 at)
{
    const float2 p = at - size * 0.5;
    float2 s = Turned(p, turn, focal) - p;

    // Beyond the edge there is no picture: towards it the frame is stretched instead, more and more of it over a strip that is wide enough for
    // nothing to be folded over
    const float2 room = s > 0.0 ? size - at : at;
    s *= smoothstep(0.0, 1.0, room / max(abs(s) * 4.0, size * 0.12));

    // What is held stays, and isn't taken for what is behind it either
    s *= 1.0 - Held(at);
    float4 color;
    if (dot(s, s) < 1e-4)
        color = Frame.Load(int3(at, 0));
    else
    {
        float share = 1.0;
        [unroll] for (int i = 0; i < 4; ++i)
            if (Held(at + s * share) > 0.5)
                share -= 0.25;
        color = float4(Sharp(at + s * share), 1.0);
    }
    return color;
}
