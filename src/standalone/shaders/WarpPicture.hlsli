// SPDX-License-Identifier: GPL-3.0-or-later
// Frame Warp: a frame, turned to where the mouse points by now, in the picture's own size. For WarpPs.hlsl and src/warp/shaders/HostWarpDraw.hlsl.
#include "WarpTurn.hlsli"
Texture2D<float4> Frame : register(t0);
Texture2D<float> Wide : register(t1); // WarpHold.hlsl
Texture2D<float4> Newer : register(t2); // the game's own pictures, that the frame is between
Texture2D<float4> Older : register(t3);
SamplerState Linear : register(s0);
cbuffer Constants : register(b0)
{
    float2 size;
    float2 real;    // whether there are those two. 2: without the interface
    float4 turn;
    float focal;
    float3 rim;     // how the picture gets darker towards its corners: Rim in src/warp/WarpPolicy.h
    float4 toNewer; // from the frame's view to theirs, for Turned()
    float4 toOlder;
    float4 beyond;  // the pixels that they have past the frame's edges: to the left, above, to the right, below
#ifdef REMEMBERS
    float4 seen[3]; // SeenBefore::Has::view in src/warp/WarpPolicy.h, its rows. w: the stamps that count, from the first to the second
#endif
};
#ifdef REMEMBERS
Texture2D<float4> Before : register(t4); // the scene by direction. a: the picture's stamp
#include "../../warp/shaders/HostWarpSquare.hlsli"
#endif

// The logarithm of what a game that darkens the rim of its picture took from a place
float Taken(float2 at) { const float2 p = at - size * 0.5; const float r = min(dot(p, p) * 4.0 / dot(size, size), 1.2); return (rim.x + (rim.y + rim.z * r) * r) * r; }
// For what is seen at one place and shown at another
float Back(float2 seen, float2 shown) { return any(rim != 0.0) ? exp(clamp(Taken(seen) - Taken(shown), -1.0, 1.0)) : 1.0; }

bool Inside(float2 at) { return all(at >= kRim + 0.5) && all(at <= size - kRim - 0.5); }
float Held(float2 at) { return all(at >= 0.0) && all(at <= size) ? smoothstep(0.35, 0.65, Wide.SampleLevel(Linear, at / size, 0)) : 0.0; }

// What the game's own pictures have at a place of the frame, or past its edge. a = 0: nothing, or the interface is there. hidden: the place is behind
// what is held, and a picture without the interface still has a weapon
float4 Real(float2 at, bool hidden)
{
    const float2 p = at - size * 0.5;
    const float2 a = Turned(p, toNewer, focal) + size * 0.5, b = Turned(p, toOlder, focal) + size * 0.5;
    if (real.x != 0.0 && Inside(a) && ((real.x > 1.5 && !hidden) || Held(a) < 0.5))
        return float4(Newer.SampleLevel(Linear, a / size, 0).rgb * Back(a, at), 1.0);
    if (real.y != 0.0 && Inside(b) && ((real.y > 1.5 && !hidden) || Held(b) < 0.5))
        return float4(Older.SampleLevel(Linear, b / size, 0).rgb * Back(b, at), 1.0);
#ifdef REMEMBERS
    if (!hidden && seen[0].w != 0.0)
    {
        const float3 v = float3(p, focal);
        const float2 there = Square(float3(dot(seen[0].xyz, v), dot(seen[1].xyz, v), dot(seen[2].xyz, v)));
        const float4 stamps = Before.GatherAlpha(Linear, there);
        if (all(stamps >= seen[0].w) && all(stamps <= seen[1].w) && all(stamps != 0.0))
            return float4(Before.SampleLevel(Linear, there, 0).rgb * (any(rim != 0.0) ? exp(-clamp(Taken(at), -1.0, 1.0)) : 1.0), 1.0);
    }
#endif
    return 0.0;
}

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

    // Beyond the frame's edge there is what the game's own pictures have. Where that ends as well there is no picture: towards it the frame is
    // stretched instead, more and more of it over a strip that is wide enough for nothing to be folded over. The strip never takes much more than
    // half of the picture: with a wider one the middle would be turned less the further the view turns
    const float2 room = s > 0.0 ? size - at : at, lacks = max(abs(s) - (s > 0.0 ? beyond.zw : beyond.xy), 0.0);
#ifdef REMEMBERS
    const float2 whole = s;
#endif
    s -= sign(s) * lacks * (1.0 - smoothstep(0.0, 1.0, room / clamp(lacks * 4.0, size * 0.12, size * 0.64)));
#ifdef REMEMBERS
    // `beyond` is what there is all along an edge. A view that went to the side and back has all of that side but what is above and below the frame's
    // corners there, and that is at the edge above and below then. So a column isn't stretched up or down if its end has something, nor a row to the
    // side. It goes by the end, as the whole column is moved alike then and nothing is folded over
    const float2 ends = whole > 0.0 ? size * 0.5 : size * -0.5;
    [branch] if (whole.y != s.y && Real(float2(at.x + s.x, Turned(float2(p.x, ends.y), turn, focal).y + size.y * 0.5), false).a > 0.5)
        s.y = whole.y;
    [branch] if (whole.x != s.x && Real(float2(Turned(float2(ends.x, p.y), turn, focal).x + size.x * 0.5, at.y + s.y), false).a > 0.5)
        s.x = whole.x;
#endif

    // What is held stays, and isn't taken for what is behind it either
    s *= 1.0 - Held(at);
    float4 color;
    const float4 behind = dot(s, s) >= 1e-4 && Held(at + s) > 0.5 ? Real(at + s, true) : float4(0.0, 0.0, 0.0, 0.0); // it was seen a picture ago, beside it
    if (dot(s, s) < 1e-4)
        color = Frame.Load(int3(at, 0));
    else if (behind.a > 0.5)
        color = float4(behind.rgb * Back(at + s, at), 1.0);
    else
    {
        float share = 1.0;
        [unroll] for (int i = 0; i < 4; ++i)
            if (Held(at + s * share) > 0.5)
                share -= 0.25;
        const float2 from = at + s * share, rim = min(from, size - from);
        // Nothing of the frame's rim comes further into the screen than it was
        color = float4(Sharp(clamp(from, min(at, kRim + 0.5), max(at, size - kRim - 0.5))), 1.0);
        const float within = min(rim.x, rim.y) - kRim; // its last pixels in front of that go over into the picture
        if (within < 4.0)
        {
            const float4 other = Real(from, false);
            color.rgb = lerp(color.rgb, other.rgb, other.a * saturate(1.0 - within / 4.0));
        }
        color.rgb *= Back(from, at);
    }
    return color;
}
