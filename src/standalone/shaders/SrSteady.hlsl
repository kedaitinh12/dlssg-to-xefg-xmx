// SPDX-License-Identifier: GPL-3.0-or-later
// Behind super resolution (front/UpscalerSteady.cpp), before its picture is sharpened and the game goes on with it. Two things, each by itself:
// trails: where something quick was a moment ago, what the upscaler made stays within the colors that the game drew there now. The idea is
// UnityUpscalerBridge's.
// steady: a pattern of every other pixel, as shadows and reflections at half the size leave it, is evened out, and the picture is mixed with the
// one before, moved to here and kept within what is around the pixel now. The idea is pinacolada's.
Texture2D<float4> Upscaled : register(t0);
Texture2D<float4> Before : register(t1); // what came out of this for the picture before
Texture2D<float4> Color : register(t2);  // what the upscaler got
Texture2D<float> Depth : register(t3);
Texture2D<float2> Motion : register(t4);
RWTexture2D<float4> Steady : register(u0);
RWTexture2D<float4> Now : register(u1);
SamplerState Linear : register(s0);
cbuffer Constants : register(b0)
{
    uint2 outSize;
    uint2 size;
    float2 scale; // a stored vector times this is in the game's pixels
    float share;  // of steady, 0 to 1
    uint trails;
    uint linearLight; // values over 1: they go through a curve and back
    uint inverted;    // depth: 1 is near
    uint restart;     // there is no picture before
    uint unused;
    float2 jitter; // how far the game's picture is moved, in its pixels
};

float Most(float3 c) { return max(c.r, max(c.g, c.b)); }
float Light(float3 c) { return dot(c, float3(0.25, 0.5, 0.25)); }
float3 Curve(float3 c)
{
    if (linearLight == 0)
        return c;
    c = max(c, 0.0);
    return c / (1.0 + Most(c));
}
float3 Back(float3 c) { return linearLight == 0 ? c : c / max(1.0 / 32768.0, 1.0 - Most(c)); }
bool Nearer(float a, float b) { return inverted != 0 ? a > b : a < b; }
float3 Here(float2 p) { return Curve(Upscaled.SampleLevel(Linear, p / outSize, 0).rgb); } // in the output's pixels

// Catmull-Rom in five reads: the picture stays sharp although it is read between its pixels every time
float3 There(float2 p)
{
    const float2 middle = floor(p - 0.5) + 0.5, f = p - middle;
    const float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f), w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
    const float2 w12 = w1 + w2, p0 = (middle - 1.0) / outSize, p12 = (middle + w2 / w12) / outSize, p3 = (middle + 2.0) / outSize;
    float4 sum = float4(Curve(Before.SampleLevel(Linear, float2(p12.x, p0.y), 0).rgb), 1.0) * (w12.x * w0.y);
    sum += float4(Curve(Before.SampleLevel(Linear, float2(p0.x, p12.y), 0).rgb), 1.0) * (w0.x * w12.y);
    sum += float4(Curve(Before.SampleLevel(Linear, p12, 0).rgb), 1.0) * (w12.x * w12.y);
    sum += float4(Curve(Before.SampleLevel(Linear, float2(p3.x, p12.y), 0).rgb), 1.0) * (w3.x * w12.y);
    sum += float4(Curve(Before.SampleLevel(Linear, float2(p12.x, p3.y), 0).rgb), 1.0) * (w12.x * w3.y);
    return sum.rgb / sum.a;
}

// How much of a pattern of every other pixel of the game's is here along an axis, and what is beside it
float Every(float3 c, float2 p, float2 step, out float3 beside)
{
    const float3 a = Here(p - step), b = Here(p + step), a2 = Here(p - 2.0 * step), b2 = Here(p + 2.0 * step);
    beside = 0.5 * (a + b);
    const float apart = abs(Light(c - beside)), same = abs(Light(a - b)) + abs(Light(c - a2)) + abs(Light(c - b2));
    // Strong ones are the scene's: a grid, a fence
    return saturate((apart - same) / (apart + 0.002)) * saturate((0.2 - apart) * 10.0);
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= outSize))
        return;
    const float4 made = Upscaled.Load(int3(id, 0));
    const float2 p = float2(id) + 0.5, ratio = float2(outSize) / float2(size);
    const int2 last = int2(size) - 1, at = min(int2(p / ratio), last);
    float3 c = Curve(made.rgb);

    float trail = 0.0;
    if (trails != 0)
    {
        // The quickest of the things in front around here that go away from here
        const float2 own = Motion.Load(int3(at, 0)) * scale;
        const float depth = Depth.Load(int3(at, 0));
        static const int2 ways[8] = { int2(1, 0), int2(0, 1), int2(-1, 0), int2(0, -1), int2(1, 1), int2(-1, 1), int2(-1, -1), int2(1, -1) };
        static const int far[4] = { 2, 6, 14, 30 };
        float2 away = 0.0; // how far it goes from here in a picture
        [unroll] for (int i = 0; i < 4; ++i)
            [unroll] for (int w = 0; w < 8; ++w)
            {
                const int2 to = ways[w] * far[i], q = at + to;
                if (any(q < 0) || any(q > last) || !Nearer(Depth.Load(int3(q, 0)), depth))
                    continue;
                const float2 goes = own - Motion.Load(int3(q, 0)) * scale;
                if (dot(goes, float2(to)) > 0.0 && dot(goes, goes) > dot(away, away))
                    away = goes;
            }
        // It was here one or two pictures ago if it is that far away now
        if (dot(away, away) > 1.5 * 1.5)
            [unroll] for (int ago = 1; ago <= 4; ++ago)
            {
                const int2 q = at + int2(round(away * (0.5 * ago)));
                if (all(q >= 0) && all(q <= last) && Nearer(Depth.Load(int3(q, 0)), depth) &&
                    length(own - Motion.Load(int3(q, 0)) * scale - away) < 0.25 * length(away))
                    trail = saturate(length(away) - 1.5);
            }
        if (trail > 0.0)
        {
            float3 low = 1e6, high = -1e6;
            [unroll] for (int y = -1; y <= 1; ++y)
                [unroll] for (int x = -1; x <= 1; ++x)
                {
                    const float3 near = Curve(Color.Load(int3(clamp(at + int2(x, y), 0, last), 0)).rgb);
                    low = min(low, near);
                    high = max(high, near);
                }
            uint2 whole; // the game may draw into a part of its texture
            Color.GetDimensions(whole.x, whole.y);
            const float3 drawn = Curve(Color.SampleLevel(Linear, clamp(p / ratio + jitter, 0.5, float2(size) - 0.5) / whole, 0).rgb);
            const float3 room = 0.2 * (high - low) + 0.004;
            c = lerp(c, clamp(c, drawn - room, drawn + room), trail);
        }
    }

    if (share > 0.0)
    {
        float3 besideX, besideY;
        const float x = Every(c, p, float2(ratio.x, 0.0), besideX), y = Every(c, p, float2(0.0, ratio.y), besideY);
        c += 0.5 * share * (x * (besideX - c) + y * (besideY - c)) / max(x + y, 1.0);

        if (restart == 0)
        {
            // The motion of the nearest thing around: an edge goes with what is in front
            int2 nearest = at;
            float depth = Depth.Load(int3(at, 0));
            float3 sum = 0.0, squares = 0.0;
            [unroll] for (int v = -1; v <= 1; ++v)
                [unroll] for (int u = -1; u <= 1; ++u)
                {
                    const int2 q = clamp(at + int2(u, v), 0, last);
                    const float d = Depth.Load(int3(q, 0));
                    if (Nearer(d, depth))
                    {
                        depth = d;
                        nearest = q;
                    }
                    const float3 n = Curve(Upscaled.Load(int3(clamp(int2(id) + int2(u, v), 0, int2(outSize) - 1), 0)).rgb);
                    sum += n;
                    squares += n * n;
                }
            const float2 move = Motion.Load(int3(nearest, 0)) * scale * ratio, was = p + move;
            if (all(was > 0.0) && all(was < float2(outSize)))
            {
                const float3 mean = sum / 9.0, spread = 1.25 * sqrt(max(squares / 9.0 - mean * mean, 0.0));
                const float3 before = clamp(There(was), min(mean - spread, c), max(mean + spread, c));
                c = lerp(c, before, 0.85 * share * (1.0 - trail) * (1.0 - 0.4 * saturate(length(move) / 16.0)));
            }
        }
    }
    const float4 result = float4(trail > 0.0 || share > 0.0 ? Back(c) : made.rgb, made.a);
    Steady[id] = result;
    Now[id] = result;
}
