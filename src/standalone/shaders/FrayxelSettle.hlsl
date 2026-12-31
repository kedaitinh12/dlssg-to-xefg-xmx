// SPDX-License-Identifier: GPL-3.0-or-later
// Parts of a pixel. Frayxel's last search tries whole pixels beside what the sizes before it said, so most of its vectors are off by up to half of one:
// what is laid over each other for a frame isn't quite the same place, and fine things go soft where that is so. Each vector takes up to two steps of
// least squares on the brightness of 6 x 6 pixels (Lucas and Kanade), and stays as it was where they don't fit better behind it.
#include "FrayxelOwn.hlsli"
Texture2D<float2> Luma : register(t2); // x: of the older picture, y: of the newer one
RWTexture2D<float4> Settled : register(u1);

static const float kMost = 1.5; // pixels, of both steps

void Look(float2 corner, float2 v, bool back, out float there[36])
{
    [unroll] for (uint i = 0; i < 36; ++i)
    {
        const float2 both = Luma.SampleLevel(Linear, (corner + float2(i % 6, i / 6) + v + 0.5) / size, 0);
        there[i] = back ? both.x : both.y;
    }
}

// How far apart the two are, and the step that brings them together
float Apart(float here[36], float there[36], out float2 step)
{
    float3 s = 0.0;
    float2 r = 0.0;
    float apart = 0.0;
    [unroll] for (uint y = 0; y < 5; ++y)
        [unroll] for (uint x = 0; x < 5; ++x)
        {
            const uint i = y * 6 + x;
            const float a = here[i], b = here[i + 1], c = here[i + 6], d = here[i + 7], e = there[i], f = there[i + 1], g = there[i + 6], h = there[i + 7];
            const float off = 0.25 * (a + b + c + d - e - f - g - h);
            const float2 slope = 0.25 * float2(b - a + d - c + f - e + h - g, c - a + d - b + g - e + h - f);
            const float weight = 1.0 / (1.0 + off * off * 600.0); // something else is there from about 4 % on
            s += weight * float3(slope.x * slope.x, slope.y * slope.y, slope.x * slope.y);
            r += weight * slope * off;
            apart += min(off * off, 0.01);
        }
    s.xy += 0.0002; // where it's plain, or only an edge along the way, nothing moves by the noise
    step = float2(s.y * r.x - s.z * r.y, s.x * r.y - s.z * r.x) / (s.x * s.y - s.z * s.z);
    return apart;
}

float2 Settle(float2 corner, float2 from, bool back, float here[36])
{
    float there[36];
    float2 step;
    Look(corner, from, back, there);
    const float before = Apart(here, there, step);
    if (before < 0.00005) // it can't be told from the noise of eight bits
        return from;
    const float2 first = from + step / max(length(step), 1.0);
    Look(corner, first, back, there);
    const float after = Apart(here, there, step);
    if (!(after < before))
        return from;
    const float2 way = first + step / max(length(step) * 2.0, 1.0) - from;
    return from + way / max(length(way) / kMost, 1.0);
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= (size + 3) / 4))
        return;
    float4 v = Vectors[id];
    if (v.x < kCut)
    {
        const int2 corner = int2(id) * 4 - 1;
        float older[36], newer[36];
        [unroll] for (uint i = 0; i < 36; ++i)
        {
            const float2 both = Luma[clamp(corner + int2(i % 6, i / 6), 0, int2(size) - 1)];
            older[i] = both.x;
            newer[i] = both.y;
        }
        v.xy = Settle(corner, v.xy, false, older);
        v.zw = Settle(corner, v.zw, true, newer);
    }
    Settled[id] = v;
}
