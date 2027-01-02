// SPDX-License-Identifier: GPL-3.0-or-later
// V Motion (VMotion.h). Two pictures at half their size, each a quarter as large again until they are some 100 pixels long, and one vector for 4 x 4 pixels of every size:
//   Coarse  the smallest size: every way up to eight pixels, and the shorter of two that fit alike. Of a pattern that repeats that is nearly always the right one
//   Step    each larger one: what the places around it do there, each by itself and not their average, what was there a pair ago, and a pixel beside the best of them
//   Fine    half the picture's size: the same, and steps of least squares for parts of a pixel
//   Spread  behind each of them: a plain place, which fits everywhere, goes along with what looks like it beside it
//   Whole   what most of the picture does, as eight numbers: a turning view, a ground that comes nearer, a wall
//   Mend    what leads somewhere and back again is smoothed with what goes the same way. What doesn't was outside, and goes along with the whole, or it was hidden, and goes
//           along with what is alike near it
//   Widen   2 x 2 pixels of the picture, or 4 x 4 both ways: which of the vectors around it each of them goes along with. An interface stands still
// How much two places differ is told from thirteen pixels' brightness, without what all of them have become lighter by, and their color. Measured against Optical F5Low,
// Frayxel, Laminar and AeonSR, whose ideas these are (NOTICE.md), on scenes whose motion is known.
cbuffer Settings : register(b0)
{
    uint2 size;    // of this size's pictures
    uint2 cells;   // of what is written
    uint2 parents; // of Vectors
    float scale;   // pixels of the picture for one of this size
    float unused;
    uint flags;
    uint encoding; // VMotion::Encoding
};
static const uint kHistory = 1, kFill = 2, kOutside = 4; // kFill: what was hidden, too. kOutside: only what came in from outside
SamplerState Linear : register(s0);
Texture2D<float3> Here : register(t0);    // brightness, and the color in two parts. The picture that the motion is for
Texture2D<float3> There : register(t1);   // the other one
Texture2D<float4> Vectors : register(t2); // xy: the way to There, in the picture's pixels. z: how badly it fits. w: how sure a motion can be there
Texture2D<float4> History : register(t3); // the pair before's, of half the picture's size
Texture2D<float4> Back : register(t4);    // the other way's
RWTexture2D<float4> Found : register(u0);

static const float kCell = 4.0;     // pixels for one vector
static const float kLighter = 0.15; // how much of it counts that all of a place has become lighter
static const float kColor = 0.9;    // how much color counts beside brightness

// Places around one: what is beside it, and a wider ring
static const uint kTaps = 13;
static const float2 kTap[13] = { float2(0, 0), float2(-1, 0), float2(1, 0), float2(0, -1), float2(0, 1), float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, 1),
    float2(-2, 0), float2(2, 0), float2(0, -2), float2(0, 2) };
// Cells around one, the nearest first: what a bilinear read would take, and then the far side
static const int2 kCells[9] = { int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1), int2(-1, 0), int2(0, -1), int2(-1, 1), int2(1, -1), int2(-1, -1) };
static const float2 kBeside[8] = { float2(-1, 0), float2(1, 0), float2(0, -1), float2(0, 1), float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, 1) };

// Four reads around a place: what is finer than a pixel of this size would look like a motion otherwise
static const float2 kCorner[4] = { float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, 1) };
float3 HereAt(float2 at) { return Here.SampleLevel(Linear, (at + 0.5) / size, 0); }
float3 ThereAt(float2 at) { return There.SampleLevel(Linear, (at + 0.5) / size, 0); }
float Unlike(float3 a, float3 b) { const float3 d = abs(a - b); return d.x + kColor * (d.y + d.z); }
float2 Middle(int2 id) { return min((float2(id) + 0.5) * kCell - 0.5, float2(size) - 1.0); }
float4 VectorAt(int2 at) { return Vectors[clamp(at, 0, int2(parents) - 1)]; }
// The pair before's at a place of this size, in its pixels
float2 HistoryAt(float2 at)
{
    uint2 all;
    History.GetDimensions(all.x, all.y);
    return History[clamp(int2((at + 0.5) / float2(size) * float2(all)), 0, int2(all) - 1)].xy / scale;
}

struct Patch
{
    float2 at;
    float reach, total;
    float3 here[13];
    float weight[13];
};
// range: how far from the middle one's look a pixel can be to count. 0: all of them count alike
Patch Take(float2 at, float reach, float range)
{
    Patch p;
    p.at = at;
    p.reach = reach;
    p.total = 0.0;
    uint i;
    [unroll] for (i = 0; i < kTaps; ++i)
        p.here[i] = HereAt(at + kTap[i] * reach);
    [unroll] for (i = 0; i < kTaps; ++i)
    {
        const float d = range > 0.0 ? Unlike(p.here[i], p.here[0]) / max(range, 1e-6) : 0.0;
        p.weight[i] = max(exp(-d * d), 0.05);
        p.total += p.weight[i];
    }
    return p;
}
// How unlike the two pictures are where this place has moved by v, in pixels of this size
float Cost(Patch p, float2 v)
{
    float d[13], mean = 0.0, sum = 0.0;
    uint i;
    [unroll] for (i = 0; i < kTaps; ++i)
    {
        const float3 by = p.here[i] - ThereAt(p.at + kTap[i] * p.reach + v);
        d[i] = by.x;
        mean += by.x * p.weight[i];
        sum += (abs(by.y) + abs(by.z)) * p.weight[i] * kColor;
    }
    mean /= p.total;
    [unroll] for (i = 0; i < kTaps; ++i)
        sum += abs(d[i] - mean) * p.weight[i];
    const float2 to = p.at + v;
    return sum / p.total + kLighter * abs(mean) + (any(to < -0.5) || any(to > float2(size) - 0.5) ? 0.02 : 0.0);
}
// How sure a place's motion can be: the weaker of its two slopes
float Sure(Patch p)
{
    const float2 near = 0.5 * float2(p.here[2].x - p.here[1].x, p.here[4].x - p.here[3].x), wide = 0.25 * float2(p.here[10].x - p.here[9].x, p.here[12].x - p.here[11].x);
    const float2 up = 0.5 * float2(p.here[6].x - p.here[5].x, p.here[7].x - p.here[5].x), down = 0.5 * float2(p.here[8].x - p.here[7].x, p.here[8].x - p.here[6].x);
    const float3 s = 0.25 * float3(near * near + wide * wide + up * up + down * down, near.x * near.y + wide.x * wide.y + up.x * up.y + down.x * down.y);
    const float weak = max(0.5 * (s.x + s.y - sqrt((s.x - s.y) * (s.x - s.y) + 4.0 * s.z * s.z)), 0.0);
    return weak / (weak + 0.0001);
}
// The part of these nine ways that are others than v, in pixels of this size. What more of the places around it do is the likelier one of two that fit alike: a fence looks
// the same one post further
float Alone(float2 way[9], float2 v)
{
    float others = 0.0;
    [unroll] for (uint i = 0; i < 9; ++i)
        others += any(abs(way[i] - v) > 1.0 + 0.15 * length(v)) ? 1.0 / 9.0 : 0.0; // on a ground that comes nearer no two places do quite the same
    return others;
}
