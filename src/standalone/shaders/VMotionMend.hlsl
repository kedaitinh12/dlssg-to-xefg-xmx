// SPDX-License-Identifier: GPL-3.0-or-later
// What leads somewhere and back again stays, smoothed with what goes the same way beside it. Nothing in the other picture belongs to a place that was hidden or outside. What
// came in from outside goes along with the whole, as long as there is one (as Optical F5Low and AeonSR do). Else the nearest one that is alike and does come back says how it
// moves, and one that goes along with the whole before others: what was hidden is the ground that a thing went away from. The test there and back, and that the look decides what
// a hole is filled with, are as Optical F5Low and Laminar have them
#include "VMotionWhole.hlsli"
Texture2D<float4> Whole : register(t5);
static const float2 kWay[8] = { float2(-1, 0), float2(1, 0), float2(0, -1), float2(0, 1), float2(-0.7071, -0.7071), float2(0.7071, -0.7071), float2(-0.7071, 0.7071), float2(0.7071, 0.7071) };
static const float kFar[7] = { 1, 2, 3.5, 6, 10, 17, 29 };
static const float kAlike = 0.06; // of two looks

// Whether a vector leads back from where it leads to
bool Returns(float2 at, float2 v)
{
    const float2 to = at + v / scale;
    if (any(to < -0.5) || any(to > float2(size) - 0.5))
        return false;
    return length(v + Back[clamp(int2((to + 0.5) / kCell), 0, int2(cells) - 1)].xy) <= 0.6 + 0.05 * length(v);
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= cells))
        return;
    float4 result = Vectors[id];
    const float2 own = result.xy, at = Middle(id);
    const float3 look = HereAt(at);
    const bool returns = Returns(at, own);
    [branch] if (!returns && (flags & (kFill | kOutside)) != 0)
    {
        const float4 a = Whole[uint2(0, 0)], b = Whole[uint2(1, 0)], c = Whole[uint2(2, 0)];
        const bool holds = a.w > 0.2;
        const float2 whole = ByWhole(a.xyz, b.xyz, c.xy, PlaceOf((at + 0.5) / float2(size))), led = at + whole / scale;
        const bool outside = holds && (any(led < -0.5) || any(led > float2(size) - 0.5));
        if (outside)
            result.xy = whole;
        const float gain = holds ? 3.0 : 0.0;
        float least = (flags & kFill) != 0 ? 1e9 : -1e9;
        [loop] for (uint k = 0; k < 7 && !outside && kFar[k] - gain <= least; ++k)
            [loop] for (uint i = 0; i < 8; ++i)
            {
                const int2 q = int2(round(float2(id) + kWay[i] * kFar[k]));
                [branch] if (all(q >= 0) && all(q < int2(cells)))
                {
                    const float2 v = Vectors[q].xy, there = Middle(q);
                    const float price = kFar[k] + 3.0 * min(Unlike(HereAt(there), look) / kAlike, 4.0) - (length(v - whole) < 1.5 + 0.05 * length(whole) ? gain : 0.0);
                    [branch] if (price < least && Returns(there, v))
                    {
                        least = price;
                        result.xy = v;
                    }
                }
            }
    }
    else if (returns)
    {
        float total = result.w + 0.02;
        float2 sum = own * total;
        [loop] for (int y = -2; y <= 2; ++y)
            [loop] for (int x = -2; x <= 2; ++x)
            {
                const int2 q = int2(id) + int2(x, y);
                if ((x == 0 && y == 0) || any(q < 0) || any(q >= int2(cells)))
                    continue;
                const float4 v = Vectors[q];
                const float2 apart = v.xy - own;
                const float off = Unlike(HereAt(Middle(q)), look) / kAlike;
                const float w = v.w * exp(-off * off - 0.15 * (x * x + y * y)) / (1.0 + 0.25 * dot(apart, apart));
                sum += w * v.xy;
                total += w;
            }
        result.xy = sum / total;
    }
    Found[id] = result;
}
