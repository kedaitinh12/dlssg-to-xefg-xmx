// SPDX-License-Identifier: GPL-3.0-or-later
// Which of the vectors around it a pixel goes along with (VMotionWiden.hlsl, VMotionPair.hlsl). Between those of one thing they are blended, between two things each pixel
// takes the one that fits it: that an edge is the thing's in every pixel is Laminar's idea. And what stands still while the scene goes by is the interface
#include "VMotion.hlsli"
Texture2D<uint> Cut : register(t5); // not 0: the two pictures have nothing to do with each other
static const float2 kCross[5] = { float2(0, 0), float2(-1, 0), float2(1, 0), float2(0, -1), float2(0, 1) };

// other: from the picture before to this one
float3 Mine(bool other, float2 at) { return other ? ThereAt(at) : HereAt(at); }
float3 Theirs(bool other, float2 at) { return other ? HereAt(at) : ThereAt(at); }
float2 CellAt(bool other, int2 at)
{
    at = clamp(at, 0, int2(parents) - 1);
    return other ? Back[at].xy : Vectors[at].xy;
}

float Off(bool other, float2 at, float2 v, float3 mine[5], float weight[5], float total)
{
    float off[5], mean = 0.0, sum = 0.0;
    uint i;
    [unroll] for (i = 0; i < 5; ++i)
    {
        const float3 d = mine[i] - Theirs(other, at + kCross[i] + v / scale);
        off[i] = d.x;
        mean += weight[i] * d.x;
        sum += weight[i] * (abs(d.y) + abs(d.z)) * kColor;
    }
    mean /= total;
    [unroll] for (i = 0; i < 5; ++i)
        sum += weight[i] * abs(off[i] - mean);
    return sum / total + 0.25 * abs(mean);
}

// at: a pixel of half the picture's size
float2 Widen(bool other, float2 at)
{
    const float2 u = (at + 0.5) / kCell - 0.5;
    const int2 near = int2(round(u)), side = int2(u.x >= near.x ? 1 : -1, u.y >= near.y ? 1 : -1);
    const float2 share = abs(u - near), a = CellAt(other, near), b = CellAt(other, near + int2(side.x, 0)), c = CellAt(other, near + int2(0, side.y)), d = CellAt(other, near + side);
    float2 best = lerp(lerp(a, b, share.x), lerp(c, d, share.x), share.y);
    const bool parted = any(max(max(a, b), max(c, d)) - min(min(a, b), min(c, d)) > 1.0);
    const bool still = dot(best, best) > 1.0 && Unlike(Mine(other, at), Theirs(other, at)) < 0.006;
    [branch] if (parted || still)
    {
        float3 mine[5];
        float weight[5], total = 0.0, least = 1e9;
        uint i;
        [unroll] for (i = 0; i < 5; ++i)
        {
            mine[i] = Mine(other, at + kCross[i]);
            const float off = Unlike(mine[i], mine[0]) / 0.06;
            weight[i] = max(exp(-off * off), 0.02);
            total += weight[i];
        }
        [branch] if (parted)
            [loop] for (i = 0; i < 9; ++i)
            {
                const float2 v = CellAt(other, near + kCells[i] * side);
                const float off = Off(other, at, v, mine, weight, total) + (i == 0 ? 0.0 : i < 4 ? 0.0005 : 0.001);
                if (off < least)
                {
                    least = off;
                    best = v;
                }
            }
        else
            least = Off(other, at, best, mine, weight, total);
        // An edge that is all as it was, where the scene's motion doesn't fit
        [branch] if (still && least > 0.008)
        {
            float most = 0.0, edge = 0.0;
            [unroll] for (i = 0; i < 5; ++i)
            {
                most = max(most, Unlike(mine[i], Theirs(other, at + kCross[i])));
                edge = max(edge, Unlike(mine[i], mine[0]));
            }
            if (most < 0.012 && edge > 0.05)
                best = 0.0;
        }
    }
    return Cut[uint2(0, 0)] != 0 || !all(isfinite(best)) ? 0.0 : best;
}
