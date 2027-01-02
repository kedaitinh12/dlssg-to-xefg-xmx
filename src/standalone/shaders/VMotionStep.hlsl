// SPDX-License-Identifier: GPL-3.0-or-later
// From one size to the next larger one. Each way that is tried is a place's own, never the average of two: what goes on behind a thing doesn't pull at it
#include "VMotion.hlsli"
static const float kStill = 0.002;  // standing still has to fit better by this than what is around it does
static const float kAlone = 0.016;  // what nothing around it does
static const float kNothing = 0.03; // from here on nothing fits

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= cells))
        return;
    const Patch p = Take(Middle(id), 1.25, 0.0);
    const float2 u = (p.at + 0.5) / (2.0 * kCell) - 0.5;
    const int2 near = int2(round(u)), side = int2(u.x >= near.x ? 1 : -1, u.y >= near.y ? 1 : -1);
    const float sure = Sure(p), still = Cost(p, 0.0);
    float2 best = 0.0;
    float least = still + kStill;
    [branch] if (still <= 0.0005)
    {
        if (sure < 0.1) // plain: it could go anywhere
            best = VectorAt(near).xy / scale;
    }
    else
    {
        uint i;
        float2 way[9];
        [unroll] for (i = 0; i < 9; ++i)
            way[i] = VectorAt(near + kCells[i] * side).xy / scale;
        least += kAlone;
        [loop] for (i = 0; i < 9; ++i)
            [branch] if (any(abs(way[i] - best) > 0.1))
            {
                const float c = Cost(p, way[i]) + kAlone * Alone(way, way[i]) + (i < 4 ? 0.0 : 0.0005);
                if (c < least)
                {
                    least = c;
                    best = way[i];
                }
            }
        // Of the pair before, where this came from
        [branch] if (flags & kHistory)
        {
            const float2 v = HistoryAt(p.at + best);
            [branch] if (any(abs(v - best) > 0.1))
            {
                const float c = Cost(p, v);
                if (c < least)
                {
                    least = c;
                    best = v;
                }
            }
        }
        // A small thing that the sizes before didn't see
        [branch] if (least > kNothing)
            [loop] for (i = 0; i < 16; ++i)
            {
                const float2 v = kBeside[i % 8] * (i < 8 ? 2.5 : 5.0);
                const float c = Cost(p, v) + 0.006 + 0.001 * length(v);
                if (c < least)
                {
                    least = c;
                    best = v;
                }
            }
        [loop] for (uint n = 0; n < 3; ++n)
        {
            const float2 from = best;
            [loop] for (i = 0; i < 8; ++i)
            {
                const float2 v = from + kBeside[i];
                const float c = Cost(p, v) + (n != 0 ? 0.001 : i < 4 ? 0.002 : 0.0028);
                if (c < least)
                {
                    least = c;
                    best = v;
                }
            }
            if (all(best == from))
                break;
        }
    }
    Found[id] = float4(best * scale, least, sure);
}
