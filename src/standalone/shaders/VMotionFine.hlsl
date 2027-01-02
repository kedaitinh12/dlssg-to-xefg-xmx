// SPDX-License-Identifier: GPL-3.0-or-later
// The last search, at half the picture's size, and parts of a pixel: steps of least squares (Lucas and Kanade), for which the slopes are the picture's own, so that they are
// found once. That what all of a patch has become lighter by doesn't count is Optical F5Low's, and the inverse way is that of its and Laminar's refinement
#include "VMotion.hlsli"
static const float kStill = 0.002, kAlone = 0.009, kElsewhere = 0.004;

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= cells))
        return;
    const float2 at = Middle(id);
    // A plain place is looked at more widely
    const float3 a = HereAt(at + float2(-1.5, -1.5)), b = HereAt(at + float2(1.5, -1.5)), c0 = HereAt(at + float2(-1.5, 1.5)), d = HereAt(at + float2(1.5, 1.5));
    const float contrast = max(max(a.x, b.x), max(c0.x, d.x)) - min(min(a.x, b.x), min(c0.x, d.x));
    const Patch p = Take(at, 1.75 - 0.5 * saturate(contrast * 12.0), 0.05);
    const float2 u = (p.at + 0.5) / (2.0 * kCell) - 0.5;
    const int2 near = int2(round(u)), side = int2(u.x >= near.x ? 1 : -1, u.y >= near.y ? 1 : -1);
    const float still = Cost(p, 0.0);
    float2 best = 0.0;
    float least = still + kStill, sure = 0.0;
    [branch] if (still <= 0.0005)
    {
        sure = Sure(p);
        if (sure < 0.1)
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
            [branch] if (any(abs(way[i] - best) > 0.05))
            {
                const float c = Cost(p, way[i]) + kAlone * Alone(way, way[i]);
                if (c < least)
                {
                    least = c;
                    best = way[i];
                }
            }
        // Something else is in the way around it, as the letters of an interface are: what goes on further off
        [branch] if (least > kElsewhere)
            [loop] for (i = 0; i < 8; ++i)
            {
                const float2 v = VectorAt(near + int2(i & 1 ? 2 : -2, i & 2 ? 2 : -2) * (i < 4 ? int2(3, 1) : int2(1, 3))).xy / scale;
                [branch] if (any(abs(v - best) > 0.05))
                {
                    const float c = Cost(p, v) + 0.001;
                    if (c < least)
                    {
                        least = c;
                        best = v;
                    }
                }
            }
        [branch] if (flags & kHistory)
        {
            const float2 v = HistoryAt(p.at + best);
            [branch] if (any(abs(v - best) > 0.05))
            {
                const float c = Cost(p, v);
                if (c < least)
                {
                    least = c;
                    best = v;
                }
            }
        }

        float2 slope[13], middle = 0.0;
        float3 s = 0.0;
        [unroll] for (i = 0; i < kTaps; ++i)
        {
            const float2 q = p.at + kTap[i] * p.reach;
            slope[i] = 0.5 * float2(HereAt(q + float2(1, 0)).x - HereAt(q - float2(1, 0)).x, HereAt(q + float2(0, 1)).x - HereAt(q - float2(0, 1)).x);
            s += p.weight[i] * float3(slope[i] * slope[i], slope[i].x * slope[i].y);
            middle += p.weight[i] * slope[i];
        }
        const float weak = max(0.5 * (s.x + s.y - sqrt((s.x - s.y) * (s.x - s.y) + 4.0 * s.z * s.z)), 0.0) / p.total;
        sure = weak / (weak + 0.0001);
        // What a patch has become lighter by counts for a part only, in the slopes as in what is off: with the whole slopes each step went a fraction of its way
        const float less = (1.0 - 0.3) / p.total;
        s -= less * float3(middle * middle, middle.x * middle.y);
        s.xy += 0.000004 * p.total;
        float2 v = best;
        [loop] for (uint n = 0; n < 3; ++n)
        {
            float2 r = 0.0;
            float mean = 0.0;
            [unroll] for (i = 0; i < kTaps; ++i)
            {
                const float off = p.weight[i] * (p.here[i].x - ThereAt(p.at + kTap[i] * p.reach + v).x);
                r += off * slope[i];
                mean += off;
            }
            r -= less * mean * middle;
            const float2 by = float2(s.y * r.x - s.z * r.y, s.x * r.y - s.z * r.x) / (s.x * s.y - s.z * s.z);
            v += by / max(length(by), 1.0);
            if (dot(by, by) < 0.0004)
                break;
        }
        if (dot(v - best, v - best) < 4.0) // not where it isn't a number
        {
            const float c = Cost(p, v);
            if (c < least)
            {
                least = c;
                best = v;
            }
        }
    }
    Found[id] = float4(best * scale, least, sure);
}
