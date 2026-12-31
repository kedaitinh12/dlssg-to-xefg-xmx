// SPDX-License-Identifier: GPL-3.0-or-later
// How the scene goes behind an interface and beside it. The search looks at some pixels around a place, and with an interface among them it finds that
// nothing moves, so the scene stood still around every letter. Such a place takes the way of what is around it, if most of that goes the same way.
#include "FrayxelOwn.hlsli"
Texture2D<uint> Cells : register(t4); // FrayxelCells.hlsl
RWTexture2D<float4> Behind : register(u1);
RWTexture2D<uint> Where : register(u4); // whether a frame's pixels here have to do with the interface at all, for FrayxelHold.hlsl

static const int2 kWays[8] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1), int2(1, 1), int2(-1, -1), int2(1, -1), int2(-1, 1) };
static const int kFar[5] = { 4, 6, 9, 13, 18 }; // in vectors

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    const int2 all_ = (size + 3) / 4;
    if (any(int2(id) >= all_))
        return;
    float4 v = Vectors[id];
    uint near = 0;
    [unroll] for (int i = 0; i < 49; ++i)
        near += Cells[clamp(int2(id) + int2(i % 7, i / 7) - 3, 0, all_ - 1)];
    [branch] if (near && v.x < kCut)
    {
        float4 found[8];
        uint have = 0, could = 0;
        [loop] for (uint w = 0; w < 8; ++w)
        {
            bool seen = false, inside = false;
            float4 there = 0.0;
            [loop] for (uint f = 0; f < 5 && !seen; ++f)
            {
                const int2 at = int2(id) + kWays[w] * kFar[f];
                if (any(at < 0) || any(at >= all_))
                    break;
                inside = true;
                const int2 on = clamp(at + kWays[w] * 2, 0, all_ - 1);
                if (Cells[at] == 0 && Cells[at + kWays[w] * -1] == 0 && Cells[on] == 0)
                {
                    there = Vectors[at];
                    seen = true;
                }
            }
            could += inside ? 1 : 0;
            found[w] = seen ? there : float4(kCut, 0.0, 0.0, 0.0);
            have += seen ? 1 : 0;
        }
        // The one that most of the others agree with, and the mean of those
        uint most = 0;
        float4 best = 0.0;
        [unroll] for (uint a = 0; a < 8; ++a)
        {
            float4 sum = 0.0;
            uint with = 0;
            const float reach = max(2.0, 0.2 * length(found[a].xy));
            [unroll] for (uint b = 0; b < 8; ++b)
                if (found[b].x < kCut && length(found[b].xy - found[a].xy) <= reach && length(found[b].zw - found[a].zw) <= reach)
                {
                    sum += found[b];
                    ++with;
                }
            if (found[a].x < kCut && with > most)
            {
                most = with;
                best = sum / with;
            }
        }
        // A thing of its own beside the interface keeps its way: only what stands, or nearly, is taken for the interface's
        const bool stands = dot(v.xy, v.xy) < 0.16 * dot(best.xy, best.xy) || dot(v.zw, v.zw) < 0.16 * dot(best.zw, best.zw);
        if (most >= 3 && most * 10 >= have * 7 && most * 2 >= could && dot(best.xy, best.xy) > 1.0 && (stands || Cells[id]))
            v = best;
    }
    Behind[id] = v;
    // Where its pixels are and where they are taken from, and beside that
    uint any_ = 0;
    [unroll] for (int k = 0; k < 9; ++k)
        any_ |= Cells[clamp(int2(id) + int2(k % 3, k / 3) - 1, 0, all_ - 1)];
    [branch] if (!any_ && v.x < kCut)
        [loop] for (int s = 0; s < 16 && !any_; ++s)
        {
            const float2 way = (s < 8 ? -v.xy : -v.zw) * ((s % 8 + 1) / 32.0); // in vectors
            const int2 at = int2(floor(float2(id) + way));
            any_ |= Cells[clamp(at, 0, all_ - 1)] | Cells[clamp(at + int2(1, 0), 0, all_ - 1)] | Cells[clamp(at + int2(0, 1), 0, all_ - 1)] | Cells[clamp(at + 1, 0, all_ - 1)];
        }
    Where[id] = any_ ? 1 : 0;
}
