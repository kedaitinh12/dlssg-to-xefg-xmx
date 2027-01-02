// SPDX-License-Identifier: GPL-3.0-or-later
// The smallest size: every way up to eight pixels, which is a tenth of the picture or more. That the shorter of two counts is Laminar's way with patterns that repeat
#include "VMotion.hlsli"
static const float kShorter = 0.016;

[numthreads(4, 4, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= cells))
        return;
    const Patch p = Take(Middle(id), 1.0, 0.0);
    float2 best = 0.0;
    float least = Cost(p, 0.0);
    [branch] if (least > 0.0005)
    {
        [branch] if (flags & kHistory)
        {
            const float2 v = HistoryAt(p.at);
            const float c = Cost(p, v) + 0.25 * kShorter * log2(1.0 + length(v));
            if (c < least)
            {
                least = c;
                best = v;
            }
        }
        [loop] for (int y = -8; y <= 8; ++y)
            [loop] for (int x = -8; x <= 8; ++x)
            {
                const float2 v = float2(x, y);
                const float c = Cost(p, v) + kShorter * log2(1.0 + length(v));
                if (c < least)
                {
                    least = c;
                    best = v;
                }
            }
    }
    Found[id] = float4(best * scale, least, Sure(p));
}
