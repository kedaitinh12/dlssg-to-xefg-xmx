// SPDX-License-Identifier: GPL-3.0-or-later
// A plain place moves as what is beside it: the surest one that looks like it says how, with those that agree, and it can hand that on
#include "VMotion.hlsli"

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= cells))
        return;
    const float4 own = Vectors[id];
    float4 result = own;
    [branch] if (own.w < (scale > 2.0 ? 0.5 : 0.4))
    {
        const float3 look = HereAt(Middle(id));
        float most = own.w + 0.02, weight[9];
        float2 first = own.xy, sum = 0.0;
        float4 v[9];
        uint i;
        [unroll] for (i = 0; i < 9; ++i)
        {
            const int2 q = int2(id) + int2(i % 3, i / 3) - 1, inside = clamp(q, 0, int2(cells) - 1);
            v[i] = Vectors[inside];
            const float off = Unlike(HereAt(Middle(inside)), look) / 0.06;
            weight[i] = all(q == inside) ? max(v[i].w, 0.001) * (exp(-off * off) + 0.05) * (i == 4 ? 1.5 : (i & 1) != 0 ? 1.0 : 0.7) : 0.0;
            if (weight[i] > most)
            {
                most = weight[i];
                first = v[i].xy;
            }
        }
        float total = 0.0;
        [unroll] for (i = 0; i < 9; ++i)
        {
            const float2 apart = (v[i].xy - first) / scale;
            const float w = weight[i] / (1.0 + dot(apart, apart));
            sum += w * v[i].xy;
            total += w;
        }
        result = float4(sum / total, own.z, max(own.w, 0.5 * most)); // its own weight is never none
    }
    Found[id] = result;
}
