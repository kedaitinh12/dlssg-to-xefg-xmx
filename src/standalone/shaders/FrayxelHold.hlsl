// SPDX-License-Identifier: GPL-3.0-or-later
// A frame's interface (FrayxelStill.hlsl) as the two pictures have it, where it is. And beside it nothing of it: where one of the two pictures has the
// interface over what goes there, the other one has it.
#include "FrayxelOwn.hlsli"
Texture2D<uint> Where : register(t2);
Texture2D<uint> Still : register(t4);
RWTexture2D<float4> Frame : register(u2);

bool On(int2 p) { return all(p >= 0) && all(p < int2(size)) && Still[p] >= 3; }
bool Touches(float2 p) { const int2 q = int2(floor(p)); return On(q) || On(q + int2(1, 0)) || On(q + int2(0, 1)) || On(q + 1); }

[numthreads(8, 8, 1)]
void main(uint2 p : SV_DispatchThreadID)
{
    if (any(p >= size) || !Where[p / 4])
        return;
    const float4 v = VectorAt(p);
    if (v.x >= kCut)
        return;
    const float2 share = weights[30].yz;
    bool stays = On(p);
    if (!stays) // a soft edge, or a figure that counts, among what stands
    {
        uint around = 0;
        [unroll] for (int i = 0; i < 9; ++i)
            around += i != 4 && On(int2(p) + int2(i % 3, i / 3) - 1) ? 1 : 0;
        stays = around >= 5;
    }
    if (stays)
    {
        Frame[p] = float4(Older[p].rgb * share.y + Newer[p].rgb * share.x, 1.0);
        return;
    }
    const float2 way = 0.5 * (v.xy - v.zw);
    if (dot(way, way) < 1.0)
        return;
    const float2 a = p - share.x * way, b = p + share.y * way;
    const bool overA = Touches(a), overB = Touches(b);
    if (overA != overB && Inside(overA ? b : a))
        Frame[p] = float4(overA ? At(Newer, b) : At(Older, a), 1.0);
}
