// SPDX-License-Identifier: GPL-3.0-or-later
// A frame's interface (FrayxelStill.hlsl) as the two pictures have it, where it is. And beside it nothing of it: where one of the two pictures has the
// interface over what goes there, the other one has it, and where both do, what the two have at the place itself.
#include "FrayxelOwn.hlsli"
Texture2D<uint> Where : register(t2);
Texture2D<uint> Still : register(t4);
RWTexture2D<float4> Frame : register(u2);

static const float kSame = 3.5 / 255.0, kOther = 0.1; // as in FrayxelStill.hlsl

bool On(int2 p) { return all(p >= 0) && all(p < int2(size)) && Still[p] >= 3; }
bool Touches(float2 p) { const int2 q = int2(floor(p)); return On(q) || On(q + int2(1, 0)) || On(q + int2(0, 1)) || On(q + 1); }

[numthreads(8, 8, 1)]
void main(uint2 p : SV_DispatchThreadID)
{
    if (any(p >= size))
        return;
    [branch] if (found)
    {
        if (On(p))
            Frame[p] = float4(Older[p].rgb * weights[30].z + Newer[p].rgb * weights[30].y, 1.0);
        return;
    }
    const uint where_ = Where[p / 4];
    const float4 v = VectorAt(p);
    [branch] if (!where_ || v.x >= kCut)
        return;
    const float2 share = weights[30].yz;
    const float2 way = 0.5 * (v.xy - v.zw), a = p - share.x * way, b = p + share.y * way;
    const float3 older = Older[p].rgb, newer = Newer[p].rgb;
    bool stays = On(p);
    // A pixel of it that didn't count, as with more of its color where the scene goes to: it is told by what is beside it. It is the same in both
    // pictures, and the frame would have something else there
    [branch] if (!stays && where_ > 1 && Most(Seen(older), Seen(newer)) <= kSame)
        stays = Most(Seen(At(Older, a)), Seen(older)) > kOther || Most(Seen(At(Newer, b)), Seen(newer)) > kOther;
    if (stays)
    {
        Frame[p] = float4(older * share.y + newer * share.x, 1.0);
        return;
    }
    if (dot(way, way) < 1.0)
        return;
    const bool overA = Touches(a), overB = Touches(b);
    if (overA && overB) // neither has it. What the two have here isn't quite it, but no letter
        Frame[p] = float4(older * share.y + newer * share.x, 1.0);
    else if (overA != overB)
    {
        const float2 to = overA ? b : a;
        Frame[p] = float4(!Inside(to) ? older * share.y + newer * share.x : overA ? At(Newer, b) : At(Older, a), 1.0);
    }
}
