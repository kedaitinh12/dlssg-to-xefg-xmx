// SPDX-License-Identifier: GPL-3.0-or-later
// What stands still on the screen while the scene goes by under it: a game's interface, drawn into the picture. That two pictures are the same at a pixel
// says nothing by itself, as the sky is, too. But where the scene around goes some way, and what lies that way is clearly something else in both
// pictures, the pixel doesn't go along. It counts from the second pair on that this is so, and until the pixel changes or goes with the scene again.
#include "FrayxelOwn.hlsli"
Texture2D<uint> Before : register(t4);
RWTexture2D<uint> Still : register(u1);

static const float kSame = 3.5 / 255.0, kOther = 0.1, kMoves = 2.0; // the last in pixels
static const float2 kAround[5] = { float2(0.0, 0.0), float2(-48.0, 0.0), float2(48.0, 0.0), float2(0.0, -48.0), float2(0.0, 48.0) };

[numthreads(8, 8, 1)]
void main(uint2 p : SV_DispatchThreadID)
{
    if (any(p >= size))
        return;
    uint count = fresh ? 0 : Before[p];
    const float3 older = Seen(Older[p].rgb), newer = Seen(Newer[p].rgb);
    const float4 own = VectorAt(p);
    if (own.x >= kCut)
        ;
    else if (Most(older, newer) > kSame)
        count = 0;
    else
    {
        bool stays = false;
        [unroll] for (uint i = 0; i < 5; ++i)
        {
            const float2 way = i ? VectorAt(p + kAround[i]).xy : own.xy, to = p + way, from = p - way;
            const bool ahead = Inside(to), behind = Inside(from);
            [branch] if (!stays && dot(way, way) > kMoves * kMoves && (ahead || behind))
                stays = (!ahead || Most(Seen(At(Newer, to)), older) > kOther) && (!behind || Most(Seen(At(Older, from)), newer) > kOther);
        }
        if (stays)
            count = min(count + 2, 7);
        else if (dot(own.xy, own.xy) > kMoves * kMoves && count)
            --count;
    }
    Still[p] = count;
}
