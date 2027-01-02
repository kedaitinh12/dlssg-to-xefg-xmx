// SPDX-License-Identifier: GPL-3.0-or-later
// What stands still on the screen while the scene goes by under it: a game's interface, drawn into the picture. That two pictures are the same at a pixel
// says nothing by itself, as the sky is, too. But where the scene goes some way, and what lies that way is clearly something else in both pictures, the
// pixel doesn't go along. It counts from the second pair on that this is so, and until the pixel changes. What is wider has more of itself where the scene
// goes to: that is told by the pixels up to three beside it that count and have its color.
#include "FrayxelOwn.hlsli"
Texture2D<float4> Scene : register(t2); // the pair before's vectors, with the scene's behind the interface
Texture2D<uint> Before : register(t4);
RWTexture2D<uint> Still : register(u1);

static const float kSame = 3.5 / 255.0, kOther = 0.1, kMoves = 2.0; // the last in pixels
static const float2 kAround[4] = { float2(-1.0, 0.0), float2(1.0, 0.0), float2(0.0, -1.0), float2(0.0, 1.0) };

[numthreads(8, 8, 1)]
void main(uint2 p : SV_DispatchThreadID)
{
    if (any(p >= size))
        return;
    const float3 older = Seen(Older[p].rgb), newer = Seen(Newer[p].rgb);
    [branch] if (Most(older, newer) > kSame)
    {
        Still[p] = 0;
        return;
    }
    uint count = fresh ? 0 : Before[p] & 7, beside = 0;
    [branch] if (count < 7)
    {
        const float4 own = VectorAt(p);
        const float2 scene = fresh ? 0.0 : Scene.SampleLevel(Linear, (p + 0.5) / (4.0 * ((size + 3) / 4)), 0).xy;
        // The scene's way: this place's own, or what went on behind it, or that of what is around it
        const bool known = own.x < kCut && (dot(own.xy, own.xy) > kMoves * kMoves || (scene.x < kCut && dot(scene, scene) > kMoves * kMoves));
        bool stays = false;
        // V Motion's vectors (found) stand still on a letter by themselves, while everything around goes by
        [branch] if (found && min(dot(own.xy, own.xy), dot(own.zw, own.zw)) < 1.0)
        {
            uint moves = scene.x < kCut && dot(scene, scene) > kMoves * kMoves ? 2 : 0;
            [unroll] for (uint a = 0; a < 4; ++a)
            {
                const float2 way = VectorAt(p + 48.0 * kAround[a]).xy;
                moves += way.x < kCut && dot(way, way) > kMoves * kMoves ? 1 : 0;
            }
            stays = moves >= 2;
        }
        [loop] for (uint i = 0; i < (own.x >= kCut || found ? 0u : known ? 2u : 6u) && !stays; ++i)
        {
            const float2 way = i == 0 ? own.xy : i == 1 ? (scene.x < kCut ? scene : 0.0) : VectorAt(p + 48.0 * kAround[(i + 2) % 4]).xy, to = p + way, from = p - way;
            const bool ahead = Inside(to), behind = Inside(from);
            [branch] if (dot(way, way) > kMoves * kMoves && (ahead || behind))
            {
                const float3 there = Seen(At(Newer, to)), here = Seen(At(Older, from));
                const bool otherThere = !ahead || Most(there, older) > kOther, otherHere = !behind || Most(here, newer) > kOther;
                stays = otherThere && otherHere;
                // The next letter looks the same as this one. But that one stands, too, and there's something else close by, in both pictures
                [branch] if (!stays && (otherThere || Most(there, Seen(At(Older, to))) <= kSame) && (otherHere || Most(here, Seen(At(Newer, from))) <= kSame))
                    [loop] for (uint n = 0; n < 4 && !stays; ++n)
                        stays = Most(Seen(At(Older, p + 3.0 * kAround[n])), older) > kOther && Most(Seen(At(Newer, p + 3.0 * kAround[n])), newer) > kOther;
            }
        }
        if (stays)
            count = min(count + 2, 7);
        [branch] if (count < 3 && !fresh)
            [loop] for (uint k = 0; k < 12 && !beside; ++k)
            {
                const int2 q = clamp(int2(p) + int2(kAround[k % 4]) * int(k / 4 + 1), 0, int2(size) - 1);
                beside = (Before[q] & 7) >= 3 && Most(Seen(Older[q].rgb), older) <= 2.0 * kSame ? 8 : 0;
            }
    }
    Still[p] = count | beside;
}
