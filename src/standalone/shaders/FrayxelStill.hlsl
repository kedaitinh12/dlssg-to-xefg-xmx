// SPDX-License-Identifier: GPL-3.0-or-later
// What stands still on the screen while the scene goes by under it: a game's interface, drawn into the picture. That two pictures are the same at a pixel
// says nothing by itself, as the sky is, too. But where the scene goes some way, and what lies that way is clearly something else in both pictures, the
// pixel doesn't go along. It counts from the second pair on that this is so, and until the pixel changes or goes with the scene again.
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
    uint count = fresh ? 0 : Before[p];
    const float3 older = Seen(Older[p].rgb), newer = Seen(Newer[p].rgb);
    [branch] if (Most(older, newer) > kSame)
        count = 0;
    else
    {
        const float4 own = VectorAt(p);
        [branch] if (own.x < kCut)
        {
            bool edge = false; // there's something else close by, in both pictures
            [unroll] for (uint n = 0; n < 4; ++n)
                edge = edge || (Most(Seen(At(Older, p + 3.0 * kAround[n])), older) > kOther && Most(Seen(At(Newer, p + 3.0 * kAround[n])), newer) > kOther);
            const float2 scene = fresh ? 0.0 : Scene.SampleLevel(Linear, (p + 0.5) / (4.0 * ((size + 3) / 4)), 0).xy;
            bool stays = false;
            [loop] for (uint i = 0; i < 6 && !stays; ++i)
            {
                const float2 way = i == 0 ? own.xy : i == 1 ? (scene.x < kCut ? scene : 0.0) : VectorAt(p + 48.0 * kAround[(i + 2) % 4]).xy, to = p + way, from = p - way;
                const bool ahead = Inside(to), behind = Inside(from);
                [branch] if (dot(way, way) > kMoves * kMoves && (ahead || behind))
                {
                    const float3 there = Seen(At(Newer, to)), here = Seen(At(Older, from));
                    const bool other = (!ahead || Most(there, older) > kOther) && (!behind || Most(here, newer) > kOther);
                    // The next letter looks the same as this one. But that one stands, too
                    const bool letters = edge && (!ahead || Most(there, older) > kOther || Most(there, Seen(At(Older, to))) <= kSame) &&
                        (!behind || Most(here, newer) > kOther || Most(here, Seen(At(Newer, from))) <= kSame);
                    stays = other || letters;
                }
            }
            if (stays)
                count = min(count + 2, 7);
            else if (dot(own.xy, own.xy) > kMoves * kMoves && count)
                --count;
        }
    }
    Still[p] = count;
}
