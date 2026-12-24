// SPDX-License-Identifier: GPL-3.0-or-later
// Frame Warp: what stands still on the screen while the view turns, learned from picture to picture. The interface, a weapon, the inside of a
// car, the hero seen from behind: that isn't turned with the rest. At the size of the motion, half the picture's.
#include "WarpTurn.hlsli"
Texture2D<float2> Motion : register(t0); // in pixels of the picture, to the one before
Texture2D<float> Before : register(t1);
RWTexture2D<float> Held : register(u0);
RWTexture2D<float> Wide : register(u1);  // the same with its neighbours: what is thin doesn't lose its edges
cbuffer Constants : register(b0)
{
    uint2 size;
    float2 picture;
    float4 turn;   // of the view, from the picture before to this one
    float focal;
    uint learn;    // 0: nothing is known about this picture
    uint fresh;    // 1: nothing was learned yet
    uint unused;
};

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    float held = fresh != 0 ? 0.0 : Before[id];
    if (learn != 0)
    {
        const float2 p = (float2(id) + 0.5) / float2(size) * picture - picture * 0.5;
        const float moves = length(Turned(p, turn, focal) - p); // if it turned with the view
        const float2 m = Motion[id];
        if (moves > 1.5 && all(isfinite(m)))
        {
            const float still = 1.0 - smoothstep(0.2, 0.5, length(m) / moves);
            held += (still - held) * (still > held ? 0.2 : 0.3) * saturate(moves / 4.0);
        }
    }
    Held[id] = held;
    float wide = held;
    if (fresh == 0)
        [unroll] for (int i = 0; i < 9; ++i)
            wide = max(wide, Before[clamp(int2(id) + int2(i % 3, i / 3) - 1, 0, int2(size) - 1)]);
    Wide[id] = wide;
}
