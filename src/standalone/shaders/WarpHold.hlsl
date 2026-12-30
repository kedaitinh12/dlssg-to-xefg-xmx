// SPDX-License-Identifier: GPL-3.0-or-later
// Frame Warp: what stands still on the screen while the view turns, learned from picture to picture. The interface, a weapon, the inside of a
// car, the hero seen from behind: that isn't turned with the rest. At the size of the motion, half the picture's.
#include "WarpTurn.hlsli"
// In pixels of the picture, to the one before. The standalone's has no more than that, which reads as 0 and 1 for the rest. Of HostWarpTake.hlsl there is
// z: how much stands still by the pictures, -1: they can't tell. w = 0: that is certain, it is the interface. w = -1: it is near. w = 0.25: it isn't the
// interface for certain, and the pictures say that it went as the motion has it
Texture2D<float4> Motion : register(t0);
Texture2D<float2> Before : register(t1); // x: how much is held. y: how much is known to go with the view, whatever is held around it
Texture2D<float> Depth : register(t2); // of the standalone, where the game's own is known
RWTexture2D<float2> Held : register(u0);
RWTexture2D<float> Wide : register(u1);  // the same with its neighbours: what is thin doesn't lose its edges
cbuffer Constants : register(b0)
{
    uint2 size;
    float2 picture;
    float4 turn;   // of the view, from the picture before to this one
    float focal;
    uint learn;    // 0: nothing is known about this picture
    uint fresh;    // 1: nothing was learned yet
    uint near;     // 1: something may be held for being near, by Motion or by Depth
    uint4 cells[9]; // 32 x 18 places, two bits for each: 1 is held, 2 isn't, 3 is held sooner (src/warp/WarpPolicy.h, Figure)
    float2 nearer;  // Nearness()
    float2 sway;    // how what is held moves by itself (src/warp/WarpPolicy.h, Figure::Sway)
#ifdef ORBITS
    float3 around;  // of a camera that goes around the hero: Way there. Depth is HostWarpNear.hlsl's then
    float unused;
#endif
};

// How much of these three there is at a place
float3 Figure(float2 middle)
{
    const float2 at = middle * float2(32.0, 18.0) - 0.5, f = frac(at);
    float3 sum = 0.0;
    [unroll] for (int i = 0; i < 4; ++i)
    {
        const uint2 c = uint2(clamp(int2(floor(at)) + int2(i & 1, i >> 1), 0, int2(31, 17)));
        const uint n = c.y * 32 + c.x, word = n / 16, what = cells[word / 4][word % 4] >> n % 16 * 2 & 3;
        sum += float3(what == 1, what == 2, what == 3) * ((i & 1 ? f.x : 1.0 - f.x) * (i >> 1 ? f.y : 1.0 - f.y));
    }
    return sum;
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    float held = fresh != 0 ? 0.0 : Before[id].x, goes = fresh != 0 ? 0.0 : Before[id].y;
    const float4 m = Motion[id];
    const int2 last = int2(size) - 1;
    int i;
    if (learn != 0)
    {
        const float2 p = (float2(id) + 0.5) / float2(size) * picture - picture * 0.5;
#ifdef ORBITS
        const float2 way = Turned(p, turn, focal, around * Depth[id]) - p; // what is near turns less, and the hero not at all
#else
        const float2 way = Turned(p, turn, focal) - p; // if it turned with the view
#endif
        const float moves = length(way);
        if (moves > 1.5 && all(isfinite(m.xy)))
        {
            const float sure = saturate(moves / 4.0);
            const float still = max(1.0 - smoothstep(0.2, 0.5, min(length(m.xy), length(m.xy - sway)) / moves), m.w > 0.0 ? m.z : 0.0);
            // What went just as the view turned, by the motion and by the pictures, is the scene. That is worth more than what was here before: a
            // weapon that sways doesn't leave a trail of the scene that is held. In a slow turn the weapon can go like that itself
            const float slow = picture.y / 720.0;
            const float with = (1.0 - smoothstep(0.15, 0.35, length(m.xy - way) / moves)) * saturate((moves - 4.0 * slow) / (6.0 * slow)) *
                (m.w <= 0.0 ? 0.0 : m.w < 0.5 ? 1.0 : m.z < 0.0 ? 0.0 : 1.0 - smoothstep(0.3, 0.6, m.z));
            // And next to what is held it takes less to be held as well: it has come there with the sway
            float beside = 0.0;
            if (fresh == 0)
                [unroll] for (i = 0; i < 9; ++i)
                    beside = max(beside, Before[clamp(int2(id) + (int2(i % 3, i / 3) - 1) * 2, 0, last)].x);
            held += (still - held) * (still > held ? 0.2 + 0.6 * smoothstep(0.4, 0.8, beside) : m.z < 0.0 ? 0.03 : 0.3 + 0.6 * with) * sure;
            goes += (with - goes) * (with > goes ? 0.7 : 0.8) * sure;
        }
    }
    Held[id] = float2(held, goes);
    float wide = held;
    if (fresh == 0)
        [unroll] for (i = 0; i < 9; ++i)
            wide = max(wide, Before[clamp(int2(id) + int2(i % 3, i / 3) - 1, 0, last)].x * (1.0 - goes));
    const float3 figure = Figure((float2(id) + 0.5) / float2(size));
    wide = max(saturate(wide * (1.0 + figure.z)) * (1.0 - figure.y), figure.x * (1.0 - goes));
    if ((m.w >= 0.0 && m.w < 0.5) || near != 0)
        [unroll] for (int j = 0; j < 9; ++j)
        {
            const int2 at = clamp(int2(id) + int2(j % 3, j / 3) - 1, 0, last);
            const float4 n = Motion[at];
            wide = max(wide, max(n.w <= 0.0 ? n.z : 0.0, Nearness(Depth[at], nearer)));
        }
    Wide[id] = wide;
}
