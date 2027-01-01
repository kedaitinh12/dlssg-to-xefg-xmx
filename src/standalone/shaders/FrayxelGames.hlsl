// SPDX-License-Identifier: GPL-3.0-or-later
// The game's own motion vectors beside Frayxel's (TwoMotions). Frayxel's search takes what looks most alike, which at the edges of things, on plain ground and where a
// pattern repeats isn't always what went there; the game knows that, but nothing of shadows, smoke and what is seen through a window. So a place takes the game's vector
// where that fits the two pictures about as well as the one that was found. FSR 3.1's frame interpolation (AMD FidelityFX SDK 1.1, MIT) weighs its two kinds alike.
#include "FrayxelOwn.hlsli"
Texture2D<float2> Luma : register(t2);  // x: of the older picture, y: of the newer one
Texture2D<float2> Games : register(t4); // one for 2 x 2 pixels of the newer picture: to the older one, in pixels
RWTexture2D<float4> Chosen : register(u1);

float2 Game(float2 p) { return Games[clamp(int2(floor(p * 0.5 + 0.25)), 0, int2((size + 1) / 2) - 1)]; }

// How much 6 x 6 pixels change along v. Something else is there from about 10 % on
float Change(float2 corner, float2 v, bool back)
{
    float sum = 0.0;
    [unroll] for (uint i = 0; i < 18; ++i) // every other one
    {
        const float2 at = corner + float2(i % 3 * 2 + (i / 3) % 2, i / 3);
        const float2 here = Luma[clamp(int2(at), 0, int2(size) - 1)], there = Luma.SampleLevel(Linear, (at + v + 0.5) / size, 0);
        sum += min(abs(back ? here.y - there.x : here.x - there.y), 0.1);
    }
    return sum / 18.0;
}

float2 Better(float2 corner, float2 own, float2 game, bool back)
{
    const float2 apart = game - own;
    if (!all(isfinite(game)) || dot(apart, apart) < 0.01)
        return own;
    return Change(corner, game, back) <= Change(corner, own, back) * 1.1 + 0.6 / 255.0 ? game : own;
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= (size + 3) / 4))
        return;
    float4 v = Vectors[id];
    if (v.x < kCut)
    {
        const float2 corner = float2(id) * 4.0 - 1.0, middle = float2(id) * 4.0 + 1.5;
        // To the older picture it is there as it is. Four of them are in the place: at an edge the one that fits
        float2 best = v.zw, first = 0.0;
        [unroll] for (uint i = 0; i < 4; ++i)
        {
            const float2 g = Game(float2(id) * 4.0 + float2(i & 1, i >> 1) * 2.0 + 0.5);
            if (i == 0 || dot(g - first, g - first) > 0.25)
                best = Better(corner, best, g, true);
            if (i == 0)
                first = g;
        }
        v.zw = best;
        // To the newer one it is the vector of what has come from here: that is looked for along the way
        float2 from = middle - Game(middle);
        [unroll] for (uint n = 0; n < 2; ++n)
            from = middle - Game(from);
        const float2 left = from + Game(from) - middle;
        if (Inside(from) && dot(left, left) < 1.0)
            v.xy = Better(corner, v.xy, from - middle - left, false);
    }
    Chosen[id] = v;
}
