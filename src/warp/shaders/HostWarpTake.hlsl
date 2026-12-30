// SPDX-License-Identifier: GPL-3.0-or-later
// Frame Warp behind OptiScaler's XeFG output: what XeFG is given for a pair of pictures, at half the picture's size. The game's motion has nothing of
// the interface, which is drawn over the scene later and stands still. Where the game gives a picture without it, or the interface by itself, a place is
// known to belong to it. Otherwise the two pictures say so: a place that looks as it did before, and not as the motion has it, stands still.
#include "../../standalone/shaders/WarpTurn.hlsli"
Texture2D<float2> Motion : register(t0); // to the picture before
Texture2D<float3> Now : register(t1);
Texture2D<float3> Before : register(t2);
Texture2D<float3> Scene : register(t3); // Now without the interface
Texture2D<float4> Interface : register(t4);
Texture2D<float> Depth : register(t5);
Texture2D<uint> DepthBits : register(t6); // where the game gives the bits of its floats. The one of the two that isn't there reads as 0
SamplerState Linear : register(s0);
// Motion in pixels of the picture; how much stands still, -1: can't be told; 0: that is certain, -1: it is near, 0.25: certain, and it went as the motion
// has it. For WarpHold.hlsl
RWTexture2D<float4> Kept : register(u0);
// The same at 32 x 18 places. Behind them how light each is, and where its motion goes to: Rim in WarpPolicy.h. And its depth, and how
// much of it stands still by the pictures alone: Weapon there
RWBuffer<float4> Places : register(u1);
cbuffer Constants : register(b0)
{
    uint2 size; // of Kept
    uint2 grid;
    uint2 picture;
    uint2 motionBase;
    uint2 motionSize;
    float2 motionScale; // to pixels of the picture
    uint hasScene, hasInterface, hasBefore, hasDepth;
    uint2 depthBase;
    uint2 depthSize;
    float2 nearer; // Nearness(). 0, 0: nothing is held for being near
};

float Most(float3 c) { return max(c.r, max(c.g, c.b)); }
float Apart(float3 a, float3 b) { return Most(abs(a - b)) / max(1.0, Most(max(a, b))); } // a linear HDR picture goes far beyond 1

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    const float2 middle = (float2(id) + 0.5) / float2(size);
    const float2 v = Motion.Load(int3(motionBase + min(uint2(middle * float2(motionSize)), motionSize - 1), 0)) * motionScale;
    const int2 corner = int2(id * picture / size), last = int2(picture) - 1;
    float still = 0.0, guessed = 0.0, looks = -1.0;
    int i;
    if (hasBefore != 0 && all(isfinite(v)) && dot(v, v) > 1.5 * 1.5)
    {
        float same = 0.0, moved = 0.0;
        [unroll] for (i = 0; i < 4; ++i)
        {
            const int3 p = int3(min(corner + int2(i & 1, i >> 1), last), 0);
            const float3 now = Now.Load(p);
            same += Apart(now, Before.Load(p));
            moved += Apart(now, Before.SampleLevel(Linear, (float2(p.xy) + 0.5 + v) / float2(picture), 0));
        }
        if (same + moved > 0.08)
            looks = 1.0 - smoothstep(0.1, 0.35, same / (same + moved));
    }
    if (hasScene + hasInterface != 0)
    {
        [unroll] for (i = 0; i < 4; ++i)
        {
            const int3 p = int3(min(corner + int2(i & 1, i >> 1), last), 0);
            if (hasScene != 0 && Apart(Now.Load(p), Scene.Load(p)) > 0.02)
                still = 1.0;
            if (hasInterface != 0 && Interface.Load(p).a > 0.02)
                still = 1.0;
        }
        if (still == 0.0 && looks >= 0.0 && looks < 0.5)
            guessed = 0.25;
    }
    else
    {
        still = looks;
        guessed = 1.0;
    }
    float depth = 0.0;
    if (hasDepth != 0)
    {
        const int3 at = int3(depthBase + min(uint2(middle * float2(depthSize)), depthSize - 1), 0);
        depth = Depth.Load(at) + asfloat(DepthBits.Load(at));
    }
    if (any(nearer != 0.0))
    {
        const float near = Nearness(depth, nearer);
        if (near > max(still, 0.0))
        {
            still = near;
            guessed = -1.0;
        }
    }
    const float4 kept = float4(v, still, guessed);
    Kept[id] = kept;
    const uint2 g = id * grid / size;
    if (all((g * 2 + 1) * size / (grid * 2) == id))
    {
        const uint place = g.y * grid.x + g.x;
        Places[place] = kept;
        float2 light = 0.0;
        if (hasBefore != 0 && all(isfinite(v)))
            [unroll] for (i = 0; i < 4; ++i)
            {
                const float2 p = float2(corner) + 1.0 + float2(i & 1 ? 3.0 : -3.0, i >> 1 ? 3.0 : -3.0);
                light += float2(dot(Now.SampleLevel(Linear, p / float2(picture), 0), 0.25), dot(Before.SampleLevel(Linear, (p + v) / float2(picture), 0), 0.25));
            }
        Places[grid.x * grid.y + place] = float4(light, depth, looks);
    }
}
