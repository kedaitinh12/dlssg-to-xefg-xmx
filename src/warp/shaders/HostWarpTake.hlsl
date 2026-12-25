// SPDX-License-Identifier: GPL-3.0-or-later
// Frame Warp behind OptiScaler's XeFG output: what XeFG is given for a pair of pictures, at half the picture's size. The game's motion has nothing of
// the interface, which is drawn over the scene later and stands still. Where the game gives a picture without it, or the interface by itself, a place is
// known to belong to it. Otherwise the two pictures say so: a place that looks as it did before, and not as the motion has it, stands still.
Texture2D<float2> Motion : register(t0); // to the picture before
Texture2D<float3> Now : register(t1);
Texture2D<float3> Before : register(t2);
Texture2D<float3> Scene : register(t3); // Now without the interface
Texture2D<float4> Interface : register(t4);
SamplerState Linear : register(s0);
RWTexture2D<float4> Kept : register(u0); // motion in pixels of the picture; how much stands still, -1: can't be told; 0: that is certain. For WarpHold.hlsl
RWBuffer<float4> Places : register(u1);  // the same at 32 x 18 places
cbuffer Constants : register(b0)
{
    uint2 size; // of Kept
    uint2 grid;
    uint2 picture;
    uint2 motionBase;
    uint2 motionSize;
    float2 motionScale; // to pixels of the picture
    uint hasScene, hasInterface, hasBefore, unused;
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
    float still = 0.0, guessed = 0.0;
    int i;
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
    }
    else
    {
        still = -1.0;
        guessed = 1.0;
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
                still = 1.0 - smoothstep(0.1, 0.35, same / (same + moved));
        }
    }
    const float4 kept = float4(v, still, guessed);
    Kept[id] = kept;
    const uint2 g = id * grid / size;
    if (all((g * 2 + 1) * size / (grid * 2) == id))
        Places[g.y * grid.x + g.x] = kept;
}
