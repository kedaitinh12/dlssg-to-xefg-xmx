// SPDX-License-Identifier: GPL-3.0-or-later
// The strips along the edges of a frame that was made between two pictures. What comes into the view or leaves it is only in one of the two
// there, and the generator mixes it with what it finds at the other one's border. Here it is taken from the picture that has it, along the
// motion. What both have, what stands still and what isn't sure stays as the generator made it.
Texture2D<float4> Now : register(t0);
Texture2D<float4> Before : register(t1);
Texture2D<float2> Motion : register(t2); // from the newer picture to the older one, in its pixels
RWTexture2D<float4> Frame : register(u0);
SamplerState Smooth : register(s0);
cbuffer Constants : register(b0)
{
    int2 size;
    int2 motionSize;
    int2 from; // the strip
    int2 extent;
    float share; // how far the frame is from the older picture to the newer one
    float inset; // pixels. Not 0: the motion is an optical flow, which has nothing to compare where something comes in, and as far as this around it
};

// The motion at a place, or where it is known: this far from the edges
float2 Moved(float2 at, float2 rim)
{
    at = clamp(at, rim, float2(size) - rim - 0.5);
    return Motion.Load(int3(clamp(int2(at / float2(size) * float2(motionSize)), 0, motionSize - 1), 0));
}

bool In(float2 at) { return all(at >= 0.0) && all(at <= float2(size)); }

// Whether the two pictures are the same here, as under an interface: at this place, and at two of those around it, or it is by chance. Not at
// all of them: at the border of the interface some are beside it
bool Still(float2 at)
{
    static const int2 around[5] = { int2(0, 0), int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2) };
    int same = 0;
    bool here = false;
    [unroll] for (int i = 0; i < 5; ++i)
    {
        const int3 p = int3(clamp(int2(at) + around[i], 0, size - 1), 0);
        const float3 a = Now.Load(p).rgb, b = Before.Load(p).rgb;
        const bool is = all(abs(a - b) <= 0.006 * max(1.0, max(abs(a), abs(b))));
        same += is ? 1 : 0;
        here = i == 0 ? is : here;
    }
    return here && same >= 3;
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    const int2 p = from + int2(id);
    if (any(int2(id) >= extent) || any(p >= size))
        return;
    const float2 at = float2(p) + 0.5;
    const float2 rim = inset > 0.0 ? min(inset + abs(Moved(at, float2(4.0 * inset, 4.0 * inset))), 0.25 * float2(size)) : float2(0.0, 0.0);
    float2 v = Moved(at, rim);
    v = Moved(at - v * (1.0 - share), rim);
    if (!all(isfinite(v)) || dot(v, v) < 0.25)
        return;
    const float2 newer = at - v * (1.0 - share), older = at + v * share;
    const bool inNewer = In(newer), inOlder = In(older);
    if (inNewer == inOlder)
        return;
    // The same motion further in, or this is the border of something that moves its own way
    const float2 middle = 0.5 * float2(size);
    const float2 further = Moved(at + clamp(middle - at, -12.0, 12.0) * float2(abs(middle - at) > middle - 64.0), rim);
    if (dot(further - v, further - v) > max(1.0, 0.04 * dot(v, v)))
        return;
    if (Still(at) || Still(inNewer ? newer : older))
        return;
    Frame[p] = inNewer ? Now.SampleLevel(Smooth, newer / float2(size), 0) : Before.SampleLevel(Smooth, older / float2(size), 0);
}
