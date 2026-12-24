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
    float inset; // pixels: nearer to the edge than this the motion isn't known, as of an optical flow that has nothing to compare there
};

float2 Moved(float2 at)
{
    at = clamp(at, inset, float2(size) - inset);
    return Motion.Load(int3(clamp(int2(at / float2(size) * float2(motionSize)), 0, motionSize - 1), 0));
}

bool In(float2 at) { return all(at >= 0.0) && all(at <= float2(size)); }

// Whether the two pictures are the same here, as under an interface
bool Still(float2 at)
{
    const int3 p = int3(clamp(int2(at), 0, size - 1), 0);
    const float3 a = Now.Load(p).rgb, b = Before.Load(p).rgb;
    return all(abs(a - b) <= 0.006 * max(1.0, max(abs(a), abs(b))));
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    const int2 p = from + int2(id);
    if (any(int2(id) >= extent) || any(p >= size))
        return;
    const float2 at = float2(p) + 0.5;
    float2 v = Moved(at);
    v = Moved(at - v * (1.0 - share));
    if (!all(isfinite(v)) || dot(v, v) < 0.25)
        return;
    const float2 newer = at - v * (1.0 - share), older = at + v * share;
    const bool inNewer = In(newer), inOlder = In(older);
    if (inNewer == inOlder)
        return;
    // The same motion further in, or this is the border of something that moves its own way
    const float2 middle = 0.5 * float2(size);
    const float2 further = Moved(at + clamp(middle - at, -12.0, 12.0) * float2(abs(middle - at) > middle - 64.0));
    if (dot(further - v, further - v) > max(1.0, 0.04 * dot(v, v)))
        return;
    if (Still(at) || Still(inNewer ? newer : older))
        return;
    Frame[p] = inNewer ? Now.SampleLevel(Smooth, newer / float2(size), 0) : Before.SampleLevel(Smooth, older / float2(size), 0);
}
