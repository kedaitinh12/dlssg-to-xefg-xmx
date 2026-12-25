// SPDX-License-Identifier: GPL-3.0-or-later
// Motion vectors and depth for the generator, at half the picture's size, from the game's own textures (front/Scene.h). Where the game has no
// motion vectors they are the optical flow's, as in Motion.hlsl. In the depth that goes out 1 is near.
Texture2D<float4> Flow : register(t0);
Texture2D<float> Depth : register(t1);
Texture2D<float2> Vectors : register(t2);
Texture2D<float> Now : register(t3);    // the two pictures' brightness, at half their size
Texture2D<float> Before : register(t4);
RWTexture2D<float2> Motion : register(u0);
RWTexture2D<float> Near : register(u1);
SamplerState Smooth : register(s0);
cbuffer Constants : register(b0)
{
    uint2 size;
    uint2 sceneSize;
    float2 toPicture; // the game's vectors to pixels of the picture
    uint flags;
    uint unused;
    row_major float4x4 clipToPrevClip;
};

static const uint kFlow = 1, kDepth = 2, kVectors = 4, kReversed = 8, kCamera = 16, kBefore = 32;

// How much a small window changes when the picture before is moved by v, in half pixels of the picture
float Change(int2 id, float2 v)
{
    float sum = 0.0;
    [unroll] for (int i = 0; i < 9; ++i)
    {
        const int2 at = clamp(id + int2(i % 3, i / 3) - 1, 0, int2(size) - 1);
        sum += abs(Now[at] - Before.SampleLevel(Smooth, (float2(at) + 0.5 + v) / float2(size), 0));
    }
    return sum / 9.0;
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    float near = 0.5; // nothing says how far away things are, so everything is equally far
    float2 v = (flags & kFlow) != 0 ? Flow.Load(int3(id, 0)).xy : float2(0.0, 0.0);
    float2 expected = float2(0.0, 0.0); // what the scene does here, by the game
    if ((flags & kDepth) != 0)
    {
        // The nearest of the texels under the pixel, and its vector with it: the edge of a thing is the thing's
        uint2 best = uint2(0, 0);
        near = -1.0;
        [unroll] for (uint i = 0; i < 4; ++i)
        {
            const uint2 at = min(uint2((float2(id) + 0.25 + 0.5 * float2(i & 1, i >> 1)) / float2(size) * float2(sceneSize)), sceneSize - 1);
            const float z = Depth.Load(int3(at, 0));
            const float d = (flags & kReversed) != 0 ? z : 1.0 - z;
            if (d > near)
            {
                near = d;
                best = at;
            }
        }
        near = saturate(near);
        if ((flags & kVectors) != 0)
            v = expected = Vectors.Load(int3(best, 0)) * toPicture;
        else if ((flags & kCamera) != 0)
        {
            const float2 uv = (float2(id) + 0.5) / float2(size);
            const float2 clip = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
            const float4 before = mul(float4(clip, (flags & kReversed) != 0 ? near : 1.0 - near, 1.0), clipToPrevClip);
            if (before.w > 1e-6)
                expected = (before.xy / before.w - clip) * float2(0.5, -0.5) * float2(size) * 2.0;
        }
        // The interface is in the picture, but the depth and the vectors don't know of it: it stands still on the screen while the scene behind
        // it moves. It is in front of everything
        if ((flags & kBefore) != 0 && all(isfinite(expected)) && dot(expected, expected) > 1.0)
        {
            const float still = Change(int2(id), float2(0.0, 0.0));
            if (still < 0.006 && Change(int2(id), expected * 0.5) > still * 2.0 + 0.012)
            {
                v = float2(0.0, 0.0);
                near = 1.0;
            }
        }
    }
    Motion[id] = all(isfinite(v)) ? v : float2(0.0, 0.0);
    Near[id] = near;
}
