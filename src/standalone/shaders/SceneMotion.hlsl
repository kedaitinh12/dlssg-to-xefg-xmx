// SPDX-License-Identifier: GPL-3.0-or-later
// Motion vectors and depth for the generator, at half the picture's size, from the game's own textures (front/Scene.h). Where the game has no
// motion vectors they are the camera's where that explains the picture, and the optical flow's where it doesn't, for what moves by itself. Without
// the camera they are the flow's, as in Motion.hlsl. In the depth that goes out 1 is near.
// Where it has both the game's vectors and the optical flow (TwoMotions), the flow goes in place of a vector that the pictures speak against: FSR 3.1's frame
// interpolation (AMD FidelityFX SDK 1.1, MIT) weighs the two by how alike what each of them leads to is, and so does this, but it takes one or the other.
// With Movers.h it runs twice: it makes the motion that the search for what moves by itself starts from, and takes what that has found for the game's.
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

static const uint kFlow = 1, kDepth = 2, kVectors = 4, kReversed = 8, kCamera = 16, kBefore = 32, kHalves = 64;
static const uint kSearched = 128, kCameraFar = 256; // Vectors are what Movers.h found. The camera's depth is 1 far away, whatever Depth's is

// What stands still moves by this, by the camera, in pixels of the picture. False: it was behind the camera
bool ByCamera(uint2 id, float near, out float2 moved)
{
    const float2 uv = (float2(id) + 0.5) / float2(size);
    const float2 clip = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    const float z = (flags & kReversed) != 0 && (flags & kCameraFar) == 0 ? near : 1.0 - near;
    const float4 before = mul(float4(clip, z, 1.0), clipToPrevClip);
    moved = float2(0.0, 0.0);
    if (before.w <= 1e-6)
        return false;
    moved = (before.xy / before.w - clip) * float2(0.5, -0.5) * float2(size) * 2.0;
    return true;
}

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

float Nearness(int2 at)
{
    const float z = Depth.Load(int3(at, 0));
    return (flags & kReversed) != 0 ? z : 1.0 - z;
}

// How much the surface that the pixel is on changes around it with the motion a (x), and with b (y). Both are in half pixels of the picture
float2 ChangeOfSurface(int2 id, float2 a, float2 b)
{
    const float2 toScene = float2(sceneSize) / float2(size);
    const float here = Nearness(min(int2((float2(id) + 0.5) * toScene), int2(sceneSize) - 1));
    float2 sum = float2(0.0, 0.0);
    float count = 0.0;
    [loop] for (int i = 0; i < 25; ++i)
    {
        const int2 at = clamp(id + int2(i % 5, i / 5) - 2, 0, int2(size) - 1);
        if (abs(Nearness(min(int2((float2(at) + 0.5) * toScene), int2(sceneSize) - 1)) - here) > 0.06 * here + 1e-6)
            continue;
        const float2 middle = float2(at) + 0.5;
        const float2 was = float2(Before.SampleLevel(Smooth, (middle + a) / float2(size), 0), Before.SampleLevel(Smooth, (middle + b) / float2(size), 0));
        sum += min(abs(Now[at] - was), 12.0 / 255.0); // what was hidden has nothing to be compared with
        count += 1.0;
    }
    return sum / max(count, 1.0);
}

// The same without how light the two pictures are on average there: a light that goes on, or a picture that fades, makes every motion look wrong alike
float2 ChangeOfDetail(int2 id, float2 a, float2 b)
{
    const float2 toScene = float2(sceneSize) / float2(size);
    const float here = Nearness(min(int2((float2(id) + 0.5) * toScene), int2(sceneSize) - 1));
    float2 apart[25], sum = float2(0.0, 0.0);
    float count = 0.0;
    int i;
    [unroll] for (i = 0; i < 25; ++i)
    {
        const int2 at = clamp(id + int2(i % 5, i / 5) - 2, 0, int2(size) - 1);
        const float2 middle = float2(at) + 0.5;
        const bool same = abs(Nearness(min(int2(middle * toScene), int2(sceneSize) - 1)) - here) <= 0.06 * here + 1e-6;
        // What isn't of the surface counts for nothing, and is marked by more than two pictures can differ by
        apart[i] = same ? Now[at] - float2(Before.SampleLevel(Smooth, (middle + a) / float2(size), 0), Before.SampleLevel(Smooth, (middle + b) / float2(size), 0)) : 1000.0;
        sum += same ? apart[i] : 0.0;
        count += same ? 1.0 : 0.0;
    }
    const float2 mean = sum / max(count, 1.0);
    sum = float2(0.0, 0.0);
    [unroll] for (i = 0; i < 25; ++i)
        sum += apart[i].x < 500.0 ? min(abs(apart[i] - mean), 12.0 / 255.0) : 0.0;
    return sum / max(count, 1.0);
}

// A game's vectors don't know of shadows, smoke and what is seen through a window, nor of what its shaders move without saying so. Nor does a vector lead to
// anything where the place was hidden a picture ago. There the flow has found nothing that fits much better either, and the game's stays
float2 GamesOrFound(uint2 id, float2 game, float2 found)
{
    if (!all(isfinite(found)))
        return game;
    if (!all(isfinite(game)))
        return found;
    const float2 apart = found - game;
    if (dot(apart, apart) < 1.0)
        return game;
    const float2 change = ChangeOfDetail(int2(id), game * 0.5, found * 0.5);
    return change.y * 2.0 + 2.0 / 255.0 < change.x ? found : game;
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
        {
            v = expected = Vectors.Load(int3(best, 0)) * toPicture;
            if ((flags & kSearched) != 0) // the interface was found to stand still, too: what is behind it moves as the camera says
                ByCamera(id, near, expected);
            else if ((flags & kFlow) != 0)
                v = GamesOrFound(id, v, Flow.Load(int3(id, 0)).xy);
        }
        else if ((flags & kCamera) != 0 && ByCamera(id, near, expected))
        {
            // The camera's is exact, and right for what was hidden a picture ago, too. The flow only has the word where it's clearly better
            if ((flags & kFlow) == 0)
                v = expected;
            else if (all(isfinite(expected)))
            {
                const float2 change = ChangeOfSurface(int2(id), expected * 0.5, v * 0.5);
                if (change.x <= change.y * 1.25 + 0.5 / 255.0)
                    v = expected;
            }
        }
        // The interface is in the picture, but the depth and the vectors don't know of it: it stands still on the screen while the scene behind
        // it moves. It is in front of everything. What was found to move isn't it
        if ((flags & kBefore) != 0 && all(isfinite(expected)) && dot(expected, expected) > 1.0 && ((flags & kSearched) == 0 || dot(v, v) < 0.25))
        {
            const float still = Change(int2(id), float2(0.0, 0.0));
            if (still < 0.006 && Change(int2(id), expected * 0.5) > still * 2.0 + 0.012)
            {
                v = float2(0.0, 0.0);
                near = 1.0;
            }
        }
    }
    if ((flags & kHalves) != 0) // in pixels of this size
        v *= 0.5;
    Motion[id] = all(isfinite(v)) ? v : float2(0.0, 0.0);
    Near[id] = near;
}
