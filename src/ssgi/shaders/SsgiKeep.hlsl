// SPDX-License-Identifier: GPL-3.0-or-later
// A pixel looks in few directions, others in every frame. What the frames before found is taken along with what has moved
#include "Ssgi.hlsli"
Texture2D<float4> Found : register(t0);
Texture2D<float> Far : register(t1);
Texture2D<float2> Motion : register(t2);
Texture2D<float4> Kept : register(t3);
Texture2D<float> FarKept : register(t4);
Texture2D<float> AgeKept : register(t5);
RWTexture2D<float4> Now : register(u0);
RWTexture2D<float> FarNow : register(u1);
RWTexture2D<float> AgeNow : register(u2);

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    const float z = Far.Load(int3(id, 0));
    const float4 found = Found.Load(int3(id, 0));
    float4 kept = float4(0.0, 0.0, 0.0, 0.0);
    float age = 0.0, sum = 0.0;
    const float2 moved = Motion.Load(int3((float2(id) + 0.5) * motionTo, 0)) * motionScale;
    if ((flags & kRestart) == 0 && z < kSky && all(isfinite(moved)))
    {
        // Each of the four pixels that it was between counts if the same thing was there: it may have come nearer, but not by much
        const float2 was = (float2(id) + 0.5 + moved) * resized - 0.5;
        const int2 sizeWas = int2(float2(size) * resized + 0.5);
        const float2 corner = floor(was), part = was - corner;
        [unroll] for (int i = 0; i < 4; ++i)
        {
            const int2 at = int2(corner) + int2(i & 1, i >> 1);
            if (any(at < 0) || any(at >= sizeWas))
                continue;
            const float before = FarKept.Load(int3(at, 0));
            if (abs(before - z) > 0.08 * z)
                continue;
            const float w = ((i & 1) != 0 ? part.x : 1.0 - part.x) * ((i >> 1) != 0 ? part.y : 1.0 - part.y);
            kept += Kept.Load(int3(at, 0)) * w;
            age += AgeKept.Load(int3(at, 0)) * w;
            sum += w;
        }
    }
    float4 result = found;
    if (sum > 0.05)
    {
        kept /= sum;
        age /= sum;
        // Light that has gone is let go: not further from what the pixels around find now than they are from each other
        float4 middle = float4(0.0, 0.0, 0.0, 0.0), square = float4(0.0, 0.0, 0.0, 0.0);
        float count = 0.0;
        [unroll] for (int y = -2; y <= 2; ++y)
            [unroll] for (int x = -2; x <= 2; ++x)
            {
                const int2 at = clamp(int2(id) + int2(x, y) * 2, 0, int2(size) - 1);
                if (abs(Far.Load(int3(at, 0)) - z) > 0.08 * z)
                    continue;
                const float4 v = Found.Load(int3(at, 0));
                middle += v;
                square += v * v;
                count += 1.0;
            }
        middle /= max(count, 1.0);
        const float4 spread = sqrt(max(square / max(count, 1.0) - middle * middle, 0.0)) * 1.5 + 0.02 * middle + 0.002;
        if (count >= 6.0)
            kept = clamp(kept, middle - spread, middle + spread);
        result = lerp(kept, found, 1.0 / (min(age, most - 1.0) + 1.0));
        age = min(age, most - 1.0);
    }
    else
        age = 0.0;
    Now[id] = all(isfinite(result)) ? result : float4(0.0, 0.0, 0.0, 1.0);
    FarNow[id] = z;
    AgeNow[id] = age + 1.0;
}
