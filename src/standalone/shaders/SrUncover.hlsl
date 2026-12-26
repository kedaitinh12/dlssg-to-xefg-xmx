// SPDX-License-Identifier: GPL-3.0-or-later
// Before super resolution (front/UpscalerSteady.cpp): what a thing in front has just uncovered gets a motion vector that points off the screen, so
// that every upscaler starts there from the new picture instead of taking the thing's color from the ones before. The idea is UnityUpscalerBridge's.
Texture2D<float> Depth : register(t0);
Texture2D<float2> Motion : register(t1); // to the picture before
Texture2D<float> DepthBefore : register(t2);
RWTexture2D<float2> Changed : register(u0);
RWTexture2D<float> DepthNow : register(u1);
cbuffer Constants : register(b0)
{
    uint2 size;   // of the part that was drawn
    float2 scale; // a stored vector times this is in its pixels
    float nearPlane;
    float farPlane;
    uint inverted; // 1 is near
    uint restart;  // there is no picture before
};

float Away(float depth)
{
    const float span = farPlane - nearPlane;
    return nearPlane * farPlane / max(inverted != 0 ? nearPlane + depth * span : farPlane - depth * span, 1e-6);
}

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    const float depth = Depth.Load(int3(id, 0));
    float2 stored = Motion.Load(int3(id, 0));
    const float2 was = float2(id) + stored * scale; // the pixel's middle, less half a pixel
    if (restart == 0 && abs(scale.x) > 1e-6 && all(was >= 0.0) && all(was <= float2(size) - 1.0))
    {
        // Even the farthest of what was there is nearer than what is there now
        const int2 first = int2(was), last = int2(size) - 1;
        float farthest = 0.0;
        [unroll] for (int i = 0; i < 4; ++i)
            farthest = max(farthest, Away(DepthBefore.Load(int3(min(first + int2(i & 1, i >> 1), last), 0))));
        if (farthest < 0.9 * Away(depth))
            stored = float2(2.0 * size.x / scale.x, 0.0);
    }
    Changed[id] = stored;
    DepthNow[id] = depth;
}
