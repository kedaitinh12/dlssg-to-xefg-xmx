// SPDX-License-Identifier: GPL-3.0-or-later
// Frame Warp behind OptiScaler's XeFG output: how near each place of the game's picture is, at half the picture's size, from its depth. 1 is where the
// picture begins, 0 endlessly far away: NearAt() in WarpPolicy.h
Texture2D<float> Depth : register(t0);
Texture2D<uint> DepthBits : register(t1); // as in HostWarpTake.hlsl, the one of the two that isn't there reads as 0
RWTexture2D<float> Near : register(u0);
cbuffer Constants : register(b0)
{
    uint2 size;
    uint2 depthBase;
    uint2 depthSize;
    float2 toNear;
};

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    const int3 at = int3(depthBase + min(uint2((float2(id) + 0.5) / float2(size) * float2(depthSize)), depthSize - 1), 0);
    const float near = (Depth.Load(at) + asfloat(DepthBits.Load(at))) * toNear.x + toNear.y;
    Near[id] = isfinite(near) ? saturate(near) : 0.0;
}
