// SPDX-License-Identifier: GPL-3.0-or-later
// Frame Warp behind OptiScaler's XeFG output. XeFG may show its frames on a queue that can't draw, so it is a compute shader.
#include "../../standalone/shaders/WarpPicture.hlsli"
RWTexture2D<float4> Shown : register(u0);

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (all(id < uint2(size)))
        Shown[id] = Picture(float2(id) + 0.5);
}
