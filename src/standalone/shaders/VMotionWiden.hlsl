// SPDX-License-Identifier: GPL-3.0-or-later
// VMotion::Flow(): one vector for 2 x 2 pixels
#include "VMotionWiden.hlsli"

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (all(id < cells))
        Found[id] = float4(Widen(false, float2(id)), 1.0, 1.0);
}
