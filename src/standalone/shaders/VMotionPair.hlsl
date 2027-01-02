// SPDX-License-Identifier: GPL-3.0-or-later
// VMotion::Pairs(): one for 4 x 4 pixels, from the older picture to the newer one and back, as Frayxel has them
#include "VMotionWiden.hlsli"

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= cells))
        return;
    const float2 at = min(float2(id) * 2.0 + 0.5, float2(size) - 1.0);
    Found[id] = float4(Widen(true, at), Widen(false, at));
}
