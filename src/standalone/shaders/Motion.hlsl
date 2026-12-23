// SPDX-License-Identifier: GPL-3.0-or-later
// The optical flow (half the picture's size, in the picture's pixels, to where it was in the picture before) as motion vectors.
Texture2D<float4> Flow : register(t0);
RWTexture2D<float2> Motion : register(u0);
cbuffer Constants : register(b0) { uint2 size; uint valid; uint unused; };

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    const float2 v = valid != 0 ? Flow.Load(int3(id, 0)).xy : float2(0.0, 0.0);
    Motion[id] = all(isfinite(v)) ? v : float2(0.0, 0.0);
}
