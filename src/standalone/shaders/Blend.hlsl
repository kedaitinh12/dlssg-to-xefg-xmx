// SPDX-License-Identifier: GPL-3.0-or-later
// For the tests only: a frame between two pictures without XeFG, which needs Intel's dll. A mix of the two that says how far between it is.
Texture2D<float4> Before : register(t0);
Texture2D<float4> After : register(t1);
RWTexture2D<float4> Frame : register(u0);
cbuffer Constants : register(b0) { uint2 size; float share; uint unused; };

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= size))
        return;
    Frame[id] = lerp(Before.Load(int3(id, 0)), After.Load(int3(id, 0)), share);
}
