// SPDX-License-Identifier: GPL-3.0-or-later
// Whether two pictures are the same, four pixels at a time. Where they differ the mark is written, a new number for every two pictures, so
// that nothing has to be cleared. After DuplicateFrameCS.hlsl of Magpie (Blinue and contributors, GPL-3.0).
Texture2D<float4> Now : register(t0);
Texture2D<float4> Before : register(t1);
RWBuffer<uint> Other : register(u0); // the mark, where the pictures differ
SamplerState Linear : register(s0);
cbuffer Constants : register(b0) { uint2 size; uint mark; uint unused; };

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id * 2 >= size) || Other[0] == mark)
        return;
    const float2 at = float2(id * 2 + 1) / float2(size);
    if (any(Now.GatherRed(Linear, at) != Before.GatherRed(Linear, at)) || any(Now.GatherGreen(Linear, at) != Before.GatherGreen(Linear, at)) ||
        any(Now.GatherBlue(Linear, at) != Before.GatherBlue(Linear, at)))
        Other[0] = mark;
}
