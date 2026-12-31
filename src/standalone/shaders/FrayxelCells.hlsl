// SPDX-License-Identifier: GPL-3.0-or-later
// How many of a vector's 4 x 4 pixels stand still on the screen, for FrayxelBehind.hlsl. And to the right of these whether any does in 32 x 32 pixels
#include "FrayxelOwn.hlsli"
Texture2D<uint> Still : register(t4);
RWTexture2D<uint> Cells : register(u1);
groupshared uint All;

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID, uint2 block : SV_GroupID, uint index : SV_GroupIndex)
{
    if (index == 0)
        All = 0;
    GroupMemoryBarrierWithGroupSync();
    const uint2 all_ = (size + 3) / 4;
    if (all(id < all_))
    {
        uint count = 0;
        [unroll] for (uint i = 0; i < 16; ++i)
            count += Still[id * 4 + uint2(i % 4, i / 4)] >= 3 ? 1 : 0;
        Cells[id] = count;
        InterlockedAdd(All, count);
    }
    GroupMemoryBarrierWithGroupSync();
    if (index == 0)
        Cells[uint2(all_.x + block.x, block.y)] = All ? 1 : 0;
}
