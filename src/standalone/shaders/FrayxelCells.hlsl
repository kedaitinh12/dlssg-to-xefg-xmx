// SPDX-License-Identifier: GPL-3.0-or-later
// How many of a vector's 4 x 4 pixels stand still on the screen, for FrayxelBehind.hlsl
#include "FrayxelOwn.hlsli"
Texture2D<uint> Still : register(t4);
RWTexture2D<uint> Cells : register(u1);

[numthreads(8, 8, 1)]
void main(uint2 id : SV_DispatchThreadID)
{
    if (any(id >= (size + 3) / 4))
        return;
    uint count = 0;
    [unroll] for (uint i = 0; i < 16; ++i)
        count += Still[id * 4 + uint2(i % 4, i / 4)] >= 3 ? 1 : 0;
    Cells[id] = count;
}
