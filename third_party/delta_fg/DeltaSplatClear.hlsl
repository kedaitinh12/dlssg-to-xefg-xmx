// SPDX-License-Identifier: GPL-3.0-or-later
// D3D12 compute zero-clear for splat and HUD buffers (cs_6_4) -> D12SplatClear.dxil.
// 64 threads x Store4 = 1024 bytes per threadgroup; uses 2D dispatch (groupsX * groupId.y + groupId.x)
// so 4K+ grids stay well below D3D12's 65535 per-dimension group limit.

#include "DeltaMotionMap.hlsli"

cbuffer SplatClearParams : register(b0)
{
    uint totalBytes;
    uint groupsX;
    uint pad0;
    uint pad1;
    uint4 pad2;
    uint4 pad3;
};

RWByteAddressBuffer dst : register(u12);

[RootSignature(DELTA_OPTICAL_SPLAT_ROOT_SIG)]
[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint groupIndex : SV_GroupIndex)
{
    const uint linearGroup = groupId.y * groupsX + groupId.x;
    const uint byteOff = (linearGroup * 64u + groupIndex) * 16u;
    if (byteOff + 16u <= totalBytes)
    {
        dst.Store4(byteOff, uint4(0u, 0u, 0u, 0u));
        return;
    }
    for (uint o = byteOff; o + 4u <= totalBytes; o += 4u)
        dst.Store(o, 0u);
}
