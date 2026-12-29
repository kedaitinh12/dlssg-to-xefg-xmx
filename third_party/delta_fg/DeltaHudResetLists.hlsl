// SPDX-License-Identifier: GPL-3.0-or-later
// Resets the 7 indirect-dispatch list headers in `lists` to {64, 0, 1, 0}, and the counts of STATS, before each generated frame.
// Always the first use of both buffers in a command list: whatever was left, they are written as UAVs from here on.
// D3D12 cs_6_4 -> D12HudResetLists.dxil (layout: hud_reset).

#include "DeltaHudLists.hlsli"

RWByteAddressBuffer listsWrite : register(u12);
RWByteAddressBuffer statsBuf   : register(u17);

[RootSignature(DELTA_OPTICAL_HUD_RESET_ROOT_SIG)]
[numthreads(28, 1, 1)] // HudListHeader
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint i = tid.x;
    if (i >= HudListHeader)
        return;
    const uint field = i & 3u;
    const uint val = (field == 0u) ? 64u : ((field == 2u) ? 1u : 0u);
    listsWrite.Store(i * 4u, val);
    if (i < 8u)
        statsBuf.Store(i * 4u, 0u);
}
