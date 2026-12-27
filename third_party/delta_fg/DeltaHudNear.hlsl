// SPDX-License-Identifier: GPL-3.0-or-later
// Port of Valarck82/Delta-FG Build 78 (kernels/DeltaHudNear.comp, GPL-3.0), and xefg-FakeMichau-tuned-by-Valarck (v17), to HLSL cs_6_4.
// Writes TrialTiles list via root UAV u16. In the tiles that it leaves out the layer isn't used.
// D3D12 cs_6_4 -> D12HudNear.dxil (layout: hud_warp).

cbuffer HudWarpParams : register(b6)
{
    uint4 unused0;
    uint4 source;
    uint4 origin;
    uint4 limit;        // words 12..13 = output width, height
    uint4 splat;
    float4 inverse;
    float4 flowStep;
    uint4 flowLast;     // .w = stamp + (prevConsecutive ? 256 : 0)
    float4 size;
    float4 cells;
    float4 motionScale;
    int4 motionOrigin;
    uint4 pad0[3];
    uint mapStride;
    uint mapRows;
    uint tilesX;
    uint tilesY;
};

RWByteAddressBuffer listsWrite : register(u16);
RWByteAddressBuffer wideCurr   : register(u19);
RWByteAddressBuffer waysPrev   : register(u20);
RWByteAddressBuffer waysCurr   : register(u21);

#define DELTA_HUD_LISTS_WRITES
#include "DeltaHudLists.hlsli"

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint2 tile = tid.xy;
    const uint2 tileDims = tilesOf(limit.xy);
    if (tile.x >= tileDims.x || tile.y >= tileDims.y)
        return;
    if (all((tile & 3u) == uint2(0u, 0u)) || all(tile == uint2(1u, 1u)))
    {
        const uint at = tile.x == 1u ? provenAnyAt(limit.xy) : provenAt(limit.xy, int2(tile / 4u)); // before its stamp comes round again
        const uint had = listsWrite.Load(at * 4u);
        if (had != 0u && !isProven(had, flowLast.w & 255u, flowLast.w > 255u))
            listsWrite.Store(at * 4u, 0u);
    }

    const int2 texels = int2((limit.xy + 3u) / 4u);
    const float2 scale = size.zw * float2(texels);
    const float2 first = float2(tile) * 16.0f;
    const int2 lo = max(int2(floor((first + 0.5f) * scale - 0.5f)), int2(0, 0));
    const int2 hi = min(int2(floor((first + 15.5f) * scale - 0.5f)) + 1, max(texels - 1, int2(0, 0)));

    float2 nearVal = float2(0.0f, 0.0f);
    for (int y = lo.y; y <= hi.y; ++y)
    {
        for (int x = lo.x; x <= hi.x; ++x)
            nearVal = max(nearVal, loadUnorm2(wideCurr, int2(x, y), texels));
    }

    const int2 iTileDims = int2(tileDims);
    // First pair (flowLast.w <= 255): last.y = 1.0 puts EVERY tile into TrialTiles to clear freshly allocated layer buffers.
    const float2 last = (flowLast.w > 255u) ? loadUnorm2(waysPrev, int2(tile), iTileDims) : float2(0.0f, 1.0f);
    uint anyMark = 0u;
    for (int i = 0; i < 9; ++i)
    {
        const int2 at = clamp(int2(tile) + int2(i % 3, i / 3) - 1, int2(0, 0), iTileDims - 1);
        const uint had = listsWrite.Load(stampAt(limit.xy, at) * 4u);
        if ((had & 255u) == (flowLast.w & 255u))
            anyMark |= had;
    }
    const uint place = (tile.y * tileDims.x + tile.x) * 4u;
    // Nothing moves behind the interface here: all that is known of it stays, if there's any
    float has = 0.0f;
    [branch] if ((anyMark & (HudSeen | HudHeld)) == HudHeld && flowLast.w > 255u)
    {
        [unroll] for (int i = 0; i < 9; ++i)
            has = max(has, loadUnorm2(waysPrev, int2(tile) + int2(i % 3, i / 3) - 1, iTileDims).x);
    }
    if (has > 0.0f)
    {
        // And that it's interface for sure, however long it takes to move again
        const uint at = provenAt(limit.xy, int2(tile / 4u));
        const uint stamp = flowLast.w & 255u;
        if (isProven(listsWrite.Load(at * 4u), stamp, true))
        {
            listsWrite.Store(at * 4u, stamp);
            listsWrite.Store(provenAnyAt(limit.xy) * 4u, stamp);
        }
        addTile(listsWrite, limit.xy, TrialTiles, tile, HudHold);
        return;
    }
    if (max(nearVal.x, nearVal.y) >= 0.02f || last.y >= 0.1f)
    {
        addTile(listsWrite, limit.xy, TrialTiles, tile);
        return;
    }
    waysCurr.Store(place, 0u);
}
