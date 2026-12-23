// SPDX-License-Identifier: GPL-3.0-or-later
// Port of Valarck82/Delta-FG Build 71 (kernels/DeltaHudTiles.comp, GPL-3.0) to HLSL cs_6_4.
// Optional -DSTATS accumulates tile counters into u17 for the Tier 4 Auto arbiter.
// D3D12 cs_6_4 -> D12HudTiles.dxil / D12HudTilesStats.dxil (layout: hud_warp).

cbuffer HudWarpParams : register(b6)
{
    uint4 unused0;
    uint4 source;
    uint4 origin;
    uint4 limit;        // words 12..13 = output width, height
    uint4 splat;
    float4 inverse;
    float4 flowStep;    // .xy = w38-1, w39-1; .w = t
    uint4 flowLast;     // .xy = flowLast; .z = flowStride; .w = stamp
    float4 size;
    float4 cells;
    float4 motionScale;
    int4 motionOrigin;
    uint4 pad0[3];
    uint mapStride;     // word 60
    uint mapRows;       // word 61
    uint tilesX;        // word 62
    uint tilesY;        // word 63
};

ByteAddressBuffer flow : register(t0);
RWByteAddressBuffer map0       : register(u10);
RWByteAddressBuffer tileStamps : register(u15);
RWByteAddressBuffer listsWrite : register(u16);
#ifdef STATS
RWByteAddressBuffer statsBuf   : register(u17);
#endif
RWByteAddressBuffer waysCurr   : register(u21);

#define TIME_RATIO (flowStep.w / (1.0f - flowStep.w))
#define FLOW_SCALE (float2(flowLast.xy) / flowStep.xy)
#define DELTA_HUD_LISTS_WRITES
#include "DeltaHudLists.hlsli"

static const float HudTileSize = 16.0f;
static const float2 HudTileAround[5] = {
    float2(0.0f, 0.0f),
    float2(-1.0f, -1.0f),
    float2(1.0f, -1.0f),
    float2(-1.0f, 1.0f),
    float2(1.0f, 1.0f)
};

float2 unpackHalf2x16(uint u)
{
    return float2(f16tof32(u & 0xFFFFu), f16tof32(u >> 16u));
}

float hudTouches(float2 p, int2 tileDims, uint stamp, bool useLayer)
{
    const float2 uv = p / (HudTileSize * float2(tileDims));
    // Both reads together, not one after the other. Without a layer waysCurr is a buffer of 256 bytes, which nothing keeps a read inside of
    float4 w = float4(0.0f, 0.0f, 0.0f, 0.0f);
    [branch]
    if (useLayer)
        w = gatherUnorm2X(waysCurr, uv, tileDims);
    const bool marked = gatherTileStampMatches(tileStamps, uv, tileDims, stamp);
    return any(w > float4(0.5f, 0.5f, 0.5f, 0.5f)) ? 1.0f : (marked ? 0.5f : 0.0f);
}

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint2 tileDims = tilesOf(limit.xy);
    if (tid.x >= tileDims.x || tid.y >= tileDims.y)
        return;

    const int2 iTileDims = int2(tileDims);
    const uint stamp = flowLast.w & 255u;
    const bool useLayer = (origin.z != 0u);
    const float2 p = (float2(tid.xy) + 0.5f) * HudTileSize;

    const float ownFound = max(hudTouches(p - 1.0f, iTileDims, stamp, useLayer), hudTouches(p + 1.0f, iTileDims, stamp, useLayer));
    float found = ownFound;
#ifdef STATS
    const int2 centerCell = clamp(int2(p * size.zw * cells.xy), int2(0, 0), motionOrigin.zw - 1) + 1;
    const float2 centerMove = unpackHalf2x16(map0.Load((uint(centerCell.y) * mapStride + uint(centerCell.x)) * 4u)) * cells.zw;
    const float centerMoveSq = dot(centerMove, centerMove);
#endif

    for (int i = 0; i < 5 && found < 0.75f; ++i)
    {
        const int2 cell = clamp(int2((p + HudTileAround[i] * HudTileSize) * size.zw * cells.xy), int2(0, 0), motionOrigin.zw - 1) + 1;
        const uint mapIdx = uint(cell.y) * mapStride + uint(cell.x);
        const float2 move = unpackHalf2x16(map0.Load(mapIdx * 4u)) * cells.zw;
        const uint2 at = min(uint2(max(p + HudTileAround[i] * HudTileSize, float2(0.0f, 0.0f)) * FLOW_SCALE), flowLast.xy);
        const uint from = (flowLast.z * at.y + at.x) * 2u;
        const float2 f0 = unpackHalf2x16(flow.Load(from * 4u));
        const float2 f1 = unpackHalf2x16(flow.Load((from + 1u) * 4u));
        found = max(found, max(
            max(hudTouches(p + move * TIME_RATIO, iTileDims, stamp, useLayer), hudTouches(p - move, iTileDims, stamp, useLayer)),
            max(hudTouches(p + flowStep.z * f0, iTileDims, stamp, useLayer), hudTouches(p + flowStep.z * f1, iTileDims, stamp, useLayer))));
    }

    if (found > 0.75f)
        addTile(listsWrite, limit.xy, LayerTiles, tid.xy);
    else if (found > 0.25f)
        addTile(listsWrite, limit.xy, MaskTiles, tid.xy);
    else
        addTile(listsWrite, limit.xy, PlainTiles, tid.xy);

#ifdef STATS
    uint prevStat = 0u;
    statsBuf.InterlockedAdd(8u, 1u, prevStat); // [2] total tiles
    if (ownFound > 0.25f)
        statsBuf.InterlockedAdd(0u, 1u, prevStat); // [0] tiles with own HUD
    else if (found > 0.25f)
        statsBuf.InterlockedAdd(4u, 1u, prevStat); // [1] tiles dragging HUD from elsewhere
    if (centerMoveSq > 4.0f)
        statsBuf.InterlockedAdd(12u, 1u, prevStat); // [3] tiles with motion > 2 px
    if (found > 0.75f)
        statsBuf.InterlockedAdd(16u, 1u, prevStat); // [4] tiles using layer
#endif
}
