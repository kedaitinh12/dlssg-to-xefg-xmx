// SPDX-License-Identifier: GPL-3.0-or-later
// Port of Valarck82/Delta-FG Build 80 (kernels/DeltaHudTiles.comp, GPL-3.0) to HLSL cs_6_4.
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
    float4 flowStep;    // .xy = w38-1, w39-1 (DeltaFlowMap.hlsl's: w38, w39); .w = t
    uint4 flowLast;     // .xy = flowLast; .z = flowStride; .w = stamp
    float4 size;
    float4 cells;
    float4 motionScale;
    int4 motionOrigin;
    float4 flowFrame;   // .xy: the size of the output, if the flow is DeltaFlowMap.hlsl's (DeltaFlow.hlsli). 0: it's XeFG's own
    uint4 pad0[2];
    uint mapStride;     // word 60
    uint mapRows;       // word 61
    uint tilesX;        // word 62
    uint tilesY;        // word 63
};

ByteAddressBuffer flow : register(t17);
RWByteAddressBuffer map0       : register(u10);
RWByteAddressBuffer tileStamps : register(u15);
RWByteAddressBuffer listsWrite : register(u16);
#ifdef STATS
RWByteAddressBuffer statsBuf   : register(u17);
#endif
RWByteAddressBuffer waysCurr   : register(u21);

#define TIME_RATIO (flowStep.w / (1.0f - flowStep.w))
#define FLOW_MOVED (flowFrame.x != 0.0f)
#define FLOW_SCALE (float2(FLOW_MOVED ? flowLast.xy + 1u : flowLast.xy) / flowStep.xy)
#define DELTA_HUD_LISTS_WRITES
#include "DeltaHudLists.hlsli"

static const float HudTileSize = 16.0f;
static const uint HudHole = 0x7FFE7FFFu; // as DeltaMotionMap.hlsl's
static const uint HudBorder = 0x7FFF7FFFu;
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

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const uint2 tileDims = tilesOf(limit.xy);
    if (tid.x >= tileDims.x || tid.y >= tileDims.y)
        return;

    const int2 iTileDims = int2(tileDims);
    const uint stamp = flowLast.w & 255u;
    const float2 p = (float2(tid.xy) + 0.5f) * HudTileSize;

    // Everything is read at once, and not an i after the other: this pass is short, and most of what it takes is waiting for memory
    uint near[5];
    uint2 flows[5];
    [unroll] for (int i = 0; i < 5; ++i)
    {
        const float2 q = p + HudTileAround[i] * HudTileSize;
        const int2 cell = clamp(int2(q * size.zw * cells.xy), int2(0, 0), motionOrigin.zw - 1) + 1;
        near[i] = map0.Load((uint(cell.y) * mapStride + uint(cell.x)) * 4u);
        const uint2 at = min(uint2(max(q, float2(0.0f, 0.0f)) * FLOW_SCALE), flowLast.xy);
        flows[i] = flow.Load2((flowLast.z * at.y + at.x) * 8u);
    }
    // Nothing is told apart from a scene that doesn't move, nor has to be. The cells without a projected vector have a code, which isn't a
    // number as one. Nothing lands on the side that the scene leaves by, a hole: there it does move. By the tile's own cell alone, and not
    // for the border's, whose vectors XeFG takes for some pixels and not for others: by the layer that leaves loose dots
    bool moves = false;
    float2 move[5];
    [unroll] for (int i = 0; i < 5; ++i)
    {
        const bool hole = near[i] == HudHole;
        const bool none = hole || near[i] == HudBorder;
        move[i] = none ? float2(0.0f, 0.0f) : unpackHalf2x16(near[i]) * cells.zw;
        const float2 whole = move[i] * (1.0f + TIME_RATIO);
        moves = moves || (hole && i == 0) || dot(whole, whole) > 4.0f;
    }
    // Where it reads from: its own, and a bit of the ones around, since the mask is read with a filter; and by the motion and the optical
    // flow of what is in it and next to it
    float2 to[22];
    to[0] = p - 1.0f;
    to[1] = p + 1.0f;
    [unroll] for (int i = 0; i < 5; ++i)
    {
        to[4 * i + 2] = p + move[i] * TIME_RATIO;
        to[4 * i + 3] = p - move[i];
        const float2 v = asfloat(flows[i]) * (flowFrame.xy / float2(flowLast.xy + 1u));
        to[4 * i + 4] = p + (FLOW_MOVED ? -v : flowStep.z * unpackHalf2x16(flows[i].x));
        to[4 * i + 5] = p + (FLOW_MOVED ? v / TIME_RATIO : flowStep.z * unpackHalf2x16(flows[i].y));
    }
    // Whether any of the four tiles that this one touches when it's moved there has interface, and it's told apart from the scene. Without a
    // layer waysCurr is a buffer of 256 bytes, which nothing keeps a read inside of
    const float2 whole = HudTileSize * float2(tileDims);
    bool marked[2] = { false, false }; // [0]: by the tile's own place, [1]: by where it moves to
    [unroll] for (int i = 0; i < 22; ++i)
    {
        const bool some = gatherTileStampMatches(tileStamps, to[i] / whole, iTileDims, stamp);
        marked[i < 2 ? 0 : 1] = marked[i < 2 ? 0 : 1] || some;
    }
    bool told[2] = { false, false };
    // One over a light that goes with the camera, 0.85 or 0.92, or whose interface moves, 0.8 or 0.97 (DeltaHudLayer.hlsl)
    float light = 1.0f;
    float moved = 1.0f;
    [branch] if (moves && origin.z != 0u)
    {
        [unroll] for (int i = 0; i < 22; ++i)
        {
            const float4 had = gatherUnorm2X(waysCurr, to[i] / whole, iTileDims);
            const bool some = any(had > float4(0.5f, 0.5f, 0.5f, 0.5f));
            told[i < 2 ? 0 : 1] = told[i < 2 ? 0 : 1] || some;
            const float4 toLight = abs(had - 0.885f);
            const float4 toMoved = abs(toLight - 0.085f);
            light = min(light, min(min(toLight.x, toLight.y), min(toLight.z, toLight.w)));
            moved = min(moved, min(min(toMoved.x, toMoved.y), min(toMoved.z, toMoved.w)));
        }
    }
    const bool byLayer = told[0] || told[1];
    const bool byMask = !byLayer && (marked[0] || marked[1]);
    addTile(listsWrite, limit.xy, byLayer ? LayerTiles : (byMask ? MaskTiles : PlainTiles), tid.xy,
        byLayer ? (light < 0.05f ? HudHold : 0u) | (moved < 0.02f ? HudMoves : 0u) : 0u);

#ifdef STATS
    const bool own = told[0] || marked[0];
    const float2 centerMove = move[0];
    uint prevStat = 0u;
    statsBuf.InterlockedAdd(8u, 1u, prevStat); // [2] total tiles
    if (own)
        statsBuf.InterlockedAdd(0u, 1u, prevStat); // [0] tiles with own HUD
    else if (byLayer || byMask)
        statsBuf.InterlockedAdd(4u, 1u, prevStat); // [1] tiles dragging HUD from elsewhere
    if (dot(centerMove, centerMove) > 4.0f)
        statsBuf.InterlockedAdd(12u, 1u, prevStat); // [3] tiles with motion > 2 px
    if (byLayer)
        statsBuf.InterlockedAdd(16u, 1u, prevStat); // [4] tiles using layer
#endif
}
