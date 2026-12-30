// SPDX-License-Identifier: GPL-3.0-or-later
// Port of Valarck82/Delta-FG Build 80 (kernels/DeltaHudTiles.comp, GPL-3.0) to HLSL cs_6_4.
// Optional -DSTATS accumulates tile counters into u17 for the Tier 4 Auto arbiter.
// D3D12 cs_6_4 -> D12HudTiles.dxil / D12HudTilesStats.dxil (layout: hud_warp).
//
// -DBARE: where the game gives a picture without interface, by DeltaHudBare.hlsl's tiles, for the composition with BARE in the layer's place,
// and in the mask's, with SWAY, where the interface goes from one place to another (xefg-FakeMichau-tuned-by-Valarck, v13, commit 424b3f3:
// src/shaders/tuned/TunedHudTiles.comp, GPL-3.0) -> D12HudTilesBare.dxil.

cbuffer HudWarpParams : register(b6)
{
    uint4 bare;         // DeltaHudApart.hlsli, with BARE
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
    uint barePitch;     // word 52
    uint bareFormat;    // word 53
    uint2 pad0;
    uint4 pad1;
    uint mapStride;     // word 60
    uint mapRows;       // word 61
    uint tilesX;        // word 62
    uint tilesY;        // word 63
};

ByteAddressBuffer flow : register(t17);
RWByteAddressBuffer map0       : register(u10);
RWByteAddressBuffer listsWrite : register(u16);
#ifdef BARE
RWByteAddressBuffer map1       : register(u11); // the rest of the motion map, for the cells with a code
RWByteAddressBuffer smallA     : register(u13); // DeltaHudBare.hlsl's, of both frames
RWByteAddressBuffer smallB     : register(u14);
RWByteAddressBuffer sways      : register(u18); // DeltaHudSway.hlsl's
RWByteAddressBuffer tilesNow   : register(u21); // DeltaHudBare.hlsl's
#else
RWByteAddressBuffer tileStamps : register(u15);
#ifdef STATS
RWByteAddressBuffer statsBuf   : register(u17);
#endif
RWByteAddressBuffer waysCurr   : register(u21);
#endif

#define TIME_RATIO (flowStep.w / (1.0f - flowStep.w))
#define FLOW_MOVED (flowFrame.x != 0.0f)
#define FLOW_SCALE (float2(FLOW_MOVED ? flowLast.xy + 1u : flowLast.xy) / flowStep.xy)
#define DELTA_HUD_LISTS_WRITES
#include "DeltaHudLists.hlsli"
#ifdef BARE
#define BARE_LISTS listsWrite
#include "DeltaHudApart.hlsli"
#endif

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

#ifdef BARE
// How different the interface of a tile and what is next to it is in a frame, a, from the other one's: x if it stayed, y and z if it went as
// far as found or went, and w from none. there: how much there is where went reads from
float4 differs(RWByteAddressBuffer a, RWByteAddressBuffer b, int2 tile, float2 found, float2 went, out float there)
{
    const int2 first = tile * 4 - 4;
    const int2 toFound = int2(round(found / 4.0f));
    const int2 toWent = int2(round(went / 4.0f));
    float4 sum = float4(0.0f, 0.0f, 0.0f, 0.0f);
    there = 0.0f;
    [loop] for (int i = 0; i < 144; ++i)
    {
        const int2 at = first + int2(i % 12, i / 12);
        const float here = smallNearest(a, at);
        const float far = smallNearest(b, at - toWent);
        sum += abs(here - float4(smallNearest(b, at), smallNearest(b, at - toFound), far, 0.0f));
        there += far;
    }
    return sum;
}

// Whether there's a picture around a place
bool within(float2 at)
{
    return all(at > float2(24.0f, 24.0f)) && all(at < float2(limit.xy) - 24.0f);
}
#endif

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
#ifdef BARE
    uint2 more[5];
#endif
    [unroll] for (int i = 0; i < 5; ++i)
    {
        const float2 q = p + HudTileAround[i] * HudTileSize;
        const int2 cell = clamp(int2(q * size.zw * cells.xy), int2(0, 0), motionOrigin.zw - 1) + 1;
#ifdef BARE
        more[i] = map1.Load2((uint(cell.y) * mapStride + uint(cell.x)) * 8u);
#endif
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
#ifdef BARE
        // The pixels of a cell with a code go by what map1 has. Here a tile too many does no harm, so all of them count
        move[i] = (hole ? asfloat(more[i]) : unpackHalf2x16(none ? more[i].x : near[i])) * cells.zw;
#else
        move[i] = none ? float2(0.0f, 0.0f) : unpackHalf2x16(near[i]) * cells.zw;
#endif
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
#ifdef BARE
    float some = 0.0f;
    [unroll] for (int i = 0; i < 22; ++i)
    {
        const float4 had = gatherUnorm2X(tilesNow, to[i] / whole, iTileDims);
        some = max(some, max(max(had.x, had.y), max(had.z, had.w)));
    }
    // Most of what moves isn't as in the picture, of either frame: it isn't that frame's without interface, and nothing goes by it, nor says
    // anything of the ones that are (DeltaHudBare.hlsl)
    const bool byBare = bareFits(BARE_PAIR_AT) && listsWrite.Load(BARE_WAS_OFF_AT * 4u) == 0u;
    // And whether any has what the game draws in both pictures, or this one, with interface too (v23, commit b10bec5)
    bool drawn = false;
    [branch] if (manyDrawn())
    {
        uint which = isDrawn(listsWrite.Load(drawnAt(int2(tid.xy)) * 4u)) ? 1u : 0u;
        [unroll] for (int i = 0; i < 22; ++i)
        {
            const float4 had = gatherUnorm2X(tilesNow, to[i] / whole, iTileDims);
            if (any(abs(had - HudDrawn) < 0.05f) || any(had > 0.5f))
                which |= i < 2 ? 1u : 1u << uint(i);
        }
        // By the squares then: a line takes a small part of its tiles, and the composition with it costs more than the one without
        float2 at[22] = to;
        at[0] = p;
        [loop] while (which != 0u && !drawn)
        {
            const float2 q = at[firstbitlow(which)];
            which &= which - 1u;
            drawn = drawnIn(q - 9.0f, q + 9.0f);
        }
    }
    // Interface that goes from one place to another is in between, where neither of the frames may have any
    const float2 has = loadUnorm2(tilesNow, int2(tid.xy), iTileDims);
    const bool swaying = listsWrite.Load(BARE_SWAYING_AT * 4u) != 0u;
    bool swayed = false;
    bool lost = false;
    [branch] if (swaying)
    {
        [unroll] for (int i = 0; i < 5; ++i)
            swayed = swayed || goes(swayAt(sways, p + HudTileAround[i] * HudTileSize));
        // What isn't as in the older frame, and isn't found there, may not be interface: it's left as it is without this option
        lost = has.x > 0.5f && has.y < 0.9f && swayAt(sways, p).x == Nowhere;
    }
    // Interface stays where it is, or goes a bit with the camera. If what isn't in the picture goes with the scene, tile by tile, it's of the
    // scene: the picture lacks something else, as what is brightest, and it can't be told from the interface here. For the dll, that goes by
    // how much of each there is. Only where the scene goes far, since interface that sways may go along a bit
    const float2 went = -move[0] * (1.0f + TIME_RATIO);
    const float far = dot(went, went);
    // Whether what changes in the tile is where it is to stay: what isn't alike there is of one frame or of the other, and not XeFG's to make.
    // Not if, as far as it's known, more of what isn't in the picture goes with the scene than not: it may lack a part of the scene, as what is
    // brightest, which changes too. What is in one frame alone is less sure, by what there is where it would have gone
    const uint2 pairCounts = listsWrite.Load2(BARE_PAIR_AT * 4u);
    const bool sure = int(listsWrite.Load((BARE_COUNTS_AT + 3u) * 4u)) <= 0;
    const bool surer = pairCounts.x * 6u <= pairCounts.y;
    const bool blurs = has.x > 0.9f && has.x < 0.98f; // a panel that stays, and the scene behind it goes
    bool stays = has.y > 0.85f;
    [branch] if (byBare && has.x > 0.5f && far > 24.0f * 24.0f)
    {
        int along = has.y > 0.95f ? -1 : 0; // the same in both frames. In between, it says nothing: what shows of it goes by the scene behind
        [branch] if (has.y < 0.9f)
        {
            const int2 tile = int2(tid.xy);
            bool olders = !within(p - went) || has.y == 0.0f; // from where there is a picture
            float there = 0.0f;
            [branch] if (!olders)
            {
                const float2 found = swaying ? swayAt(sways, p) : float2(0.0f, 0.0f);
                const float2 away = abs(found - went);
                const bool other = found.x != Nowhere && max(away.x, away.y) > 6.0f;
                const float4 off = differs(smallB, smallA, tile, other ? found : float2(0.0f, 0.0f), went, there);
                const float least = min(off.x, off.y);
                along = (off.z < 0.6f * least && least > 2.0f) ? 9 : (least < 0.6f * off.z && off.z > 2.0f) ? -1 : 0;
                stays = along < 0 || ((has.x > 0.9f ? off.z > 1.2f * least : (surer && there < 0.2f * off.w)) && least > 2.0f);
                olders = off.w < 0.5f * off.x;
            }
            // What only the older frame has here goes with the scene if the newer one has it there
            [branch] if (olders)
            {
                const float4 off = differs(smallA, smallB, tile, float2(0.0f, 0.0f), -went, there);
                stays = within(p + went) && (has.x > 0.9f ? off.z > 1.2f * off.x : (surer && there < 0.2f * off.w)) && off.x > 2.0f;
            }
        }
        if ((bare.y & 2u) != 0u && along != 0 && !blurs && far < 400.0f * 400.0f)
            addCount(listsWrite, BARE_COUNTS_AT + 3u, uint(along));
    }
    stays = (stays || blurs) && sure;
    // What there would be behind a panel that blurs it, for the tiles of one and next to one: by the ways that the scene may go there, each for
    // what both frames agree on
    bool nextTo = false;
    [unroll] for (int i = 1; i < 5; ++i)
        nextTo = nextTo || any(abs(gatherUnorm2X(tilesNow, (p + 8.0f * HudTileAround[i]) / whole, iTileDims) - 0.96f) < 0.01f);
    [branch] if (nextTo)
    {
        const float later = TIME_RATIO / (1.0f + TIME_RATIO);
        const uint turn = bare.x / 2u;
        float4 sum = float4(lerp(blurredOf(1u - turn, p), blurredOf(turn, p), later), 1.0f) * 1e-3f;
        [loop] for (int i = 0; i < 10; ++i)
        {
            const float2 fromA = to[2 * i + 2];
            const float2 fromB = to[2 * i + 3];
            const float a = within(fromA) ? 1.0f - later : 0.0f;
            const float b = within(fromB) ? later : 0.0f;
            const float3 olderOne = blurredOf(1u - turn, fromA);
            const float3 newerOne = blurredOf(turn, fromB);
            const float3 off = olderOne - newerOne;
            const float good = a * b > 0.0f ? 1.0f / (0.001f + dot(off, off)) : a + b > 0.0f ? 1.0f / 0.03f : 0.0f;
            if (good > 0.0f)
                sum += good * float4(lerp(olderOne, newerOne, b / (a + b)), 1.0f);
        }
        listsWrite.Store(meanAt(2u, int2(tid.xy)) * 4u, packMean(sum.xyz / sum.w));
    }
    // While it isn't known whether the picture is of use, nothing goes by it
    const bool cleaned = (some > 0.5f || swayed || drawn) && moves && byBare && (bare.y & 4u) != 0u && (!lost || stays);
    const uint list = !cleaned ? PlainTiles : swayed ? MaskTiles : drawn ? (some > 0.5f ? DrawnTiles : MarkTiles) : has.x > 0.5f ? LayerTiles : ReadTiles;
    const bool hold = list == ReadTiles ? abs(has.x - HudUnlooked) < 0.01f : (has.x < 0.9f && has.y < 0.9f);
    addTile(listsWrite, limit.xy, list, tid.xy, (stays ? HudMoves : 0u) | (hold ? HudHold : 0u) | (blurs ? HudBlurs : 0u));
#else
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
#endif // BARE
}
