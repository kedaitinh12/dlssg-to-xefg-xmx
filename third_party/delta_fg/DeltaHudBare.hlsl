// SPDX-License-Identifier: GPL-3.0-or-later
// Port of xefg-FakeMichau-tuned-by-Valarck (v13, commit 424b3f3: src/shaders/tuned/TunedHudBare.comp, GPL-3.0) to HLSL cs_6_4.
// D3D12 cs_6_4 -> D12HudBare.dxil (layout: hud_warp).
//
// "Cleaner UI" where the game gives a picture without the interface: the tiles of 16 x 16 pixels where it isn't as the shown one, which is
// all that has to be found. In place of DeltaHudMask.hlsl, DeltaHudGrow.hlsl, DeltaHudNear.hlsl and DeltaHudLayer.hlsl. A group per tile,
// once per pair of real frames.
// Most of what it takes is reading the pictures, and most tiles have no interface: those are looked at by halves (v23, commit b10bec5).
// MADE (v17, commit 2de78a5): of the pictures that DeltaHudMade.hlsl makes, after those four. They are only different in the tiles of
// DeltaHudLayer.hlsl, and there is nothing to count of whether they are of use -> D12HudBareMade.dxil.

cbuffer HudWarpParams : register(b6)
{
    uint4 bare;         // DeltaHudApart.hlsli
    uint4 source;
    uint4 origin;
    uint4 limit;        // words 12..13 = output width, height
    uint4 splat;
    float4 inverse;
    float4 flowStep;
    uint4 flowLast;     // .w = stamp + (the pair right before is known ? 256 : 0)
    float4 size;
    float4 cells;
    float4 motionScale;
    int4 motionOrigin;
    float4 flowFrame;
    uint barePitch;     // word 52
    uint bareFormat;    // word 53
    uint2 pad0;
    uint4 pad1;
    uint mapStride;     // word 60
    uint mapRows;       // word 61
    uint tilesX;        // word 62
    uint tilesY;        // word 63
};

Texture2D<float4> older : register(t2); // the shown pictures, of both real frames
Texture2D<float4> shown : register(t3);
RWByteAddressBuffer smallCurr  : register(u14); // DeltaHudApart.hlsli
#ifdef MADE
RWByteAddressBuffer ways       : register(u15); // DeltaHudLayer.hlsl's
SamplerState bilinear : register(s0);
#endif
RWByteAddressBuffer listsWrite : register(u16);
RWByteAddressBuffer tilesPrev  : register(u20); // of the pair before
RWByteAddressBuffer tilesCurr  : register(u21); // x: with interface in either of the real frames, 0.8 in the newer one alone and 0.6 in the
                                                // older one, y: in the newer one, 0.75 if it isn't as it was in the older one, 0.92 if a part
                                                // shows in one alone, over a scene of its color in the other. x is 0.04 less for a panel that
                                                // blurs the scene behind, and HudUnlooked without any, if not all of the tile was looked at
RWByteAddressBuffer bareOlder  : register(u22); // the pictures without interface
RWByteAddressBuffer bareNewer  : register(u23);

#define DELTA_HUD_LISTS_WRITES
#define BARE_LISTS listsWrite
#include "DeltaHudLists.hlsli"
#include "DeltaHudApart.hlsli"

groupshared uint found;
groupshared uint full; // whether all of the tile is looked at
groupshared int detail;
groupshared int detailShows;
groupshared int coarse;
groupshared int coarseShows;
groupshared int coarseShown;
groupshared float sums[64];
groupshared uint redGreen; // of the scene, for its mean
groupshared uint blue;

// Whether the tile's interface lets through the scene but not its detail, by all the pairs that it has been there, and by the tiles around
// too, since a single one's may be by chance. Where there's no more detail to go by, as it was. A mark that goes with the scene changes along
// with it, and is over a tile for a few pairs only: a panel, that stays, is there for more. both: both frames have it
bool blursIt(int2 tile, bool follows, bool both)
{
    const uint turn = bare.x / 2u;
    Through sum;
    sum.detail = float2(0.0f, 0.0f);
    sum.coarse = float3(0.0f, 0.0f, 0.0f);
    sum.pairs = 0.0f;
    Through around = sum;
    [branch] if (both && follows)
    {
        sum.detail = float2(int2(detail, detailShows)) / 65536.0f;
        sum.coarse = float3(int3(coarse, coarseShows, coarseShown)) / 65536.0f;
        sum.pairs = coarse > 655 ? 1.0f : 0.0f;
        around = sum;
        const float keep = sum.detail.x > 0.01f ? 0.875f : 1.0f;
        [unroll] for (int i = 0; i < 9; ++i)
        {
            const Through was = throughOf(1u - turn, tile + int2(i % 3, i / 3) - 1);
            around.detail += keep * was.detail;
            around.coarse += keep * was.coarse;
            if (i == 4)
            {
                sum.detail += keep * was.detail;
                sum.coarse += keep * was.coarse;
                sum.pairs = min(sum.pairs + was.pairs, 100.0f);
            }
        }
    }
    listsWrite.Store3(throughAt(turn, tile) * 4u, packThrough(sum));
    const float3 c = around.coarse;
    return sum.pairs > 4.0f && around.detail.x > 0.01f && c.x > 0.05f && c.y > 0.1f * c.x && c.y * c.y > 0.35f * c.x * c.z &&
        around.detail.y * c.x < 0.4f * c.y * around.detail.x;
}

#ifdef MADE
void turnOf(uint2 group)
{
    if (group.x != 0u || group.y != 0u)
        return;
    listsWrite.Store(BARE_TURN_AT * 4u, bare.x);
    listsWrite.Store(BARE_WAS_OFF_AT * 4u, 0u);
    listsWrite.Store2(drawnCountAt(0u) * 4u, uint2(0u, 0u)); // DeltaHudDrawn.hlsl isn't one of these passes
}
#endif

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_DispatchThreadID, uint index : SV_GroupIndex)
{
    if (index == 0u)
    {
        found = 0u;
        full = 0u;
        detail = 0;
        detailShows = 0;
        coarse = 0;
        coarseShows = 0;
        coarseShown = 0;
        redGreen = 0u;
        blue = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
#ifdef MADE
    [branch] if (loadUnorm2(ways, int2(gid.xy), int2(tilesOf(limit.xy))).y == 0.0f)
    {
        if (index < 4u)
            smallCurr.Store(((gid.y * 4u + index) * tilesOf(limit.xy).x + gid.x) * 4u, 0u);
        if (index != 0u)
            return;
        // Only its mean, by the four pixels in the middle of each 4 x 4
        float3 all4 = float3(0.0f, 0.0f, 0.0f);
        [unroll] for (int i = 0; i < 16; ++i)
            all4 += shown.SampleLevel(bilinear, (float2(int2(gid.xy) * 4 + int2(i & 3, i >> 2)) * 4.0f + 2.0f) * size.zw, 0.0f).xyz;
        listsWrite.Store(meanAt(bare.x / 2u, int2(gid.xy)) * 4u, packMean(all4 / 16.0f));
        listsWrite.Store3(throughAt(bare.x / 2u, int2(gid.xy)) * 4u, uint3(0u, 0u, 0u));
        tilesCurr.Store((gid.y * tilesOf(limit.xy).x + gid.x) * 4u, 0u);
        turnOf(gid.xy);
        return;
    }
#endif

    int2 at[4];
    float3 a[4], b[4], c[4];
    uint here = 0u;
    [unroll] for (uint i = 0u; i < 4u; ++i)
    {
        at[i] = int2(min(tid.xy * 2u + uint2(i & 1u, i >> 1u), limit.xy - 1u));
        a[i] = float3(0.0f, 0.0f, 0.0f);
        b[i] = float3(0.0f, 0.0f, 0.0f);
        c[i] = float3(0.0f, 0.0f, 0.0f);
    }
    // Without the pair before, nothing tells what only the older frame had: where it was is left to XeFG, for that one pair
    const uint2 tileDims = tilesOf(limit.xy);
    const bool follows = flowLast.w > 255u;
    // Interface is mostly where it was. Where there was some and next to it all of the pixels are looked at. In the other tiles two of the
    // squares of 8 x 8, across from each other so that no line goes through a tile unseen, each time the other two, and all of the tile once
    // there's some in them
#ifdef MADE
    const bool looks = true;
    const bool counts = false; // the picture is known to be of use
    {
#else
    const uint2 square = (tid.xy & 7u) >> 2u;
    const bool mine = ((square.x + square.y + flowLast.w) & 1u) == 0u;
    // These are enough to count the tiles by, which tell whether the picture is of use, and once it's known to be, one of each four tiles is enough
    // to see that it still is: the older frame is read for nothing else where there's no interface
    const bool known = (bare.y & 4u) != 0u;
    const bool counts = mine && (!known || ((gid.x + 2u * gid.y + flowLast.w) & 3u) == 0u);
    if (index < 9u)
    {
        const int2 beside = int2(gid.xy) + int2(index % 3u, index / 3u) - 1;
        if (!follows || loadUnorm2(tilesPrev, beside, int2(tileDims)).x > 0.5f)
            InterlockedOr(full, 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    const bool wholeTile = full != 0u;
    bool looks = wholeTile || mine;
    [unroll] for (int turn = 0; turn < 2; ++turn)
    {
        if (turn == 1)
            GroupMemoryBarrierWithGroupSync();
        [branch] if (turn == 0 ? looks : (!looks && full != 0u))
#endif
        {
            [unroll] for (uint i = 0u; i < 4u; ++i)
                a[i] = shown.Load(int3(at[i], 0)).xyz;
            [unroll] for (uint i = 0u; i < 4u; ++i)
                b[i] = bareAt(bareNewer, at[i]);
            const uint3 mean = uint3(saturate(0.25f * (b[0] + b[1] + b[2] + b[3])) * 1023.0f + 0.5f); // 64 of them fit in 16 bits
            InterlockedAdd(redGreen, mean.x | (mean.y << 16u));
            InterlockedAdd(blue, mean.z);
            [unroll] for (uint i = 0u; i < 4u; ++i)
                here |= apart(a[i], b[i]) ? 1u : 0u; // what isn't in the picture
#ifndef MADE
            if (!wholeTile && here != 0u)
                InterlockedOr(full, 1u);
#endif
        }
    }
#ifndef MADE
    looks = looks || full != 0u;
#endif
    const bool last = follows && loadUnorm2(tilesPrev, int2(gid.xy), int2(tileDims)).y > 0.0f;
    // What isn't as it was in the older frame, and of it what isn't in the picture either. The older frame says nothing else without interface
    [branch] if (looks && (counts || last || (here & 1u) != 0u))
    {
        [unroll] for (uint i = 0u; i < 4u; ++i)
            c[i] = older.Load(int3(at[i], 0)).xyz;
        if (counts)
        {
            [unroll] for (uint i = 0u; i < 4u; ++i)
                here |= apart(a[i], c[i]) ? (apart(a[i], b[i]) ? 6u : 2u) : 0u;
        }
    }
    // Interface that isn't as in the older frame, and not because of the scene that shows through: it moves or changes (DeltaHudSway.hlsl)
    float sum = 0.0f;
    [branch] if (looks && (last || (here & 1u) != 0u))
    {
        float3 d[4];
        [unroll] for (uint i = 0u; i < 4u; ++i)
            d[i] = bareAt(bareOlder, at[i]);
        bool whole = true;
        [unroll] for (uint i = 0u; i < 4u; ++i)
        {
            const bool has = apart(a[i], b[i]);
            const bool had = apart(c[i], d[i]);
            const float3 shows = abs(a[i] - c[i]);
            const float3 behind = abs(b[i] - d[i]);
            if (has != had)
                here |= sameOver(a[i], b[i], c[i], d[i]) ? 256u : 8u;
            else if (max(max(shows.x, shows.y), shows.z) > max(max(behind.x, behind.y), behind.z) + 0.03f)
                here |= 8u;
            // Where it differs because something moved, whether it's as the older frame, or the older one's picture as the newer frame:
            // another frame's is a tile where all of those pixels are so
            if (has && apart(a[i], c[i]))
                here |= (apart(b[i], c[i]) ? 32u : 16u) | (apart(a[i], d[i]) ? 128u : 64u);
            whole = whole && has && had;
            if (has)
                sum += 1.0f + dot(a[i], float3(0.25f, 0.5f, 0.25f));
        }
        // How much of what changes in the scene shows through the interface, of its detail and of the rest: a panel may let through only a
        // blurred scene. What stays of the interface isn't in it
        if (whole)
        {
            float3 shows[4], behind[4];
            float3 show = float3(0.0f, 0.0f, 0.0f);
            float3 scene = float3(0.0f, 0.0f, 0.0f);
            [unroll] for (uint i = 0u; i < 4u; ++i)
            {
                shows[i] = a[i] - c[i];
                behind[i] = b[i] - d[i];
                show += 0.25f * shows[i];
                scene += 0.25f * behind[i];
            }
            float2 fine = float2(0.0f, 0.0f);
            [unroll] for (uint i = 0u; i < 4u; ++i)
                fine += float2(dot(behind[i] - scene, behind[i] - scene), dot(shows[i] - show, behind[i] - scene));
            const int4 parts = int4(65536.0f * float4(fine, 4.0f * dot(scene, scene), 4.0f * dot(show, scene)));
            InterlockedAdd(detail, parts.x);
            InterlockedAdd(detailShows, parts.y);
            InterlockedAdd(coarse, parts.z);
            InterlockedAdd(coarseShows, parts.w);
            InterlockedAdd(coarseShown, int(65536.0f * 4.0f * dot(show, show)));
        }
    }
    sums[index] = sum;
    if (here != 0u)
        InterlockedOr(found, here);
    GroupMemoryBarrierWithGroupSync();

    if (index < 4u) // a row of the tile's four
    {
        uint row = 0u;
        [unroll] for (uint x = 0u; x < 4u; ++x)
        {
            const uint i = (index * 8u + x) * 2u;
            row |= uint(round(saturate((sums[i] + sums[i + 1u] + sums[i + 8u] + sums[i + 9u]) / 32.0f) * 255.0f)) << (x * 8u);
        }
        smallCurr.Store(((gid.y * 4u + index) * tileDims.x + gid.x) * 4u, row);
    }
    if (index != 0u)
        return;

    const uint seen = found;
    const int2 tile = int2(gid.xy);
    const bool now = (seen & 1u) != 0u;
    bool moves = follows && (bare.y & 1u) != 0u && now && (seen & 8u) != 0u;
#ifdef MADE
    const float parts = 65472.0f;
    const bool looked = true;
    const bool draws = false;
#else
    const bool looked = full != 0u;
    const float parts = looked ? 65472.0f : 32736.0f;
    [branch] if (!follows || (bare.y & 1u) == 0u) // DeltaHudDrawn.hlsl goes after it with DeltaHudSway.hlsl
    {
        listsWrite.Store(drawnAt(tile) * 4u, 0u);
        [loop] for (uint word = 0u; word < 65u; ++word)
            listsWrite.Store((pairsAt(tile) + word) * 4u, 0u);
        [loop] for (uint y = 0u; y < 16u; ++y)
            listsWrite.Store((rowsAt(tile * 16) + y) * 4u, 0u);
    }
    // What the game draws in both pictures was found to stay there, whatever is taken for it in each frame
    const bool draws = manyDrawn() && isDrawn(listsWrite.Load(drawnAt(tile) * 4u));
    moves = moves && !draws;
#endif
    listsWrite.Store(meanAt(bare.x / 2u, tile) * 4u, packMean(float3(uint3(redGreen & 0xFFFFu, redGreen >> 16u, blue)) / parts));
    const bool blurs = blursIt(tile, follows, now && last);
    const float either = (now && last) ? 1.0f : now ? 0.8f : last ? 0.6f : draws ? HudDrawn : looked ? 0.0f : HudUnlooked;
    const float newer = moves ? 0.75f : (follows && (seen & 264u) == 256u) ? 0.92f : now ? 1.0f : 0.0f;
    tilesCurr.Store((gid.y * tileDims.x + gid.x) * 4u, packUnorm2x8(float2(either - (blurs ? 0.04f : 0.0f), newer)));
#ifdef MADE
    turnOf(gid.xy);
#else
    if (moves)
    {
        addTile(listsWrite, limit.xy, TrialTiles, gid.xy);
        addCount(listsWrite, BARE_SWAYING_AT, 1u);
    }
    // Whether the picture is of any use: another frame's differs wherever anything moves, and so does one from before the last effects. While
    // nothing moves, any picture looks right, so only the tiles that change count, and of them the ones that differ where they do. For this
    // pair, which DeltaHudTiles.hlsl goes by, and since ever, for the dll (OpticalD3d12Policy::HudBareWatch), with the pairs
    const uint since = BARE_COUNTS_AT;
    const uint pair = BARE_PAIR_AT;
    const uint many = known ? 4u : 1u; // that it stands for
    if ((seen & 2u) != 0u)
    {
        addCount(listsWrite, since + 2u, many);
        addCount(listsWrite, pair + 1u, many);
    }
    if ((seen & 4u) != 0u)
    {
        addCount(listsWrite, since, many);
        addCount(listsWrite, pair, many);
    }
    if ((seen & 48u) == 16u)
        addCount(listsWrite, since + 10u, 1u);
    if ((seen & 192u) == 64u)
        addCount(listsWrite, since + 11u, 1u);
    if (gid.x == 0u && gid.y == 0u)
    {
        addCount(listsWrite, since + 1u, 1u);
        // How many pairs ago all of the tiles were looked at because of the new ones (DeltaHudDrawn.hlsl), none of them now: once in a while, and
        // it goes on only if there were enough of them (v24, commit a98f93a)
        uint ago = 255u;
        if (follows)
        {
            const uint inAll = tilesInAll();
            const uint news = listsWrite.Load(drawnNewAt(1u - bare.x / 2u) * 4u);
            ago = min(listsWrite.Load(drawnNewAt(2u) * 4u) + 1u, 255u);
            if (ago > 16u && news * 1200u >= inAll && listsWrite.Load(drawnCountAt(1u - bare.x / 2u) * 4u) * 300u < inAll)
                ago = 0u;
            else if (ago == 1u && news * 200u < inAll)
                ago = 5u;
        }
        listsWrite.Store(drawnNewAt(2u) * 4u, ago);
        listsWrite.Store(BARE_TURN_AT * 4u, bare.x);
        const uint next = since + 4u + (2u - bare.x);
        const bool off = follows && !bareFits(next); // still the pair before's
        listsWrite.Store(BARE_WAS_OFF_AT * 4u, off ? 1u : 0u);
        listsWrite.Store2(next * 4u, uint2(0u, 0u));
        listsWrite.Store((since + 9u - bare.x / 2u) * 4u, 0u);
        listsWrite.Store(drawnCountAt(bare.x / 2u) * 4u, 0u); // DeltaHudDrawn.hlsl's, for this pair
        listsWrite.Store(drawnSeenAt(bare.x / 2u) * 4u, 0u);
        listsWrite.Store(drawnStaysAt(bare.x / 2u) * 4u, 0u);
        listsWrite.Store(drawnNewAt(bare.x / 2u) * 4u, 0u);
        listsWrite.Store(drawnClearAt(bare.x / 2u) * 4u, 0u);
        if (!follows)
        {
            listsWrite.Store(drawnCountAt(1u - bare.x / 2u) * 4u, 0u);
            listsWrite.Store(drawnNewAt(1u - bare.x / 2u) * 4u, 0u);
            listsWrite.Store(drawnClearAt(1u - bare.x / 2u) * 4u, 0u);
        }
    }
#endif
}
