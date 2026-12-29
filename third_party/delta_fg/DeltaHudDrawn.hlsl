// SPDX-License-Identifier: GPL-3.0-or-later
// Port of xefg-FakeMichau-tuned-by-Valarck (v23, commit b10bec5: src/shaders/tuned/TunedHudDrawn.comp, GPL-3.0) to HLSL cs_6_4.
// D3D12 cs_6_4 -> D12HudDrawn.dxil (layout: hud_warp).
//
// "Cleaner UI" where the game gives a picture without the interface: what it draws in that one too, over the scene, as the lines of a scope.
// It's what is the same in the same place of both real frames, where the scene's motion says that something else should be. Once per pair,
// a group for every Rows tiles of 16 x 16 pixels, one below another. A tile is looked at in one pair of every Turns, and in all of them once
// it or one next to it has some, as the lines go on: a few are enough to find the rest from there, and where there's none it takes little.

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

Texture2D<float4> shownA : register(t2);    // the shown pictures, of the older real frame and of the newer one
Texture2D<float4> shownB : register(t3);
RWByteAddressBuffer map0 : register(u10);   // the motion map's, for where the scene goes
RWByteAddressBuffer map1 : register(u11);
RWByteAddressBuffer lists : register(u16);
RWByteAddressBuffer bareB : register(u23);  // the newer picture without interface
SamplerState bilinear : register(s0);

#define DELTA_HUD_LISTS_WRITES
#define BARE_LISTS lists
#include "DeltaHudLists.hlsli"
#include "DeltaHudApart.hlsli"

static const uint Hole = 0x7FFE7FFFu;       // as DeltaMotionMap.hlsl's
static const uint Border = 0x7FFF7FFFu;
static const uint Turns = 16u;
static const uint Rows = 4u;
static const float Far = 6.0f;              // pixels: what goes less may look the same
groupshared uint has[16];
groupshared uint hasnt[16];
groupshared uint over;                      // the squares with some that the game says
groupshared float4 lights[64];              // of a thread's pixels that stay, in one frame and in the other, and how many, and of all of them
groupshared float4 ranges[64];              // and how much redder than blue they are, as light alone doesn't tell a red mark from a blue thing
groupshared float2 tints[64];
groupshared uint looks[Rows];

float most(float3 v)
{
    return max(max(v.x, v.y), v.z);
}

float2 halvesOf(uint v)
{
    return float2(f16tof32(v & 0xFFFFu), f16tof32(v >> 16u));
}

void find(int2 tile, uint2 local, uint index)
{
    lights[index] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    ranges[index] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    tints[index] = float2(0.0f, 0.0f);
    if (index < 16u)
    {
        has[index] = 0u;
        hasnt[index] = 0u;
    }
    if (index == 0u)
        over = 0u;
    GroupMemoryBarrierWithGroupSync();
    const uint2 q = uint2(tile) * 16u + local * 2u;
    const float2 middle = float2(q) + 1.0f;
    const int2 cell = clamp(int2(middle * size.zw * cells.xy), int2(0, 0), motionOrigin.zw - 1) + 1;
    const uint cellAt = uint(cell.y) * mapStride + uint(cell.x);
    const uint near = map0.Load(cellAt * 4u);
    const uint2 more = map1.Load2(cellAt * 8u);
    const float2 whence = (near == Hole ? asfloat(more) : halvesOf(near == Border ? more.x : near)) * cells.zw * (1.0f + flowStep.w);
    const float2 from = middle + whence;
    [branch] if (dot(whence, whence) > Far * Far && all(from > 1.0f) && all(from < float2(limit.xy) - 1.0f) && all(q < limit.xy - 1u))
    {
        uint stays = 0u;
        uint gone = 0u;
        bool said = false;
        float4 light = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float2 tint = float2(0.0f, 0.0f);
        float4 rest = float4(0.0f, 0.0f, 0.0f, 0.0f);
        [unroll] for (uint i = 0u; i < 4u; ++i)
        {
            const uint2 p = q + uint2(i & 1u, i >> 1u);
            const float3 now = shownB.Load(int3(p, 0)).xyz;
            const float3 was = shownA.Load(int3(p, 0)).xyz;
            const float3 scene = shownA.SampleLevel(bilinear, (float2(p) + 0.5f + whence) * size.zw, 0.0f).xyz;
            const float still = most(abs(now - was));
            const float moved = most(abs(now - scene));
            if (apart(now, bareAt(bareB, int2(p)))) // the game says that it's interface
                said = true;
            else
            {
                const float4 of = float4(dot(now, float3(0.25f, 0.5f, 0.25f)), dot(was, float3(0.25f, 0.5f, 0.25f)), now.x - now.z, was.x - was.z);
                bool stay = moved > 0.06f && still < 0.25f * moved;
                // What goes along with the motion, as a rail, looks the same without being still: past what a thing in front covered it would
                // be found
                [branch] if (stay)
                {
                    const float along = most(abs(now - shownB.SampleLevel(bilinear, (float2(p) + 0.5f - whence) * size.zw, 0.0f).xyz));
                    stay = still < 0.25f * along && along > 0.04f;
                }
                if (stay)
                {
                    ++stays;
                    light += float4(of.xy, 1.0f, of.x * of.x);
                    tint += of.zw;
                }
                else
                {
                    rest += of;
                    if (still > 0.04f && moved < still)
                        ++gone;
                }
            }
        }
        const uint square = (local.y >> 1u) * 4u + (local.x >> 1u);
        lights[index] = light;
        ranges[index] = rest;
        tints[index] = tint;
        if (said)
            InterlockedOr(over, 1u << square);
        if (stays != 0u)
            InterlockedAdd(has[square], stays);
        if (gone != 0u)
            InterlockedAdd(hasnt[square], gone);
    }
    GroupMemoryBarrierWithGroupSync();
    if (index != 0u)
        return;

    uint around = 0u; // what the tiles around have
    uint beside = 0u; // and how many of the ones next to it have some
    [unroll] for (int i = 0; i < 9; ++i)
    {
        const uint have = lists.Load(drawnAt(tile + int2(i % 3, i / 3) - 1) * 4u);
        around |= have;
        if (i != 4 && (have & 0xAAAAAAAAu) != 0u)
            ++beside;
    }
    // Next to interface that the game does tell, it's the faintest of it, as a shadow, which differs too little
    const uint said = over;
    const uint rim = said | ((said & 0x7777u) << 1u) | ((said & 0xEEEEu) >> 1u);
    const uint beyond = rim | (rim << 4u) | (rim >> 4u);
    // It isn't of the color of what is next to it, in either frame, or has more than one: what a thing that moves left behind is all alike
    const bool scope = lists.Load(drawnCountAt(1u - bare.x / 2u) * 4u) * 300u >= tilesInAll(); // as manyDrawn, by the pair before
    uint sure = lists.Load(drawnAt(tile) * 4u);
    uint found = 0u;
    uint many = 0u;
    for (uint i = 0u; i < 16u; ++i)
    {
        const uint count = has[i];
        if (count >= 2u && ((beyond >> i) & 1u) == 0u)
        {
            const uint k = ((i >> 2u) * 8u + (i & 3u)) * 2u;
            const float4 stay = (lights[k] + lights[k + 1u] + lights[k + 8u] + lights[k + 9u]) / float(count);
            const float4 off = float4(stay.xy, (tints[k] + tints[k + 1u] + tints[k + 8u] + tints[k + 9u]) / float(count))
                - (ranges[k] + ranges[k + 1u] + ranges[k + 8u] + ranges[k + 9u]) / max(16.0f - float(count), 1.0f);
            const bool differs = count < 15u && ((off.x * off.y > 0.0f && min(abs(off.x), abs(off.y)) > 0.05f) ||
                (off.z * off.w > 0.0f && min(abs(off.z), abs(off.w)) > 0.2f));
            // Or it's the inside of a plain one, as a label: it's found from its rim on
            if (differs || stay.w - stay.x * stay.x > 0.002f || (count == 16u && (around & 0xAAAAAAAAu) != 0u))
            {
                found |= 1u << i;
                ++many;
            }
        }
    }
    // One alone is by chance. And a line goes on in the next tiles, so it's sure only with some in two of them, or where there's a lot of it
    // already, as the mark in the middle of a scope
    for (uint j = 0u; j < 16u; ++j)
    {
        const uint was = (sure >> (j * 2u)) & 3u;
        const bool here = ((found >> j) & 1u) != 0u;
        uint now = was;
        if (here && (many >= ((around & 0xAAAAAAAAu) != 0u ? 1u : scope ? 2u : 3u) || was >= 2u))
            now = min(was + 1u, (beside >= 2u || scope) ? 3u : 2u);
        else if (!here && hasnt[j] + has[j] >= 4u && was > 0u)
            now = was - 1u;
        sure = (sure & ~(3u << (j * 2u))) | (now << (j * 2u));
    }
    lists.Store(drawnAt(tile) * 4u, sure);
    if (isDrawn(sure))
        addCount(lists, drawnCountAt(bare.x / 2u), 1u); // a tile that isn't looked at has none
}

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 local : SV_GroupThreadID, uint index : SV_GroupIndex)
{
    if (flowLast.w <= 255u)
        return;
    const int2 first = int2(gid.x, gid.y * Rows);
    const int2 last = int2(tilesOf(limit.xy)) - 1;
    if (index < Rows)
    {
        const int2 tile = first + int2(0, index);
        bool some = (flowLast.w + uint(tile.x) * 3u + uint(tile.y) * 5u) % Turns == 0u;
        [unroll] for (int i = 0; i < 9; ++i)
            some = some || lists.Load(drawnAt(tile + int2(i % 3, i / 3) - 1) * 4u) != 0u;
        looks[index] = (some && tile.y <= last.y) ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    [loop] for (uint row = 0u; row < Rows; ++row)
    {
        if (looks[row] != 0u)
        {
            find(first + int2(0, row), local.xy, index);
            GroupMemoryBarrierWithGroupSync();
        }
    }
}
