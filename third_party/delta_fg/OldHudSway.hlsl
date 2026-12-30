// SPDX-License-Identifier: GPL-3.0-or-later
// Port of xefg-FakeMichau-tuned-by-Valarck (v15, commit 6956bfb: src/shaders/tuned/TunedHudSway.comp, GPL-3.0) to HLSL cs_6_4.
// D3D12 cs_6_4 -> D12HudSwayCoarse.dxil (-DCOARSE), D12HudSwayFine.dxil (-DFINE) and D12HudSwaySpread.dxil (-DSPREAD) (layout: hud_warp).
//
// "Cleaner UI" where the game gives a picture without the interface: how far the interface that doesn't stay in its place went between the
// two real frames, as the one of a game that sways with the camera, for DeltaHudBare.hlsli. Once per pair, a group per tile of 16 x 16
// pixels that DeltaHudBare.hlsl found it in. COARSE: the best of all the places up to 56 pixels away, by images of a quarter of the size, and
// if it's in none of them, up to as far from where it would be if it went with the scene.
// FINE: which of the places that the tiles around say is the best one, and to a part of a pixel. SPREAD, a thread for each of all the
// tiles: the same for the ones that are part of the same thing, and for the ones without interface what the nearest one with it has.

cbuffer HudWarpParams : register(b6)
{
    uint4 bare;         // DeltaHudApart.hlsli
    uint4 source;
    uint4 origin;
    uint4 limit;        // words 12..13 = output width, height
    uint4 splat;
    float4 inverse;
    float4 flowStep;
    uint4 flowLast;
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

RWByteAddressBuffer sways : register(u19);    // xy: how far, zw: how sure each is. Of COARSE, z: how sure, w: which way its edges go
ByteAddressBuffer listsRead : register(t32);
#ifndef COARSE
RWByteAddressBuffer before : register(u18);   // what the pass before found
RWByteAddressBuffer tilesNow : register(u21); // DeltaHudBare.hlsl's
#endif

#define BARE_LISTS listsRead
#include "DeltaHudLists.hlsli"
#include "DeltaHudApart.hlsli"

// Left as how sure it is in the tiles without interface that some goes past, in this pair
float pastMark()
{
    return -1.0f - float(flowLast.w & 255u);
}

float most(float2 v)
{
    return max(v.x, v.y);
}

void store(uint2 tile, float4 v)
{
    sways.Store2((tile.y * tilesOf(limit.xy).x + tile.x) * 8u, packHalf4x16(v));
}

#ifndef SPREAD
RWByteAddressBuffer smallA : register(u13);   // of both frames
RWByteAddressBuffer smallB : register(u14);
#endif

#ifdef COARSE
RWByteAddressBuffer map0 : register(u10);     // the motion map's, for where the scene goes
RWByteAddressBuffer map1 : register(u11);
static const uint Hole = 0x7FFE7FFFu;         // as DeltaMotionMap.hlsl's
static const uint Border = 0x7FFF7FFFu;
static const int Range = 14;
static const int Window = 12;
static const int Before = 4;
static const int Region = Window + 2 * Range;
static const int Side = 2 * Range + 1;
static const int Run = 5;                     // places next to each other that are tried at a time (v23, commit b10bec5)
static const int Runs = (Side + Run - 1) / Run;
groupshared float here[Window * Window];
groupshared float there[Region * Region + Run];
groupshared float costs[Side * Side];
groupshared float leasts[64];
groupshared float2 places[64];
groupshared float2 scenes[64];
groupshared float2 nearAt;
groupshared float whole;
groupshared float nearLeast;
groupshared float nearNext;
groupshared uint again;

float2 halvesOf(uint v)
{
    return float2(f16tof32(v & 0xFFFFu), f16tof32(v >> 16u));
}

// How far the scene goes at a place, in pixels
float2 sceneAt(float2 p)
{
    const int2 cell = clamp(int2(p * size.zw * cells.xy), int2(0, 0), motionOrigin.zw - 1) + 1;
    const uint at = uint(cell.y) * mapStride + uint(cell.x);
    const uint known = map0.Load(at * 4u);
    const uint2 more = map1.Load2(at * 8u);
    const float2 v = known == Hole ? asfloat(more) : halvesOf(known == Border ? more.x : known);
    return -v * cells.zw * (1.0f + flowStep.w);
}

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint index : SV_GroupIndex)
{
    uint2 tile;
    if (!takeTile(listsRead, limit.xy, TrialTiles, gid.xy, tile))
        return;
    const int id = int(index);
    const int2 from = int2(tile) * 4 - Before;
    for (int i = id; i < Window * Window; i += 64)
        here[i] = smallAt(smallB, from + int2(i % Window, i / Window));
    scenes[id] = sceneAt((float2(tile) + 0.5f) * 16.0f + (float2(int2(id & 7, id >> 3)) - 3.5f) * 0.1f * float(limit.y));
    if (id == 0)
    {
        whole = 0.125f;
        again = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (id == 0)
    {
        float sum = 0.125f;
        for (int i = 0; i < Window * Window; ++i)
            sum += 0.5f * here[i];
        whole = sum;
    }
    // Where most of the scene around goes, if that is far: what is over a thing of the scene goes there too, or near
    float backed = 0.0f;
    const float farthest = most(abs(scenes[id]));
    if (farthest > 30.0f && farthest < 1000.0f)
    {
        for (int i = 0; i < 64; ++i)
        {
            if (most(abs(scenes[i] - scenes[id])) < 24.0f)
            {
                const float2 o = float2(int2(i & 7, i >> 3)) - 3.5f;
                backed += 1.0f / (1.0f + 0.5f * dot(o, o));
            }
        }
    }
    leasts[id] = backed;
    GroupMemoryBarrierWithGroupSync();
    float2 with = float2(0.0f, 0.0f);
    {
        int first = 0;
        for (int i = 1; i < 64; ++i)
        {
            if (leasts[i] > leasts[first])
                first = i;
        }
        if (leasts[first] >= 1.0f)
            with = round(scenes[first] / 4.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    // First around where it is, and if it isn't there, around where it would be if it went with the scene
    float2 at = float2(0.0f, 0.0f);
    float least = 1e9f;
    float next = 1e9f;
    [loop] for (int turn = 0; turn < 2; ++turn)
    {
        const float2 around = turn == 0 ? float2(0.0f, 0.0f) : with;
        const int2 region = from - int2(around) - Range;
        for (int i = id; i < Region * Region; i += 64)
            there[i] = smallAt(smallA, region + int2(i % Region, i / Region));
        GroupMemoryBarrierWithGroupSync();
        // Every other texel, as on a chessboard. The nearest of those that are as good
        least = 1e9f;
        at = float2(0.0f, 0.0f);
        // Run of them next to each other at a time: they share most of what they read, which is what this takes the longest for
        for (int c = id; c < Runs * Side; c += 64)
        {
            const int2 d = int2(c % Runs * Run, c / Runs); // where it was, for the first
            float sums[Run];
            [unroll] for (int i = 0; i < Run; ++i)
                sums[i] = 0.003f * (abs(float(Range - d.x - i)) + abs(float(Range - d.y)));
            for (int y = 0; y < Window; ++y)
            {
                const int odd = y & 1;
                const int mine = y * Window + odd;
                const int first = (y + d.y) * Region + d.x + odd;
                float row[Window - 2 + Run];
                [unroll] for (int x = 0; x < Window - 2 + Run; ++x)
                    row[x] = there[first + x];
                [unroll] for (int x = 0; x < Window; x += 2)
                {
                    const float one = here[mine + x];
                    [unroll] for (int i = 0; i < Run; ++i)
                        sums[i] += abs(one - row[x + i]);
                }
            }
            [unroll] for (int i = 0; i < Run; ++i)
            {
                if (d.x + i < Side)
                {
                    costs[d.y * Side + d.x + i] = sums[i];
                    if (sums[i] < least)
                    {
                        least = sums[i];
                        at = float2(float(Range - d.x - i), float(Range - d.y));
                    }
                }
            }
        }
        leasts[id] = least;
        places[id] = at;
        GroupMemoryBarrierWithGroupSync();
        least = leasts[0]; // every thread the same one, also where two are as good
        at = places[0];
        for (int i = 0; i < 64; ++i)
        {
            if (leasts[i] < least)
            {
                least = leasts[i];
                at = places[i];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // How much worse the best of the others is, but the ones next to it: among marks that repeat, not much
        next = 1e9f;
        for (int c = id; c < Side * Side; c += 64)
        {
            if (most(abs(float2(Range - int2(c % Side, c / Side)) - at)) > 1.5f)
                next = min(next, costs[c]);
        }
        leasts[id] = next;
        GroupMemoryBarrierWithGroupSync();
        for (int i = 0; i < 64; ++i)
            next = min(next, leasts[i]);
        // To a part of a texel, by how much worse the ones next to it are
        const int2 place = Range - int2(at);
        const int c = place.y * Side + place.x;
        if (place.x > 0 && place.x < Side - 1)
            at.x -= 0.5f * (costs[c - 1] - costs[c + 1]) / max(max(costs[c - 1], costs[c + 1]) - least, 1e-4f);
        if (place.y > 0 && place.y < Side - 1)
            at.y -= 0.5f * (costs[c - Side] - costs[c + Side]) / max(max(costs[c - Side], costs[c + Side]) - least, 1e-4f);
        at += around;
        if (turn == 0)
        {
            if (id == 0)
            {
                nearAt = at;
                nearLeast = least;
                nearNext = next;
                again = (least > 0.2f * whole && any(with != float2(0.0f, 0.0f))) ? 1u : 0u;
            }
            GroupMemoryBarrierWithGroupSync();
            if (again == 0u)
                break;
        }
        else if (least > 0.5f * nearLeast) // it has to be clear
        {
            at = nearAt;
            least = nearLeast;
            next = nearNext;
        }
    }
    if (id != 0)
        return;
    const float sure = (next - least) / whole;
    // Which way its edges go: along them it can't be told how far it went
    float3 edges = float3(0.0f, 0.0f, 0.0f);
    for (int y = 1; y < Window - 1; ++y)
    {
        for (int x = 1; x < Window - 1; ++x)
        {
            const int i = y * Window + x;
            const float2 g = float2(here[i + 1] - here[i - 1], here[i + Window] - here[i - Window]);
            edges += float3(g.x * g.x - g.y * g.y, 2.0f * g.x * g.y, dot(g, g));
        }
    }
    const float turn = atan2(edges.y, edges.x + 1e-9f) / 6.2832f; // of the way across them, twice
    const float edge = floor(15.0f * length(edges.xy) / (edges.z + 1e-6f)) + 0.99f * (turn - floor(turn));
    store(tile, float4(at * 4.0f, min(4.0f * sure * sure, 1.0f), edge));
}
#endif

#ifdef FINE
Texture2D<float4> shownA : register(t2);
Texture2D<float4> shownB : register(t3);
RWByteAddressBuffer bareA : register(u22);
RWByteAddressBuffer bareB : register(u23);

static const int Tries = 14;
static const int Still = 9;
static const int Turned = 13;
static const int Wide = 16;
static const int Window = 24;
static const int Range = 2;
static const int Region = Window + 2 * Range;
static const int Side = 2 * Range + 1;
groupshared float3 said[64]; // how far, and how much that counts
groupshared float backed[64];
groupshared float agreed[Tries];
groupshared float here[Window * Window];
groupshared float there[Region * Region];
groupshared float costs[Side * Side];
groupshared float2 tried[Tries];
groupshared uint wide[Tries];
groupshared float4 facing[64]; // xy: across the edges of the tile, z: how much what it says along them counts, w: its say, if it moves
groupshared float3 turned[64]; // xy: how far this tile goes if all of them turn by that much, z: how many go so
groupshared uint turning;
groupshared float2 placed[64]; // where each of them is from this one, in pixels
static const float Turn = 0.01f;

// The tiles with a say in it: this one, the ones next to it, and seven more rings of eight, each time farther
int2 aroundAt(int i)
{
    static const int2 eight[8] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1), int2(1, 1), int2(-1, -1), int2(1, -1), int2(-1, 1) };
    static const int rings[8] = { 1, 2, 3, 5, 7, 10, 14, 19 };
    return i == 0 ? int2(0, 0) : eight[(i - 1) & 7] * rings[(i - 1) >> 3];
}

// The interface of a pixel, and none
float light(Texture2D<float4> shown, RWByteAddressBuffer bareOf, int2 at)
{
    if (any(at < int2(0, 0)) || any(at >= int2(limit.xy)))
        return 0.0f;
    const float3 s = shown.Load(int3(at, 0)).xyz;
    return apart(s, bareAt(bareOf, at)) ? 0.25f + 0.75f * dot(s, float3(0.25f, 0.5f, 0.25f)) : 0.0f;
}

// The four texels around a place of the small image
float4 smallAround(RWByteAddressBuffer small, float2 at)
{
    const int2 p = int2(floor(at - 0.5f));
    return float4(smallNearest(small, p + int2(0, 1)), smallNearest(small, p + 1), smallNearest(small, p + int2(1, 0)), smallNearest(small, p));
}

// Between the texels of the older frame's
float smallSampled(float2 at)
{
    const precise float2 pos = at - 0.5f;
    const int2 p = int2(floor(pos));
    const float2 f = frac(pos);
    return lerp(lerp(smallNearest(smallA, p), smallNearest(smallA, p + int2(1, 0)), f.x),
                lerp(smallNearest(smallA, p + int2(0, 1)), smallNearest(smallA, p + int2(1, 1)), f.x), f.y);
}

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint index : SV_GroupIndex)
{
    uint2 tile;
    if (!takeTile(listsRead, limit.xy, TrialTiles, gid.xy, tile))
        return;
    const int id = int(index);
    const int2 tileDims = int2(tilesOf(limit.xy));
    {
        const int2 o = aroundAt(id);
        const int2 q = int2(tile) + o;
        placed[id] = 16.0f * float2(o);
        const bool none = any(q < int2(0, 0)) || any(q >= tileDims);
        const float has = none ? 0.0f : loadUnorm2(tilesNow, q, tileDims).y;
        const float4 v = none ? float4(0.0f, 0.0f, 0.0f, 0.0f) : swayOfTile(before, uint2(clamp(q, int2(0, 0), tileDims - 1)));
        float much = (has > 0.0f && has < 0.9f) ? v.z + 0.001f : 0.0f;
        // Interface that stays says so if it isn't plain: a plain one may be a part of one that moves
        if (has > 0.9f)
        {
            const int2 at = q * 4 + 1;
            const float4 some = float4(smallAt(smallB, at), smallAt(smallB, at + int2(1, 0)), smallAt(smallB, at + int2(0, 1)), smallAt(smallB, at + 1));
            if (max(max(some.x, some.y), max(some.z, some.w)) - min(min(some.x, some.y), min(some.z, some.w)) > 0.1f)
                much = 0.3f;
        }
        const float to = 3.1416f * frac(v.w) / 0.99f;
        const float across = 1.0f - 0.8f / 15.0f * floor(v.w);
        const float says = (has > 0.0f && has < 0.9f) ? (sqrt(v.z) + 0.03f) / (1.0f + 0.05f * float(id)) : 0.0f;
        // One that says it stays may have the rim of a map that turns, or its middle: less of them
        facing[id] = float4(cos(to), sin(to), across * across, most(abs(v.xy)) < 2.0f ? -says : says);
        said[id] = float3(has > 0.9f ? float2(0.0f, 0.0f) : v.xy, much / (1.0f + 0.05f * float(id)));
        if (id < Tries)
            wide[id] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    float sum = 0.0f;
    for (int i = 0; i < 64; ++i)
    {
        if (most(abs(said[i].xy - said[id].xy)) < 4.5f)
            sum += said[i].z;
    }
    backed[id] = said[id].z > 0.0f ? sum : 0.0f;
    GroupMemoryBarrierWithGroupSync();
    if (id == 0)
    {
        // What this tile and the ones next to it say, that it stays, and the three that the most tiles say
        int first = 0;
        int second = 0;
        int third = 0;
        float whole = 1e-6f;
        float other = 0.0f;
        float another = 0.0f;
        float stay = 0.0f;
        float going = 0.0f;
        float together = 0.0f;
        for (int i = 0; i < 64; ++i)
        {
            const float far = most(abs(said[i].xy));
            whole += said[i].z;
            if (backed[i] > backed[first])
                first = i;
            if (far < 1.0f)
                stay += said[i].z;
            else if (far >= 5.0f)
            {
                going += said[i].z;
                together = max(together, backed[i]);
            }
        }
        for (int i = 0; i < 64; ++i)
        {
            if (most(abs(said[i].xy - said[first].xy)) >= 4.5f && backed[i] > other)
            {
                other = backed[i];
                second = i;
            }
        }
        for (int i = 0; i < 64; ++i)
        {
            if (most(abs(said[i].xy - said[first].xy)) >= 4.5f && most(abs(said[i].xy - said[second].xy)) >= 4.5f && backed[i] > another)
            {
                another = backed[i];
                third = i;
            }
        }
        for (int i = 0; i < Tries; ++i)
        {
            const int from = i < Still ? i : i == Still + 2 ? second : i == Still + 3 ? third : first;
            tried[i] = i == Still ? float2(0.0f, 0.0f) : said[from].xy;
            agreed[i] = i == Still ? stay / whole : backed[from] / whole;
        }
        // Tiles that move, and not all the same way, and enough of them for the ones that stay to be a rim
        float moving = 1e-6f;
        float stays = 0.0f;
        for (int i = 0; i < 64; ++i)
        {
            moving += max(facing[i].w, 0.0f);
            stays += max(-facing[i].w, 0.0f);
        }
        turning = ((backed[first] < 0.92f * whole || together < 0.92f * going) && moving > 0.35f * (moving + stays)) ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    // It may turn, as a map that goes with the camera does: then no two tiles go the same way. Each thread tries an angle, by what the tiles
    // that move say across their edges
    [branch] if (turning != 0u)
    {
        const float angle = Turn * float(id - 32);
        const float s = sin(angle);
        const float c1 = 1.0f - cos(angle);
        float2 T = float2(0.0f, 0.0f);
        float all = 0.0f;
        [loop] for (int k = 0; k < 4; ++k)
        {
            const float far = k == 0 ? 1e6f : k == 1 ? 12.0f : k == 2 ? 6.0f : 3.0f;
            const float close = 1.0f / (far * far);
            float3 m = float3(1e-6f, 0.0f, 1e-6f);
            float2 v = float2(0.0f, 0.0f);
            all = 0.0f;
            [loop] for (int i = 0; i < 64; ++i)
            {
                if (facing[i].w <= 0.0f)
                    continue;
                const float2 at = placed[i];
                const float2 to = said[i].xy - float2(c1 * at.x - s * at.y, s * at.x + c1 * at.y);
                const float2 n = facing[i].xy;
                const float2 off = to - T;
                const float l = facing[i].z;
                const float a = dot(n, off);
                const float c = (a * a + l * (dot(off, off) - a * a)) * close;
                const float w = facing[i].w / (1.0f + c * c);
                const float3 g = float3(n.x * n.x + l * n.y * n.y, (1.0f - l) * n.x * n.y, n.y * n.y + l * n.x * n.x);
                m += w * g;
                v += w * float2(dot(g.xy, to), dot(g.yz, to));
                all += w;
            }
            T = float2(m.z * v.x - m.y * v.y, m.x * v.y - m.y * v.x) / (m.x * m.z - m.y * m.y);
        }
        turned[id] = float3(T, all);
    }
    GroupMemoryBarrierWithGroupSync();
    if (id == 0 && turning != 0u)
    {
        int turn = 32;
        float moving = 1e-6f;
        for (int i = 0; i < 64; ++i)
        {
            if (turned[i].z > turned[turn].z)
                turn = i;
            moving += max(facing[i].w, 0.0f);
        }
        if (turned[turn].z > 0.75f * moving && most(abs(turned[turn].xy)) < 64.0f)
        {
            tried[Turned] = turned[turn].xy;
            agreed[Turned] = turned[turn].z / moving;
            turning = 2u;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // Over more than the tile. Letters and marks repeat, and of places that are about as good, it's the one that the most tiles say
    float sums[Tries];
    [unroll] for (int c = 0; c < Tries; ++c)
        sums[c] = 0.0f;
    for (int i = id; i < Wide * Wide / 2; i += 64)
    {
        const int y = i / (Wide / 2);
        const int2 q = int2(tile) * 4 + 2 - Wide / 2 + int2((i % (Wide / 2)) * 2 + (y & 1), y);
        const float mine = smallAt(smallB, q);
        for (int c = 0; c < Tries; ++c)
            sums[c] += abs(mine - smallSampled(float2(q) + 0.5f - tried[c] / 4.0f));
    }
    for (int c = 0; c < Tries; ++c)
        InterlockedAdd(wide[c], uint(sums[c] * 4096.0f));
    GroupMemoryBarrierWithGroupSync();
    int first = 0;
    float best = 1e9f;
    for (int c = 0; c < Tries; ++c)
    {
        const float cost = (float(wide[c]) / 4096.0f + 0.25f) * (c == Still ? 0.7f - 0.35f * agreed[c] : 1.0f - 0.8f * agreed[c]);
        if (cost < best)
        {
            best = cost;
            first = c;
        }
    }
    // By the pixels, up to two farther
    const int2 d = int2(round(tried[first]));
    const int2 from = int2(tile) * 16 + 8 - Window / 2;
    for (int i = id; i < Window * Window; i += 64)
        here[i] = light(shownB, bareB, from + int2(i % Window, i / Window));
    for (int i = id; i < Region * Region; i += 64)
        there[i] = light(shownA, bareA, from - d - Range + int2(i % Region, i / Region));
    GroupMemoryBarrierWithGroupSync();
    for (int c = id; c < Side * Side; c += 64)
    {
        const int2 o = int2(c % Side, c / Side);
        float cost = 0.01f * float(abs(o.x - Range) + abs(o.y - Range));
        for (int y = 0; y < Window; ++y)
            for (int x = y & 1; x < Window; x += 2)
                cost += abs(here[y * Window + x] - there[(y + o.y) * Region + x + o.x]);
        costs[c] = cost;
    }
    GroupMemoryBarrierWithGroupSync();
    if (id != 0)
        return;
    int least = Side * Range + Range;
    for (int c = 0; c < Side * Side; ++c)
    {
        if (costs[c] < costs[least])
            least = c;
    }
    float all = 0.01f;
    for (int i = 0; i < Window * Window; ++i)
        all += 0.5f * here[i];
    const int2 o = int2(least % Side, least / Side);
    const float cost = costs[least];
    float2 part = float2(0.0f, 0.0f);
    float2 sure = float2(0.0f, 0.0f);
    if (o.x > 0 && o.x < Side - 1)
    {
        const float l = costs[least - 1];
        const float r = costs[least + 1];
        const float worse = max(max(l, r) - cost, 1e-4f);
        part.x = 0.5f * (l - r) / worse;
        sure.x = worse / all;
    }
    if (o.y > 0 && o.y < Side - 1)
    {
        const float l = costs[least - Side];
        const float r = costs[least + Side];
        const float worse = max(max(l, r) - cost, 1e-4f);
        part.y = 0.5f * (l - r) / worse;
        sure.y = worse / all;
    }
    // What is as it was where this would come from didn't leave it, as one of the digits of a number for another
    const float2 source = float2(int2(tile) * 16 + 8 - d + o - Range);
    float stayed = 0.0f;
    float2 range = float2(1.0f, 0.0f);
    [unroll] for (int i = 0; i < 4; ++i)
    {
        const float2 at = (source + 8.0f * float2(float(i & 1), float(i >> 1)) - 4.0f) / 4.0f;
        const float4 was = smallAround(smallA, at);
        const float4 is = smallAround(smallB, at);
        stayed += dot(abs(was - is), float4(1.0f, 1.0f, 1.0f, 1.0f));
        range.x = min(range.x, min(min(was.x, was.y), min(was.z, was.w)));
        range.y = max(range.y, max(max(was.x, was.y), max(was.z, was.w)));
    }
    // It changed, or it went farther than that
    const bool copied = first != Still && most(abs(float2(d))) > 8.0f && stayed < 0.12f && range.y - range.x > 0.1f;
    const bool lost = copied || cost > (first == Turned ? 0.2f : 0.28f) * all + 1.0f;
    const float2 went = float2(d) - float2(o - Range) - part;
    // Not sure of its own, or not found: as the rest of what turns
    if (turning == 2u && !copied && first != Still && (lost || (most(sure) < 0.3f && most(abs(went - tried[Turned])) > 3.0f)))
        store(tile, float4(tried[Turned], 0.0f, 0.0f));
    else
    {
        store(tile, first == Still ? float4(0.0f, 0.0f, 0.0f, 0.0f) : lost ? float4(Nowhere, Nowhere, 0.0f, 0.0f) : float4(went, sure));
        // For the tiles that it goes past, farther than SPREAD looks
        const float steps = ceil(most(abs(went)) / 8.0f);
        [branch] if (first != Still && !lost && steps > 5.0f)
        {
            [loop] for (float i = 1.0f; i <= steps; i += 1.0f)
            {
                const float2 past = (float2(tile) * 16.0f - went * i / steps) / 16.0f;
                [unroll] for (int k = 0; k < 4; ++k)
                {
                    const int2 q = int2(floor(past)) + int2(k & 1, k >> 1);
                    if (!any(q < int2(0, 0)) && !any(q >= tileDims) && loadUnorm2(tilesNow, q, tileDims).y == 0.0f)
                        store(uint2(q), float4(went, pastMark(), i / steps));
                }
            }
        }
    }
}
#endif

#ifdef SPREAD
static const int Far = 4;

float2 turnedBy(float2 turn, float2 o)
{
    return float2(turn.x * o.x - turn.y * o.y, turn.x * o.y + turn.y * o.x);
}

float interfaceOf(int2 tile, int2 tileDims)
{
    return (any(tile < int2(0, 0)) || any(tile >= tileDims)) ? 0.0f : loadUnorm2(tilesNow, tile, tileDims).y;
}

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    const int2 tileDims = int2(tilesOf(limit.xy));
    const int2 tile = int2(tid.xy);
    // Without any, nobody reads it (DeltaHudTiles.hlsl)
    if (any(tile >= tileDims) || listsRead.Load(BARE_SWAYING_AT * 4u) == 0u)
        return;
    int least = 1000;
    int2 at = tile;
    float kind = 0.0f;
    bool blind = false;
    for (int y = -Far; y <= Far; ++y)
    {
        for (int x = -Far; x <= Far; ++x)
        {
            const int2 q = tile + int2(x, y);
            int away = x * x + y * y;
            const float has = interfaceOf(q, tileDims);
            // One that can't tell whether it moves, by the ones next to it if they can: a bar that jumps far comes in pieces otherwise
            const bool unsure = has > 0.9f && has < 0.96f;
            if (away == 0)
                blind = unsure;
            if (unsure)
                away += away == 0 ? 8 : 40;
            if (has > 0.0f && away < least)
            {
                least = away;
                at = q;
                kind = has;
            }
        }
    }
    float2 v = kind == 0.0f ? float2(Nowhere, Nowhere) : float2(0.0f, 0.0f);
    [branch] if (kind == 0.0f)
    {
        const float4 past = swayOfTile(before, uint2(tile));
        if (past.z == pastMark())
        {
            // If the ones next to where it came from say so too
            const int2 from = int2(floor(float2(tile) + 0.5f + past.xy * past.w / 16.0f));
            int same = 0;
            for (int i = 0; i < 9; ++i)
            {
                const int2 q = from + int2(i % 3, i / 3) - 1;
                if (interfaceOf(q, tileDims) == 0.0f)
                    continue;
                if (most(abs(swayOfTile(before, uint2(clamp(q, int2(0, 0), tileDims - 1))).xy - past.xy)) < 3.0f)
                    ++same;
            }
            if (same >= 3)
                v = past.xy;
        }
    }
    if (kind > 0.0f && kind < 0.9f)
    {
        // A tile can't be sure along an edge, or among marks that repeat, and the ones around may be
        float4 of[25];
        float2 says[25];
        float beside[25];
        for (int i = 0; i < 25; ++i)
        {
            const int2 o = int2(i % 5, i / 5) - 2;
            const int2 q = at + o;
            const float has = interfaceOf(q, tileDims);
            beside[i] = (has > 0.0f && has < 0.9f) ? 1.0f / float(1 + o.x * o.x + o.y * o.y) : 0.0f;
            of[i] = beside[i] > 0.0f ? swayOfTile(before, uint2(clamp(q, int2(0, 0), tileDims - 1))) : float4(Nowhere, Nowhere, 0.0f, 0.0f);
            says[i] = of[i].x == Nowhere ? float2(0.0f, 0.0f) : (of[i].zw * of[i].zw + 1e-4f) * beside[i];
        }
        // Its own, unless it's alone in it
        int first = 12;
        float own = 0.0f;
        float best = 0.0f;
        for (int c = 0; c < 25; ++c)
        {
            if (of[c].x == Nowhere)
                continue;
            float sum = 0.0f;
            for (int i = 0; i < 25; ++i)
            {
                if (most(abs(of[i].xy - of[c].xy)) < 3.0f)
                    sum += says[i].x + says[i].y;
            }
            if (c == 12)
                own = sum;
            if (sum > best)
            {
                best = sum;
                first = c;
            }
        }
        // What hardly moved stays. The parts of one thing go together: if the ones around don't say about the same, it's something else that
        // isn't in the picture without interface, as the brightest of the scene if that is from before it's toned, and that isn't found so.
        // But its own may be the mark next to it, among ones that repeat: then what the most of them say, if they do
        const int tries[2] = { best > 3.0f * own ? first : 12, first };
        v = float2(Nowhere, Nowhere);
        for (int k = 0; k < 2 && v.x == Nowhere; ++k)
        {
            const float2 one = of[tries[k]].xy;
            float2 sum = float2(0.0f, 0.0f);
            float2 whole = float2(0.0f, 0.0f);
            for (int i = 0; i < 25; ++i)
            {
                if (most(abs(of[i].xy - one)) < 4.5f)
                {
                    sum += says[i] * of[i].xy;
                    whole += says[i];
                }
            }
            float2 mean = whole.x > 0.0f ? sum / whole : one;
            float2 turn = float2(0.0f, 0.0f);
            // What turns goes farther the farther it is
            {
                float4 centre = float4(0.0f, 0.0f, 0.0f, 0.0f);
                float3 slope = float3(0.0f, 0.0f, 1.0f);
                float w[25];
                float all = 1e-9f;
                for (int i = 0; i < 25; ++i)
                {
                    w[i] = most(abs(of[i].xy - mean)) < 6.0f ? min(says[i].x, says[i].y) + 0.1f * max(says[i].x, says[i].y) : 0.0f;
                    centre += w[i] * float4(of[i].xy, float2(int2(i % 5, i / 5) - 2));
                    all += w[i];
                }
                centre /= all;
                for (int i = 0; i < 25; ++i)
                {
                    if (w[i] > 0.0f)
                    {
                        const float2 o = float2(int2(i % 5, i / 5) - 2) - centre.zw;
                        const float2 off = of[i].xy - centre.xy;
                        slope += w[i] / all * float3(dot(o, off), o.x * off.y - o.y * off.x, dot(o, o));
                    }
                }
                if (all > 1e-8f)
                {
                    turn = slope.xy / slope.z;
                    mean = centre.xy - turnedBy(turn, centre.zw);
                }
            }
            // One that wasn't found says less than one that goes another way: it's how the end of a bar is, plain along it. Not from far away,
            // where what is found may be another one alike
            const float unfound = most(abs(mean)) < 100.0f ? 0.5f : 1.0f;
            float with = 0.0f;
            float others = 0.0f;
            int many = 0;
            for (int i = 0; i < 25; ++i)
            {
                if (i != 12 && beside[i] > 0.0f)
                {
                    others += of[i].x == Nowhere ? unfound * beside[i] : beside[i];
                    if (most(abs(of[i].xy - mean - turnedBy(turn, float2(int2(i % 5, i / 5) - 2)))) < 3.0f)
                    {
                        with += beside[i];
                        ++many;
                    }
                }
            }
            if (most(abs(mean)) < 0.35f)
                v = float2(0.0f, 0.0f);
            else if (mean.x < 0.5f * Nowhere && many > 1 && with >= 0.45f * others)
                v = mean;
        }
    }
    // But only if those moved a lot: next to a map that turns its rim stays
    if (blind && (v.x == Nowhere || most(abs(v)) < 20.0f))
        v = float2(0.0f, 0.0f);
    store(uint2(tile), float4(v, 0.0f, 0.0f));
}
#endif
