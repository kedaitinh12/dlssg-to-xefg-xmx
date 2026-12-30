// SPDX-License-Identifier: GPL-3.0-or-later
// Port of xefg-FakeMichau-tuned-by-Valarck (v23.1, commit 17c905b: src/shaders/tuned/TunedHudSway.comp, GPL-3.0) to HLSL cs_6_4.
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

// smallAt without a branch, so that many are read at once and not one after the other
float smallOf(RWByteAddressBuffer small, int2 at)
{
    const int2 inside = clamp(at, int2(0, 0), smallDims() - 1);
    const float v = smallNearest(small, inside);
    return all(at == inside) ? v : 0.0f;
}

// What the group keeps, in the same place what isn't needed at the same time: the less it takes, the more groups go at once, and most of what
// one of them does is waiting for memory
#ifdef COARSE
static const int Range = 14;
static const int Window = 12;
static const int Before = 4;
static const int Region = Window + 2 * Range;
static const int Side = 2 * Range + 1;
static const int Run = 15;                    // places next to each other that a thread tries
static const int Runs = (Side + Run - 1) / Run;
static const int Few = 6;
groupshared float here[Window * Window];
groupshared float room[Region * Region + 2];
groupshared float adds[4];
#define there(i) room[i]
#define costs(i) room[i]
static const uint Scenes = uint(Side * Side);
static const uint Parts = 1024u;
#else
static const int Tries = 14;
static const int Still = 9;
static const int Turned = 13;
static const int Wide = 16;
static const int Window = 24;
static const int Range = 2;
static const int Region = Window + 2 * Range;
static const int Side = 2 * Range + 1;
groupshared float room[Window * Window + Region * Region];
groupshared float costs[Side * Side];
#define here(i) room[i]
#define there(i) room[Window * Window + (i)]
static const uint Saying = 0u;
static const uint Goes = 256u;
static const uint Facing = 512u;
static const uint Parts = 768u;
#endif

float4 four(uint at)
{
    return float4(room[at], room[at + 1u], room[at + 2u], room[at + 3u]);
}

void keep(uint at, float4 v)
{
    room[at] = v.x;
    room[at + 1u] = v.y;
    room[at + 2u] = v.z;
    room[at + 3u] = v.w;
}

#ifdef COARSE
// Of those with the least x, the one with the least w
float4 lesser(float4 a, float4 b)
{
    return (a.x < b.x || (a.x == b.x && a.w < b.w)) ? a : b;
}
#else
// The first of those with the least x, and the least w apart
float4 lesser(float4 a, float4 b)
{
    return float4(a.x < b.x ? a.xyz : b.xyz, min(a.w, b.w));
}
#endif

// Of all the threads, by eights and then of those: a thread that goes through all of them by itself has the others waiting for it
float leastOf(uint id, float mine)
{
    room[Parts + id] = mine;
    GroupMemoryBarrierWithGroupSync();
    if (id < 8u)
    {
        float some = room[Parts + id * 8u];
        [unroll] for (uint i = 1u; i < 8u; ++i)
            some = min(some, room[Parts + id * 8u + i]);
        room[Parts + 64u + id] = some;
    }
    GroupMemoryBarrierWithGroupSync();
    float least = room[Parts + 64u];
    [unroll] for (uint i = 1u; i < 8u; ++i)
        least = min(least, room[Parts + 64u + i]);
    GroupMemoryBarrierWithGroupSync();
    return least;
}

float4 leastOf4(uint id, float4 mine)
{
    keep(Parts + id * 4u, mine);
    GroupMemoryBarrierWithGroupSync();
    if (id < 8u)
    {
        float4 some = four(Parts + id * 32u);
        [unroll] for (uint i = 1u; i < 8u; ++i)
            some = lesser(four(Parts + id * 32u + i * 4u), some);
        keep(Parts + 256u + id * 4u, some);
    }
    GroupMemoryBarrierWithGroupSync();
    float4 least = four(Parts + 256u);
    [unroll] for (uint i = 1u; i < 8u; ++i)
        least = lesser(four(Parts + 256u + i * 4u), least);
    GroupMemoryBarrierWithGroupSync();
    return least;
}
#endif

#ifdef COARSE
RWByteAddressBuffer map0 : register(u10);     // the motion map's, for where the scene goes
RWByteAddressBuffer map1 : register(u11);
static const uint Hole = 0x7FFE7FFFu;         // as DeltaMotionMap.hlsl's
static const uint Border = 0x7FFF7FFFu;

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
    {
        float some[3];
        [unroll] for (int k = 0; k < 3; ++k)
            some[k] = smallOf(smallB, from + int2((id + 64 * k) % Window, (id + 64 * k) / Window));
        [unroll] for (int j = 0; j < 3; ++j)
        {
            if (id + 64 * j < Window * Window)
                here[id + 64 * j] = some[j];
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // How much there is of it, and which way its edges go: along them it can't be told how far it went. A thread for each of the four, and
    // what they add up is where the other frame's will be
    for (int i = id; i < Window * Window; i += 64)
    {
        const int2 q = int2(i % Window, i / Window);
        float2 g = float2(0.0f, 0.0f);
        if (all(q > int2(0, 0)) && all(q < int2(Window - 1, Window - 1)))
            g = float2(here[i + 1] - here[i - 1], here[i + Window] - here[i - Window]);
        room[i] = 0.5f * here[i];
        room[Window * Window + i] = g.x * g.x - g.y * g.y;
        room[2 * Window * Window + i] = 2.0f * g.x * g.y;
        room[3 * Window * Window + i] = dot(g, g);
    }
    GroupMemoryBarrierWithGroupSync();
    if (id < 4)
    {
        float sum = id == 0 ? 0.125f : 0.0f;
        for (int y = 0; y < Window; ++y)
        {
            [unroll] for (int x = 0; x < Window; ++x)
                sum += room[(id * Window + y) * Window + x];
        }
        adds[id] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    const float whole = adds[0];
    // First around where it is, and if it isn't there, around where it would be if it went with the scene
    float2 at = float2(0.0f, 0.0f);
    float2 nearAt = float2(0.0f, 0.0f);
    float2 around = float2(0.0f, 0.0f);
    float least = 1e9f;
    float next = 1e9f;
    float nearLeast = 1e9f;
    float nearNext = 1e9f;
    [loop] for (int turn = 0; turn < 2; ++turn)
    {
        if (turn == 1)
        {
            nearAt = at;
            nearLeast = least;
            nearNext = next;
            if (least <= 0.2f * whole)
                break;
            // Where most of the scene around goes, if that is far: what is over a thing of the scene goes there too, or near
            const float2 scene = sceneAt((float2(tile) + 0.5f) * 16.0f + (float2(int2(id & 7, id >> 3)) - 3.5f) * 0.1f * float(limit.y));
            const uint mine = Scenes + index * 2u;
            room[mine] = scene.x;
            room[mine + 1u] = scene.y;
            GroupMemoryBarrierWithGroupSync();
            float backed = 0.0f;
            const float farthest = most(abs(scene));
            if (farthest > 30.0f && farthest < 1000.0f)
            {
                for (int i = 0; i < 64; ++i)
                {
                    const float2 its = float2(room[Scenes + uint(i) * 2u], room[Scenes + uint(i) * 2u + 1u]);
                    if (most(abs(its - scene)) < 24.0f)
                    {
                        const float2 o = float2(int2(i & 7, i >> 3)) - 3.5f;
                        backed += 1.0f / (1.0f + 0.5f * dot(o, o));
                    }
                }
            }
            const float4 scenes = leastOf4(index, float4(-backed, scene, 0.0f));
            if (scenes.x <= -1.0f)
                around = round(scenes.yz / 4.0f);
            if (all(around == float2(0.0f, 0.0f)))
                break;
        }
        const int2 region = from - int2(around) - Range;
        // By squares of 8 x 8, all of them at once
        {
            float texels[Region * Region / 64];
            const int2 own = int2(id & 7, id >> 3);
            [unroll] for (int k = 0; k < Region * Region / 64; ++k)
                texels[k] = smallOf(smallA, region + int2(k % (Region / 8), k / (Region / 8)) * 8 + own);
            [unroll] for (int j = 0; j < Region * Region / 64; ++j)
            {
                const int2 place = int2(j % (Region / 8), j / (Region / 8)) * 8 + own;
                there(place.y * Region + place.x) = texels[j];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // Every other texel, as on a chessboard. The nearest of those that are as good, and of those as near, by fives, a
        // fixed one. A thread has Run of them next to each other: they share most of what they read
        const int2 d = int2(id % Runs * Run, id / Runs); // where it was, for the first
        float sums[Run];
        float4 best = float4(1e9f, 0.0f, 0.0f, 1e9f);
        [unroll] for (int s = 0; s < Run; ++s)
            sums[s] = 0.003f * (abs(float(Range - d.x - s)) + abs(float(Range - d.y)));
        if (id < Runs * Side)
        {
            for (int y = 0; y < Window; ++y)
            {
                const int odd = y & 1;
                const int mine = y * Window + odd;
                const int first = (y + d.y) * Region + d.x + odd;
                float row[Window - 2 + Run];
                [unroll] for (int r = 0; r < Window - 2 + Run; ++r)
                    row[r] = there(first + r); // past the row's end only for the places beyond the last one, which don't count
                [unroll] for (int x = 0; x < Window; x += 2)
                {
                    const float one = here[mine + x];
                    [unroll] for (int i = 0; i < Run; ++i)
                        sums[i] += abs(one - row[x + i]);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync(); // where the other frame's was, there's room for the costs
        if (id < Runs * Side)
        {
            [unroll] for (int i = 0; i < Run; ++i)
            {
                if (d.x + i < Side)
                {
                    costs(d.y * Side + d.x + i) = sums[i];
                    const int c = d.y * Few + (d.x + i) / 5;
                    best = lesser(float4(sums[i], float(Range - d.x - i), float(Range - d.y), float((c & 63) * 4 + c / 64)), best);
                }
            }
        }
        best = leastOf4(index, best);
        least = best.x;
        at = best.yz;
        // How much worse the best of the others is, but the ones next to it: among marks that repeat, not much
        next = 1e9f;
        if (id < Runs * Side)
        {
            [unroll] for (int i = 0; i < Run; ++i)
            {
                if (d.x + i < Side && most(abs(float2(float(Range - d.x - i), float(Range - d.y)) - at)) > 1.5f)
                    next = min(next, sums[i]);
            }
        }
        next = leastOf(index, next);
        // To a part of a texel, by how much worse the ones next to it are
        const int2 place = Range - int2(at);
        const int c = place.y * Side + place.x;
        if (place.x > 0 && place.x < Side - 1)
            at.x -= 0.5f * (costs(c - 1) - costs(c + 1)) / max(max(costs(c - 1), costs(c + 1)) - least, 1e-4f);
        if (place.y > 0 && place.y < Side - 1)
            at.y -= 0.5f * (costs(c - Side) - costs(c + Side)) / max(max(costs(c - Side), costs(c + Side)) - least, 1e-4f);
        at += around;
        if (turn == 1 && least > 0.5f * nearLeast) // it has to be clear
        {
            at = nearAt;
            least = nearLeast;
            next = nearNext;
        }
    }
    if (id != 0)
        return;
    const float sure = (next - least) / whole;
    const float3 edges = float3(adds[1], adds[2], adds[3]);
    const float turned = atan2(edges.y, edges.x + 1e-9f) / 6.2832f; // of the way across them, twice
    const float edge = floor(15.0f * length(edges.xy) / (edges.z + 1e-6f)) + 0.99f * (turned - floor(turned));
    store(tile, float4(at * 4.0f, min(4.0f * sure * sure, 1.0f), edge));
}
#endif

#ifdef FINE
Texture2D<float4> shownA : register(t2);
Texture2D<float4> shownB : register(t3);
RWByteAddressBuffer bareA : register(u22);
RWByteAddressBuffer bareB : register(u23);

groupshared float2 said[Still];   // how far the nearest ones say
groupshared float backing[Still]; // and how many say so
groupshared uint wide[Tries];
groupshared uint counting[2];
groupshared uint moving[2];
groupshared uint resting[2];
// And in room, only of the ones that count, by their order. Saying: how far each says, and how much that counts. Goes: of the ones that move,
// where it is from this one, in pixels, and how far it says. Facing: xy: across its edges, z: how much what it says along them counts, w: its
// say, and from the end the say of the ones that say it stays
static const float Turn = 0.01f;

uint orderOf(uint2 bits, uint i)
{
    return i < 32u ? countbits(bits.x & ((1u << i) - 1u)) : countbits(bits.x) + countbits(bits.y & ((1u << (i - 32u)) - 1u));
}

// The tiles with a say in it: this one, the ones next to it, and seven more rings of eight, each time farther
int2 aroundAt(int i)
{
    static const int2 eight[8] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1), int2(1, 1), int2(-1, -1), int2(1, -1), int2(-1, 1) };
    static const int rings[8] = { 1, 2, 3, 5, 7, 10, 14, 19 };
    return i == 0 ? int2(0, 0) : eight[(i - 1) & 7] * rings[(i - 1) >> 3];
}

static const int Once = 5;

// The interface of some pixels, and none. All of them are read at once: as many as leave registers for the other groups
void lights(Texture2D<float4> shown, RWByteAddressBuffer bareOf, int2 at[Once], out float light[Once])
{
    const int2 last = int2(limit.xy) - 1;
    float3 seen[Once];
    float3 behind[Once];
    [unroll] for (int k = 0; k < Once; ++k)
    {
        const int2 p = clamp(at[k], int2(0, 0), last);
        seen[k] = shown.Load(int3(p, 0)).xyz;
        behind[k] = bareAt(bareOf, p);
    }
    [unroll] for (int j = 0; j < Once; ++j)
    {
        const bool has = apart(seen[j], behind[j]) && all(at[j] == clamp(at[j], int2(0, 0), last));
        light[j] = has ? 0.25f + 0.75f * dot(seen[j], float3(0.25f, 0.5f, 0.25f)) : 0.0f;
    }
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

// What the tiles that move say of how far this one goes, if all of them turn by an angle. m and v: what they add up
struct Said
{
    float3 m;
    float2 v;
};

void add(inout Said sums, float2 n, float l, float2 to, float w)
{
    const float3 g = float3(n.x * n.x + l * n.y * n.y, (1.0f - l) * n.x * n.y, n.y * n.y + l * n.x * n.x);
    sums.m += w * g;
    sums.v += w * float2(dot(g.xy, to), dot(g.yz, to));
}

float2 solved(Said sums)
{
    return float2(sums.m.z * sums.v.x - sums.m.y * sums.v.y, sums.m.x * sums.v.y - sums.m.y * sums.v.x) / (sums.m.x * sums.m.z - sums.m.y * sums.m.y);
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
    if (id < 2)
    {
        counting[id] = 0u;
        moving[id] = 0u;
        resting[id] = 0u;
    }
    if (id < Tries)
        wide[id] = 0u;
    float3 say;
    float4 go;
    float4 face;
    float stays;
    {
        const int2 o = aroundAt(id);
        const int2 q = int2(tile) + o;
        const int2 inside = clamp(q, int2(0, 0), tileDims - 1);
        const bool none = any(q != inside);
        const float its = loadUnorm2(tilesNow, inside, tileDims).y;
        const float has = none ? 0.0f : its;
        const float4 found = swayOfTile(before, uint2(inside));
        const float4 v = none ? float4(0.0f, 0.0f, 0.0f, 0.0f) : found;
        float much = (has > 0.0f && has < 0.9f) ? v.z + 0.001f : 0.0f;
        // Interface that stays says so if it isn't plain: a plain one may be a part of one that moves
        if (has > 0.9f)
        {
            const int2 at = q * 4 + 1;
            const float4 some = float4(smallOf(smallB, at), smallOf(smallB, at + int2(1, 0)), smallOf(smallB, at + int2(0, 1)), smallOf(smallB, at + 1));
            if (max(max(some.x, some.y), max(some.z, some.w)) - min(min(some.x, some.y), min(some.z, some.w)) > 0.1f)
                much = 0.3f;
        }
        say = float3(has > 0.9f ? float2(0.0f, 0.0f) : v.xy, much / (1.0f + 0.05f * float(id)));
        const float to = 3.1416f * frac(v.w) / 0.99f;
        const float across = 1.0f - 0.8f / 15.0f * floor(v.w);
        const float says = (has > 0.0f && has < 0.9f) ? (sqrt(v.z) + 0.03f) / (1.0f + 0.05f * float(id)) : 0.0f;
        // One that says it stays may have the rim of a map that turns, or its middle: less of them
        const bool stay = most(abs(v.xy)) < 2.0f;
        stays = stay ? says : 0.0f;
        go = float4(16.0f * float2(o), v.xy);
        face = float4(cos(to), sin(to), across * across, stay ? 0.0f : says);
    }
    if (id < Still)
        said[id] = say.xy;
    GroupMemoryBarrierWithGroupSync();
    if (say.z > 0.0f)
        InterlockedOr(counting[index >> 5u], 1u << (index & 31u));
    if (face.w > 0.0f)
        InterlockedOr(moving[index >> 5u], 1u << (index & 31u));
    if (stays > 0.0f)
        InterlockedOr(resting[index >> 5u], 1u << (index & 31u));
    GroupMemoryBarrierWithGroupSync();
    const uint2 those = uint2(counting[0], counting[1]);
    const uint2 movers = uint2(moving[0], moving[1]);
    const uint2 resters = uint2(resting[0], resting[1]);
    const uint many = countbits(those.x) + countbits(those.y);
    const uint moves = countbits(movers.x) + countbits(movers.y);
    const uint rests = countbits(resters.x) + countbits(resters.y);
    if (say.z > 0.0f)
        keep(Saying + orderOf(those, index) * 4u, float4(say, 0.0f));
    if (face.w > 0.0f)
    {
        const uint i = orderOf(movers, index) * 4u;
        keep(Goes + i, go);
        keep(Facing + i, face);
    }
    if (stays > 0.0f)
        room[Facing + (63u - orderOf(resters, index)) * 4u + 3u] = stays;
    GroupMemoryBarrierWithGroupSync();
    // What this tile and the ones next to it say, that it stays, and the three that the most tiles say
    float backed = 0.0f;
    float whole = 1e-6f;
    float still = 0.0f;
    float going = 0.0f;
    [loop] for (uint t = 0u; t < many; ++t)
    {
        const float3 one = four(Saying + t * 4u).xyz;
        const float far = most(abs(one.xy));
        whole += one.z;
        still += far < 1.0f ? one.z : 0.0f;
        going += far >= 5.0f ? one.z : 0.0f;
        backed += most(abs(one.xy - say.xy)) < 4.5f ? one.z : 0.0f;
    }
    if (say.z == 0.0f)
        backed = 0.0f;
    if (id < Still)
        backing[id] = backed;
    const float4 first = leastOf4(index, float4(-backed, say.xy, most(abs(say.xy)) >= 5.0f ? -backed : 0.0f));
    const float4 second = leastOf4(index, float4(most(abs(say.xy - first.yz)) >= 4.5f ? -backed : 0.0f, say.xy, id == 0 ? -backed : 0.0f));
    const float4 third = leastOf4(index, float4((most(abs(say.xy - first.yz)) >= 4.5f && most(abs(say.xy - second.yz)) >= 4.5f) ? -backed : 0.0f, say.xy, 0.0f));
    // It may turn, as a map that goes with the camera does: then no two tiles go the same way. Each thread tries an angle, the first one
    // none, by what the tiles that move say across their edges. Only where not all go the same way, and enough of them do for the ones that
    // stay to be a rim
    bool turns = false;
    float2 turned = first.yz;
    float agreed = -first.x / whole;
    bool may = moves > 0u && (-first.x < 0.92f * whole || -first.w < 0.92f * going);
    float moved = 1e-6f;
    [branch] if (may)
    {
        float stayed = 0.0f;
        [loop] for (uint i = 0u; i < moves; ++i)
            moved += room[Facing + i * 4u + 3u];
        [loop] for (uint j = 0u; j < rests; ++j)
            stayed += room[Facing + (63u - j) * 4u + 3u];
        may = moved > 0.35f * (moved + stayed);
    }
    [branch] if (may)
    {
        const float angle = Turn * float(id == 0 ? 0 : id <= 32 ? id - 33 : id - 32);
        const float s = sin(angle);
        const float c1 = 1.0f - cos(angle);
        // The first time what all of them say, and then by how far each is off that, more every time
        float2 T = float2(0.0f, 0.0f);
        float all = 0.0f;
        [loop] for (int k = 0; k < 4; ++k)
        {
            const float far = k == 1 ? 12.0f : k == 2 ? 6.0f : 3.0f;
            const float close = k == 0 ? 0.0f : 1.0f / (far * far);
            Said sums;
            sums.m = float3(1e-6f, 0.0f, 1e-6f);
            sums.v = float2(0.0f, 0.0f);
            all = 0.0f;
            [loop] for (uint i = 0u; i < moves; ++i)
            {
                const float4 its = four(Goes + i * 4u);
                const float4 faces = four(Facing + i * 4u);
                const float2 to = its.zw - float2(c1 * its.x - s * its.y, s * its.x + c1 * its.y);
                const float2 off = to - T;
                const float a = dot(faces.xy, off);
                const float c = (a * a + faces.z * (dot(off, off) - a * a)) * close;
                const float w = faces.w / (1.0f + c * c);
                add(sums, faces.xy, faces.z, to, w);
                all += w;
            }
            T = solved(sums);
        }
        const float4 best = leastOf4(index, float4(-all, T, 0.0f));
        if (-best.x > 0.75f * moved && most(abs(best.yz)) < 64.0f)
        {
            turns = true;
            turned = best.yz;
            agreed = -best.x / moved;
        }
    }
    // What this tile and the ones next to it say, that it stays, and what the most say
    float2 tried[Tries];
    float agrees[Tries];
    [unroll] for (int n = 0; n < Still; ++n)
    {
        tried[n] = said[n];
        agrees[n] = backing[n] / whole;
    }
    tried[Still] = float2(0.0f, 0.0f);
    agrees[Still] = still / whole;
    tried[Still + 1] = first.yz;
    agrees[Still + 1] = -first.x / whole;
    tried[Still + 2] = second.x < 0.0f ? second.yz : tried[0];
    agrees[Still + 2] = (second.x < 0.0f ? -second.x : -second.w) / whole;
    tried[Still + 3] = third.x < 0.0f ? third.yz : tried[0];
    agrees[Still + 3] = (third.x < 0.0f ? -third.x : -second.w) / whole;
    tried[Turned] = turned;
    agrees[Turned] = agreed;
    // Over more than the tile. Letters and marks repeat, and of places that are about as good, it's the one that the most tiles say
    {
        float2 looks[2];
        float mines[2];
        [unroll] for (int k = 0; k < 2; ++k)
        {
            const int i = id + 64 * k;
            const int y = i >> 3;
            const int2 q = int2(tile) * 4 + 2 - Wide / 2 + int2((i & 7) * 2 + (y & 1), y);
            looks[k] = float2(q) + 0.5f;
            mines[k] = smallOf(smallB, q);
        }
        float theirs[2 * Tries];
        [unroll] for (int j = 0; j < 2 * Tries; ++j)
            theirs[j] = smallSampled(looks[j & 1] - tried[j >> 1] / 4.0f);
        [unroll] for (int c = 0; c < Tries; ++c)
            InterlockedAdd(wide[c], uint((abs(mines[0] - theirs[2 * c]) + abs(mines[1] - theirs[2 * c + 1])) * 4096.0f));
    }
    GroupMemoryBarrierWithGroupSync();
    int chosen = 0;
    float2 way = float2(0.0f, 0.0f);
    {
        float best = 1e9f;
        [unroll] for (int c = 0; c < Tries; ++c)
        {
            const float cost = (float(wide[c]) / 4096.0f + 0.25f) * (c == Still ? 0.7f - 0.35f * agrees[c] : 1.0f - 0.8f * agrees[c]);
            if (cost < best)
            {
                best = cost;
                chosen = c;
                way = tried[c];
            }
        }
    }
    // By the pixels, up to two farther
    const int2 d = int2(round(way));
    const int2 from = int2(tile) * 16 + 8 - Window / 2;
    const int2 then = from - d - Range;
    {
        int2 at[Once];
        float light[Once];
        const int2 own = int2(id & 7, id >> 3);
        [loop] for (int k = 0; k < Window * Window / 64; k += Once) // by squares of 8 x 8
        {
            [unroll] for (int i = 0; i < Once; ++i)
                at[i] = from + int2((k + i) % (Window / 8), (k + i) / (Window / 8)) * 8 + own;
            lights(shownB, bareB, at, light);
            [unroll] for (int j = 0; j < Once; ++j)
            {
                const int2 place = int2((k + j) % (Window / 8), (k + j) / (Window / 8)) * 8 + own;
                if (k + j < Window * Window / 64)
                    here(place.y * Window + place.x) = light[j];
            }
        }
        [loop] for (int l = id; l < Region * Region; l += 64 * Once)
        {
            [unroll] for (int i = 0; i < Once; ++i)
                at[i] = then + int2((l + 64 * i) % Region, (l + 64 * i) / Region);
            lights(shownA, bareA, at, light);
            [unroll] for (int j = 0; j < Once; ++j)
            {
                if (l + 64 * j < Region * Region)
                    there(l + 64 * j) = light[j];
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (id < Side * Side)
    {
        const int2 o = int2(id % Side, id / Side);
        float sum = 0.01f * float(abs(o.x - Range) + abs(o.y - Range));
        for (int y = 0; y < Window; ++y)
        {
            const int mine = y * Window + (y & 1);
            const int at = (y + o.y) * Region + (y & 1) + o.x;
            [unroll] for (int x = 0; x < Window; x += 2)
                sum += abs(here(mine + x) - there(at + x));
        }
        costs[id] = sum;
    }
    GroupMemoryBarrierWithGroupSync();
    if (id != 0)
        return;
    int least = Side * Range + Range;
    for (int u = 0; u < Side * Side; ++u)
    {
        if (costs[u] < costs[least])
            least = u;
    }
    float all = 0.01f;
    for (int y = 0; y < Window; ++y)
    {
        [unroll] for (int x = 0; x < Window; ++x)
            all += 0.5f * here(y * Window + x);
    }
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
    float same = 0.0f;
    float2 range = float2(1.0f, 0.0f);
    [unroll] for (int i = 0; i < 4; ++i)
    {
        const float2 at = (source + 8.0f * float2(float(i & 1), float(i >> 1)) - 4.0f) / 4.0f;
        const float4 was = smallAround(smallA, at);
        const float4 is = smallAround(smallB, at);
        same += dot(abs(was - is), float4(1.0f, 1.0f, 1.0f, 1.0f));
        range.x = min(range.x, min(min(was.x, was.y), min(was.z, was.w)));
        range.y = max(range.y, max(max(was.x, was.y), max(was.z, was.w)));
    }
    // It changed, or it went farther than that
    const bool copied = chosen != Still && most(abs(float2(d))) > 8.0f && same < 0.12f && range.y - range.x > 0.1f;
    const bool lost = copied || cost > (chosen == Turned ? 0.2f : 0.28f) * all + 1.0f;
    const float2 went = float2(d) - float2(o - Range) - part;
    // Not sure of its own, or not found: as the rest of what turns
    if (turns && !copied && chosen != Still && (lost || (most(sure) < 0.3f && most(abs(went - turned)) > 3.0f)))
        store(tile, float4(turned, 0.0f, 0.0f));
    else
    {
        store(tile, chosen == Still ? float4(0.0f, 0.0f, 0.0f, 0.0f) : lost ? float4(Nowhere, Nowhere, 0.0f, 0.0f) : float4(went, sure));
        // For the tiles that it goes past, farther than SPREAD looks
        const float steps = ceil(most(abs(went)) / 8.0f);
        [branch] if (chosen != Still && !lost && steps > 5.0f)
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
static const int Far = 4;                     // tiles: how far the nearest one may be
static const int Edge = Far + 2;              // and what is read around the group's
static const int Region = 8 + 2 * Edge;
static const int Reads = (Region * Region + 63) / 64;
groupshared float kinds[Region * Region];     // what each has
groupshared float4 ways[Region * Region];     // and how far it went if it moves
groupshared uint sures[Region];               // a bit for each tile of a row, with interface that can tell whether it moves
groupshared uint unsures[Region];             // and that can't

// How far the tile i of the 25 around one says, Nowhere without interface that moves
float2 wayOf(int2 at, int i)
{
    const int q = (at.y + i / 5 - 2) * Region + at.x + i % 5 - 2;
    return (kinds[q] > 0.0f && kinds[q] < 0.9f) ? ways[q].xy : float2(Nowhere, Nowhere);
}

float2 turnedBy(float2 turn, float2 o)
{
    return float2(turn.x * o.x - turn.y * o.y, turn.x * o.y + turn.y * o.x);
}

float interfaceOf(int2 tile, int2 tileDims)
{
    return (any(tile < int2(0, 0)) || any(tile >= tileDims)) ? 0.0f : loadUnorm2(tilesNow, tile, tileDims).y;
}

// Of a row's tiles up to Far away from the one at x, the nearest that is in bits, the first of them, by how far away it is. More than Far if none
int nearestIn(uint bits, int x)
{
    const uint row = bits >> uint(x - Far);
    const uint left = row & ((2u << uint(Far)) - 1u);
    const uint right = (row >> uint(Far + 1)) & ((1u << uint(Far)) - 1u);
    const int least = left != 0u ? Far - int(firstbithigh(left)) : Far + 1;
    const int next = right != 0u ? int(firstbitlow(right)) + 1 : Far + 1;
    return next < least ? next : -least;
}

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint index : SV_GroupIndex)
{
    const int2 tileDims = int2(tilesOf(limit.xy));
    const int2 tile = int2(tid.xy);
    const int2 corner = int2(gid.xy) * 8 - Edge;
    // Without any, nobody reads it (DeltaHudTiles.hlsl)
    if (listsRead.Load(BARE_SWAYING_AT * 4u) == 0u)
        return;
    const int id = int(index);
    if (id < Region)
    {
        sures[id] = 0u;
        unsures[id] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    {
        float haves[Reads];
        float4 founds[Reads];
        [unroll] for (int k = 0; k < Reads; ++k)
        {
            const int2 q = corner + int2((id + 64 * k) % Region, (id + 64 * k) / Region);
            const int2 inside = clamp(q, int2(0, 0), tileDims - 1);
            const float has = loadUnorm2(tilesNow, inside, tileDims).y;
            founds[k] = swayOfTile(before, uint2(inside));
            haves[k] = all(q == inside) ? has : 0.0f;
        }
        [unroll] for (int j = 0; j < Reads; ++j)
        {
            const int i = id + 64 * j;
            if (i < Region * Region)
            {
                const float has = haves[j];
                kinds[i] = has;
                if (has > 0.9f && has < 0.96f)
                    InterlockedOr(unsures[i / Region], 1u << uint(i % Region));
                else if (has > 0.0f)
                    InterlockedOr(sures[i / Region], 1u << uint(i % Region));
                if (has > 0.0f && has < 0.9f)
                    ways[i] = founds[j];
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (any(tile >= tileDims))
        return;
    // The nearest one with interface. One that can't tell whether it moves, by the ones next to it if they can: a bar that jumps far comes in
    // pieces otherwise
    const int2 mine = tile - corner;
    const bool blind = ((unsures[mine.y] >> uint(mine.x)) & 1u) != 0u;
    int least = 1000;
    int2 at = mine;
    [unroll] for (int y = -Far; y <= Far; ++y)
    {
        if (y == 0 && blind && 8 < least)
        {
            least = 8;
            at = mine;
        }
        const int x = nearestIn(sures[mine.y + y], mine.x);
        const int away = x * x + y * y;
        if (abs(x) <= Far && away < least)
        {
            least = away;
            at = mine + int2(x, y);
        }
    }
    [branch] if (least == 1000)
    {
        [unroll] for (int y = -Far; y <= Far; ++y)
        {
            const int x = nearestIn(unsures[mine.y + y], mine.x);
            const int away = x * x + y * y;
            if (abs(x) <= Far && away < least)
            {
                least = away;
                at = mine + int2(x, y);
            }
        }
    }
    const float kind = kinds[at.y * Region + at.x];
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
    [branch] if (kind > 0.0f && kind < 0.9f)
    {
        // A tile can't be sure along an edge, or among marks that repeat, and the ones around may be
        float4 of[25];
        float2 says[25];
        float beside[25];
        [unroll] for (int e = 0; e < 25; ++e)
        {
            const int2 o = int2(e % 5, e / 5) - 2;
            const int q = (at.y + o.y) * Region + at.x + o.x;
            const float has = kinds[q];
            beside[e] = (has > 0.0f && has < 0.9f) ? 1.0f / float(1 + o.x * o.x + o.y * o.y) : 0.0f;
            of[e] = beside[e] > 0.0f ? ways[q] : float4(Nowhere, Nowhere, 0.0f, 0.0f);
            says[e] = of[e].x == Nowhere ? float2(0.0f, 0.0f) : (of[e].zw * of[e].zw + 1e-4f) * beside[e];
        }
        // What hardly moved stays. The parts of one thing go together: if the ones around don't say about the same, it's something else that
        // isn't in the picture without interface, as the brightest of the scene if that is from before it's toned, and that isn't found so.
        // But its own may be the mark next to it, among ones that repeat: then what the most of them say, if they do. Which one that is takes
        // the longest, and isn't needed if all of them together don't say so much more than its own, and that one is good
        float own = 0.0f;
        float every = 0.0f;
        float best = 0.0f;
        int first = 12;
        [unroll] for (int f = 0; f < 25; ++f)
        {
            const float one = says[f].x + says[f].y;
            every += one;
            if (most(abs(of[f].xy - of[12].xy)) < 3.0f)
                own += one;
        }
        const bool asked = every > 3.0f * own;
        v = float2(Nowhere, Nowhere);
        [loop] for (int k = 0; k < 2 && v.x == Nowhere; ++k)
        {
            [branch] if (k == 0 ? asked : !asked)
            {
                [loop] for (int c = 0; c < 25; ++c)
                {
                    const float2 its = wayOf(at, c);
                    if (its.x == Nowhere)
                        continue;
                    float total = 0.0f;
                    [unroll] for (int i = 0; i < 25; ++i)
                    {
                        if (most(abs(of[i].xy - its)) < 3.0f)
                            total += says[i].x + says[i].y;
                    }
                    if (total > best)
                    {
                        best = total;
                        first = c;
                    }
                }
            }
            const float2 one = wayOf(at, (k == 1 || best > 3.0f * own) ? first : 12);
            float2 sum = float2(0.0f, 0.0f);
            float2 whole = float2(0.0f, 0.0f);
            [unroll] for (int i = 0; i < 25; ++i)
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
                [unroll] for (int i = 0; i < 25; ++i)
                {
                    w[i] = most(abs(of[i].xy - mean)) < 6.0f ? min(says[i].x, says[i].y) + 0.1f * max(says[i].x, says[i].y) : 0.0f;
                    centre += w[i] * float4(of[i].xy, float2(int2(i % 5, i / 5) - 2));
                    all += w[i];
                }
                centre /= all;
                [unroll] for (int i = 0; i < 25; ++i)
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
            [unroll] for (int i = 0; i < 25; ++i)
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
