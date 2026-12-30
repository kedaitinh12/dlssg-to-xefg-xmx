// SPDX-License-Identifier: GPL-3.0-or-later
// "Cleaner UI" where the game gives a picture without its interface, of xefg-FakeMichau-tuned-by-Valarck (v13, commit 424b3f3: in
// src/shaders/tuned, TunedHudApart.glsl, TunedHudSway.glsl and what TunedHudLists.glsl has after the lists, GPL-3.0), in HLSL and with its
// images in buffers.
//
// XeFG's descriptors have nothing of those pictures, and only one heap of descriptors can be bound. So they are here as copies of the game's
// textures, row by row.
//
// Includer must declare limit (.xy: the size of the output), barePitch and bareFormat, define BARE_LISTS, the buffer of lists that it reads
// from, and include DeltaHudLists.hlsli before.
#ifndef DELTA_HUD_APART_HLSLI
#define DELTA_HUD_APART_HLSLI

// Whether a pixel of the shown picture isn't as in the one without interface, and so has some. Not for what only the rounding makes differ,
// nor for the blackest, since the screen's black may be put in after that picture is taken
bool apart(float3 shown, float3 bare)
{
    const float black = 0.012f;
    const float3 differs = abs(max(shown, black) - max(bare, black));
    return max(max(differs.x, differs.y), differs.z) > 0.004f;
}

// Whether both shown pictures may have the same interface, where only one of them isn't as the scene behind it: what it lets through of the
// scene can be any part, and where the scene is of its color it can't be told, as a dark panel over what is black
bool sameOver(float3 shown, float3 behind, float3 shownOlder, float3 behindOlder)
{
    const float3 changes = behind - behindOlder;
    const float k = saturate((0.0004f + dot(shown - shownOlder, changes)) / (0.0004f + dot(changes, changes)));
    const float3 off = abs(shown - shownOlder - k * changes);
    return max(max(off.x, off.y), off.z) < 0.03f;
}

// bareFormat. 0: RGBA8, 1: BGRA8, 2: RGB10A2. barePitch: the bytes of a row
float3 bareColor(uint v)
{
    if (bareFormat == 2u)
        return float3(uint3(v, v >> 10u, v >> 20u) & 1023u) * (1.0f / 1023.0f);
    const float3 c = float3(uint3(v, v >> 8u, v >> 16u) & 255u) * (1.0f / 255.0f);
    return bareFormat == 1u ? c.zyx : c;
}

float3 bareAt(RWByteAddressBuffer picture, int2 at)
{
    const uint2 q = uint2(clamp(at, int2(0, 0), int2(limit.xy) - 1));
    return bareColor(picture.Load(q.y * barePitch + q.x * 4u));
}

// The pictures that DeltaHudMade.hlsl makes have two bits more, of how much is known of what is behind the interface
float4 bareAt4(RWByteAddressBuffer picture, int2 at)
{
    const uint2 q = uint2(clamp(at, int2(0, 0), int2(limit.xy) - 1));
    const uint v = picture.Load(q.y * barePitch + q.x * 4u);
    return float4(bareColor(v), float(v >> 30u) * (1.0f / 3.0f));
}

// As a sampler does it, which has 8 bits for how far it is between two pixels: what the shown picture gives comes from one, and nothing but
// the interface may differ
float3 bareSampled(RWByteAddressBuffer picture, float2 uv)
{
    const precise float2 pos = round((uv * float2(limit.xy) - 0.5f) * 256.0f) * (1.0f / 256.0f);
    const int2 p = int2(floor(pos));
    const float2 f = frac(pos);
    const float3 top = lerp(bareAt(picture, p), bareAt(picture, p + int2(1, 0)), f.x);
    const float3 bottom = lerp(bareAt(picture, p + int2(0, 1)), bareAt(picture, p + int2(1, 1)), f.x);
    return lerp(top, bottom, f.y);
}

float4 bareSampled4(RWByteAddressBuffer picture, float2 uv)
{
    const precise float2 pos = round((uv * float2(limit.xy) - 0.5f) * 256.0f) * (1.0f / 256.0f);
    const int2 p = int2(floor(pos));
    const float2 f = frac(pos);
    const float4 top = lerp(bareAt4(picture, p), bareAt4(picture, p + int2(1, 0)), f.x);
    const float4 bottom = lerp(bareAt4(picture, p + int2(0, 1)), bareAt4(picture, p + int2(1, 1)), f.x);
    return lerp(top, bottom, f.y);
}

// How far the interface of each tile of 16 x 16 pixels went from the older real frame to the newer one, in pixels, by where it is in the
// newer one (DeltaHudSway.hlsl). The tiles without interface that are near one with it have that one's. Nowhere, for the others, and where
// it isn't found in the older frame
static const float Nowhere = 1000.0f;

float4 swayOfTile(RWByteAddressBuffer sways, uint2 tile)
{
    return unpackHalf4x16(sways.Load2((tile.y * tilesOf(limit.xy).x + tile.x) * 8u));
}

float2 swayAt(RWByteAddressBuffer sways, float2 at)
{
    return swayOfTile(sways, uint2(clamp(int2(floor(at / 16.0f)), int2(0, 0), int2(tilesOf(limit.xy)) - 1))).xy;
}

bool goes(float2 d)
{
    return d.x != Nowhere && dot(d, d) > 0.0f;
}

// The same between the tiles, for what turns or grows: of the four around, those that go about as the pixel's own
float2 swayBetween(RWByteAddressBuffer sways, float2 at)
{
    const float2 own = swayAt(sways, at);
    if (!goes(own))
        return own;
    const float2 p = at / 16.0f - 0.5f;
    const float2 o = floor(p);
    const float2 f = p - o;
    float3 sum = float3(own, 1.0f) * 1e-3f;
    [unroll] for (int i = 0; i < 4; ++i)
    {
        const float2 q = float2(float(i & 1), float(i >> 1));
        const float2 d = swayAt(sways, (o + q + 0.5f) * 16.0f);
        const float2 w = lerp(1.0f - f, f, q);
        const float2 off = abs(d - own);
        if (goes(d) && max(off.x, off.y) < 5.0f)
            sum += float3(d, 1.0f) * (w.x * w.y);
    }
    return sum.xy / sum.z;
}

// For each 4 x 4 pixels, how many are interface, and its light: 8 bits, four in a row of a tile
int2 smallDims()
{
    return int2((limit.xy + 3u) / 4u);
}

float smallNearest(RWByteAddressBuffer small, int2 at)
{
    const uint2 q = uint2(clamp(at, int2(0, 0), smallDims() - 1));
    return float((small.Load((q.y * tilesOf(limit.xy).x + q.x / 4u) * 4u) >> ((q.x & 3u) * 8u)) & 255u) * (1.0f / 255.0f);
}

// None beyond the picture
float smallAt(RWByteAddressBuffer small, int2 at)
{
    if (any(at < int2(0, 0)) || any(at >= smallDims()))
        return 0.0f;
    return smallNearest(small, at);
}

// What DeltaHudBare.hlsl counts, after the lists: the tiles that change and differ, the pairs, the tiles that change, the ones that
// DeltaHudTiles.hlsl finds to go with the scene, and the first and third of them for the last two pairs, which take turns. And the tiles
// whose interface moves, for the last two pairs too, since ever the ones that are as the frame before in the picture, and as the one after,
// and whether the older frame's picture was of no use in the pair before, where it was the newer one's. After that whose turn it is, bare.x
// for who doesn't have it, and what is for each tile: the pictures without interface as a color, its mean, the two of the pair by turns and
// what there would be in between of them (DeltaHudTiles.hlsl), and last how much of the scene shows through, three uints, twice
//
// bare.x: which of the two pairs this one is, 0 or 2. bare.y: 1 if DeltaHudSway.hlsl goes after DeltaHudBare.hlsl, for which TrialTiles are,
// 2 for the first generated frame of the pair, where DeltaHudTiles.hlsl counts what goes with the scene, and 4 if the picture is known to be of
// use (OpticalD3d12Policy::HudBareWatch)
#define BARE_COUNTS_AT tileAt(limit.xy, HudListsAll + 1u, 2u * tilesOf(limit.xy).x)
#define BARE_PAIR_AT (BARE_COUNTS_AT + 4u + bare.x)
#define BARE_SWAYING_AT (BARE_COUNTS_AT + 8u + bare.x / 2u)
#define BARE_WAS_OFF_AT (BARE_COUNTS_AT + 12u)
#define BARE_TURN_AT (BARE_COUNTS_AT + 13u)

// Most of what moved in a pair is as in its picture, by its two counts
bool bareFits(uint pairAt)
{
    const uint2 differs = BARE_LISTS.Load2(pairAt * 4u); // and of how many
    return differs.x * 10u <= differs.y * 6u;
}

void addCount(RWByteAddressBuffer lists, uint at, uint value)
{
    uint before = 0u;
    lists.InterlockedAdd(at * 4u, value, before);
}

uint halves(float2 v)
{
    return f32tof16(v.x) | (f32tof16(v.y) << 16u);
}

float2 ofHalves(uint v)
{
    return float2(f16tof32(v & 0xFFFFu), f16tof32(v >> 16u));
}

uint tileOf(int2 tile)
{
    const int2 all = int2(tilesOf(limit.xy));
    tile = clamp(tile, int2(0, 0), all - 1);
    return uint(tile.y * all.x + tile.x);
}

uint tilesInAll()
{
    const uint2 all = tilesOf(limit.xy);
    return all.x * all.y;
}

// which. 0 and 1: the pair's two pictures by turns, 2: in between of them
uint meanAt(uint which, int2 tile)
{
    return BARE_TURN_AT + 1u + which * tilesInAll() + tileOf(tile);
}

uint packMean(float3 color)
{
    const uint3 c = uint3(saturate(color) * 1023.0f + 0.5f);
    return c.x | (c.y << 10u) | (c.z << 20u);
}

float3 meanOf(uint which, int2 tile)
{
    const uint mean = BARE_LISTS.Load(meanAt(which, tile) * 4u);
    return float3(uint3(mean, mean >> 10u, mean >> 20u) & 1023u) * (1.0f / 1023.0f);
}

// The picture blurred as much as a tile is wide, at a place in pixels
float3 blurredOf(uint which, float2 at)
{
    const float2 p = at / 16.0f - 0.5f;
    const int2 tile = int2(floor(p));
    const float2 f = p - floor(p);
    return lerp(lerp(meanOf(which, tile), meanOf(which, tile + int2(1, 0)), f.x),
                lerp(meanOf(which, tile + int2(0, 1)), meanOf(which, tile + int2(1, 1)), f.x), f.y);
}

// How much of what changes in the scene shows through the interface of a tile, for the two pairs by turns (DeltaHudBare.hlsl). Of its detail:
// how much changes, and how much of that does so in the shown picture. And of the rest, with how much changes in the shown picture.
// pairs: in how many of them it did
struct Through
{
    float2 detail;
    float3 coarse;
    float pairs;
};

uint throughAt(uint which, int2 tile)
{
    return BARE_TURN_AT + 1u + (3u + 3u * which) * tilesInAll() + 3u * tileOf(tile);
}

uint3 packThrough(Through t)
{
    return uint3(halves(t.detail), halves(t.coarse.xy), halves(float2(t.coarse.z, t.pairs)));
}

Through throughOf(uint which, int2 tile)
{
    const uint3 v = BARE_LISTS.Load3(throughAt(which, tile) * 4u);
    Through t;
    t.detail = ofHalves(v.x);
    const float2 last = ofHalves(v.z);
    t.coarse = float3(ofHalves(v.y), last.x);
    t.pairs = last.y;
    return t;
}

// What the game draws in both pictures and stays where it is while the scene moves, as the lines of a scope: neither tells it from the scene
// (v23, 1a10d1a: TunedHudLists.glsl). How sure it is in each of the 16 squares of 4 x 4 pixels of a tile, two bits for each, and at 3 it is
// (DeltaHudDrawn.hlsl). After the squares of DeltaHudLists.hlsli's provenAt
uint drawnAt(int2 tile)
{
    const uint2 squares = (tilesOf(limit.xy) + 3u) / 4u;
    return provenAnyAt(limit.xy) + 1u + squares.x * squares.y + tileOf(tile);
}

// In how many tiles it was, for the last two pairs by turns, after all of those. In a few it's by chance, and nothing goes by it. While one of
// them is counted there's the other's, and what goes by them takes the most
uint drawnCountAt(uint which)
{
    const uint2 squares = (tilesOf(limit.xy) + 3u) / 4u;
    return provenAnyAt(limit.xy) + 1u + squares.x * squares.y + tilesInAll() + which;
}

// And of those tiles, over a scene that moves, how many there were and how many still had something that stays, by the same turns: once it's
// gone from the screen, most of them have nothing (v24, 7a4ac1f). Then how much speaks for each of the squares, four bits for each, two uints
// for each tile
uint drawnSeenAt(uint which)
{
    return drawnCountAt(2u) + which;
}

uint drawnStaysAt(uint which)
{
    return drawnCountAt(4u) + which;
}

uint drawnProofAt(int2 tile)
{
    return drawnCountAt(6u) + 2u * tileOf(tile);
}

// And of a tile that has some, how opaque what stays is in each pixel, as it changes that much less than what is around: eight bits for each,
// 64 uints for each tile, and before them in how many pairs it was looked at
uint pairsAt(int2 tile)
{
    return drawnCountAt(6u) + 2u * tilesInAll() + 65u * tileOf(tile);
}

uint pixelsAt(int2 pixel)
{
    return pairsAt(pixel >> 4) + 1u + uint((pixel.y & 15) * 4 + ((pixel.x >> 2) & 3));
}

// After those, a uint for each row of 16 pixels of each tile, by which the compositions go: in both halves the ones that have some, in the
// upper one alone the ones next to them, as their rim is too faint to be known, and in the lower one alone what isn't known yet
// (DeltaHudDrawn.hlsl)
uint rowsAt(int2 pixel)
{
    return drawnCountAt(6u) + 67u * tilesInAll() + 16u * tileOf(pixel >> 4) + uint(pixel.y & 15);
}

// Then in how many tiles without any there was some to be seen, of the few that are looked at by turns: by the same turns. And at 2 how
// many pairs ago all of the tiles were looked at because of that, up to 255 (v24, a98f93a)
uint drawnNewAt(uint which)
{
    return drawnCountAt(6u) + 83u * tilesInAll() + which;
}

// And how many of the drawnCountAt ones have a line that is there without a doubt, by the same turns
uint drawnClearAt(uint which)
{
    return drawnNewAt(3u) + which;
}

uint pixelOf(int2 pixel)
{
    return (BARE_LISTS.Load(pixelsAt(pixel) * 4u) >> (uint(pixel.x & 3) * 8u)) & 255u;
}

bool manyDrawn()
{
    const uint2 counts = BARE_LISTS.Load2(drawnCountAt(0u) * 4u);
    return max(counts.x, counts.y) * 300u >= tilesInAll();
}

// Any of them at 3
bool isDrawn(uint squares)
{
    return (squares & (squares >> 1u) & 0x55555555u) != 0u;
}

// Whether any square has some from one place to another, in pixels: it's sure there, or almost, next to a sure one of its tile
bool drawnIn(float2 from, float2 to)
{
    const int2 end = int2(limit.xy) - 1;
    const int2 lo = clamp(int2(floor(from)), int2(0, 0), end) >> 2;
    const int2 hi = clamp(int2(floor(to)), int2(0, 0), end) >> 2;
    [loop] for (int y = lo.y >> 2; y <= (hi.y >> 2); ++y)
    {
        [loop] for (int x = lo.x >> 2; x <= (hi.x >> 2); ++x)
        {
            const uint2 a = uint2(max(lo - int2(x, y) * 4, int2(0, 0)));
            const uint2 b = uint2(3 - min(hi - int2(x, y) * 4, int2(3, 3)));
            const uint squares = BARE_LISTS.Load(drawnAt(int2(x, y)) * 4u);
            const uint row = (0xAAu >> (b.x * 2u)) & (0xAAu << (a.x * 2u)); // of each square, the bit of 2 and of 3
            if ((squares & (row * 0x01010101u) & (0xFFFFFFFFu >> (b.y * 8u)) & (0xFFFFFFFFu << (a.y * 8u))) != 0u && isDrawn(squares))
                return true;
        }
    }
    return false;
}

// In the tiles' picture, for one with some of it and without interface
static const float HudDrawn = 0.3f;
// And without anything in the part of it that was looked at
static const float HudUnlooked = 0.02f;

#endif // DELTA_HUD_APART_HLSLI
