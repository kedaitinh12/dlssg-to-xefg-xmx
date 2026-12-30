// SPDX-License-Identifier: GPL-3.0-or-later
// Port of xefg-FakeMichau-tuned-by-Valarck (v25, build 127: src/shaders/tuned/TunedHudDrawn.comp, GPL-3.0) to HLSL cs_6_4.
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
RWByteAddressBuffer bareA : register(u22);  // the pictures without interface
RWByteAddressBuffer bareB : register(u23);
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
// Of each square of 4 x 4 pixels, how many stay, how many go with the scene and how many could tell, five bits for each, and then how many go
// well with the scene's motion, how many neither do nor stay, and how many stay for sure
groupshared uint has[16];
groupshared uint over;                      // the squares with some that the game says
groupshared uint kept;                      // and the ones where that is in both pictures, as below
groupshared uint votes;                     // how many pixels are so, and from bit 16 on how many only the game says
groupshared float4 lights[64];              // of a thread's pixels that stay, in one frame and in the other, and how many, and of all of them
groupshared float4 ranges[64];              // and how much redder than blue they are, as light alone doesn't tell a red mark from a blue thing
groupshared float2 tints[64];
groupshared uint looks[Rows];
groupshared float4 stills[64];              // how much each pixel changes in its place,
groupshared float4 clears[64];              // and how much it isn't what the scene's motion says
groupshared uint sum;                       // of the first, where there's none
groupshared uint count;
groupshared uint covers[20];                // of each row of pixels, from two above the tile to two below, and as many to each side, which ones
                                            // have some
groupshared uint nothing[8];                // of the tile's own, two rows in each, the ones that nothing is known of yet
groupshared uint moving;                    // by speedOf, in the tile and around it
groupshared uint clearOnes;                 // of the tile's own, how many have some, and from bit 10 and 20 on how many of those without a doubt, by
                                            // Plain and by Firm
static const float Still = 0.25f;           // how much of what the scene's motion would change may change in what stays. More in the lines of a
                                            // scope, as it shows through them
static const uint Learnt = 2u;              // pairs that a tile's pixels are looked at before they tell its squares
static const uint HasRows = 256u;           // with a tile's pairs: it has something for the compositions
static const uint Covers = 153u;            // of 255, half of which is none: from the first on a pixel has some, if one of the four that are
static const uint Sure = 172u;              // looked at together is past the other
static const uint Plain = 185u;
static const uint Firm = 218u;
static const uint EdgeOne = 512u;           // with a tile's pairs, from here on, up to 7, how lately it was seen to have a sharp edge,
static const uint SomeOne = 4096u;          // then a fourth of how many of its pixels have some, seven bits,
static const uint ClearOne = 524288u;       // and of how many without a doubt, seven and six

#define LINEAR(from, to, x) saturate(((x) - (from)) * (1.0f / ((to) - (from))))

float most(float3 v)
{
    return max(max(v.x, v.y), v.z);
}

float2 halvesOf(uint v)
{
    return float2(f16tof32(v & 0xFFFFu), f16tof32(v >> 16u));
}

uint listed(uint at)
{
    return lists.Load(at * 4u);
}

// The ones of a tile's squares that are sure or almost, a bit for each
uint squares16(uint have)
{
    have = (have >> 1u) & 0x55555555u;
    have = (have | (have >> 1u)) & 0x33333333u;
    have = (have | (have >> 2u)) & 0x0F0F0F0Fu;
    have = (have | (have >> 4u)) & 0x00FF00FFu;
    return (have | (have >> 8u)) & 0xFFFFu;
}

// A lot of new ones at once is a scope that opens: all the tiles are looked at in the next pair, not only the ones by turns, and their pixels too,
// so that they are known one pair before. In the three after that it takes less to be sure, if there were enough of them. How long ago that
// was, in pairs
uint allAgo()
{
    return listed(drawnNewAt(2u)); // DeltaHudBare.hlsl counts it
}

bool quickly(uint ago)
{
    return ago - 1u < 3u;
}

// Where what is in a pixel was in the frame before, from there
float2 motionAt(float2 pixel)
{
    const int2 cell = clamp(int2(pixel * size.zw * cells.xy), int2(0, 0), motionOrigin.zw - 1) + 1;
    const uint at = uint(cell.y) * mapStride + uint(cell.x);
    const uint near = map0.Load(at * 4u);
    const uint2 more = map1.Load2(at * 8u);
    return (near == Hole ? asfloat(more) : halvesOf(near == Border ? more.x : near)) * cells.zw * (1.0f + flowStep.w);
}

// 1 without any motion, 2 with some for sure
uint speedOf(float2 motion)
{
    const float far = dot(motion, motion);
    return far > Far * Far ? 2u : far < 0.16f * Far * Far ? 1u : 0u;
}

void find(int2 tile, uint2 local, uint index)
{
    const uint turn = bare.x / 2u;
    const uint ago = allAgo();
    const bool quick = quickly(ago);
    const int2 end = int2(tilesOf(limit.xy)) - 1;
    const bool scope = listed(drawnCountAt(1u - turn)) * 300u >= tilesInAll(); // as manyDrawn, by the pair before
    const uint had = listed(drawnAt(tile));
    const bool opens = ago == 0u && had == 0u;
    const bool each = opens || had != 0u; // each of its pixels is looked at
    const uint hadPairs = listed(pairsAt(tile)) & (opens ? HasRows : 0xFFFFFFFFu);
    lights[index] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    ranges[index] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    tints[index] = float2(0.0f, 0.0f);
    stills[index] = float4(-1.0f, -1.0f, -1.0f, -1.0f);
    clears[index] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (index < 16u)
        has[index] = 0u;
    if (index < 20u)
        covers[index] = 0u;
    if (index < 8u)
        nothing[index] = 0u;
    if (index == 0u)
    {
        over = 0u;
        kept = 0u;
        votes = 0u;
        moving = 0u;
        clearOnes = 0u;
        sum = 0u;
        count = 0u;
    }
    // Its pixels start from nothing. By an atomic, as other threads add to them. Its pairs do too, but in the list only at the end and if there's
    // some here, as the tiles around read them
    [branch] if (opens)
    {
        uint unused = 0u;
        lists.InterlockedExchange((pairsAt(tile) + 1u + index) * 4u, 0u, unused);
    }
    AllMemoryBarrierWithGroupSync();
    const uint2 q = uint2(tile) * 16u + local * 2u;
    const float2 middle = float2(q) + 1.0f;
    const float2 whence = motionAt(middle);
    uint speeds = speedOf(whence);
    [branch] if (index < 16u)
    {
        const int i = int(index);
        const int2 beside = i < 10 ? int2(i % 5 * 16 - 24, i < 5 ? -24 : 40) : int2(i < 13 ? -24 : 40, (i - 10) % 3 * 16 - 8);
        speeds |= speedOf(motionAt(float2(tile * 16 + beside)));
    }
    if (speeds != 0u)
        InterlockedOr(moving, speeds);
    const float2 from = middle + whence;
    const uint square = (local.y >> 1u) * 4u + (local.x >> 1u);
    [branch] if (dot(whence, whence) > Far * Far && all(from > 1.0f) && all(from < float2(limit.xy) - 1.0f) && all(q < limit.xy - 1u))
    {
        uint stays = 0u;
        uint sures = 0u;
        uint gone = 0u;
        uint fits = 0u;
        uint misses = 0u;
        const float most_ = scope ? 2.0f * Still : Still;
        // The game says that it's interface, unless its picture without that has something that stays there too: it's the same, only that a mod
        // or a last effect changes its color in the shown one
        float3 nows[4];
        float3 bares[4];
        uint said = 0u;
        uint both = 0u;
        {
            [unroll] for (uint i = 0u; i < 4u; ++i)
            {
                const int2 p = int2(q + uint2(i & 1u, i >> 1u));
                nows[i] = shownB.Load(int3(p, 0)).xyz;
                bares[i] = bareAt(bareB, p);
                if (apart(nows[i], bares[i]))
                    said |= 1u << i;
            }
        }
        [branch] if ((scope || ago == 0u || quick) && said != 0u)
        {
            [unroll] for (uint i = 0u; i < 4u; ++i)
            {
                const int2 p = int2(q + uint2(i & 1u, i >> 1u));
                const float changed = most(abs(bares[i] - bareSampled(bareA, (float2(p) + 0.5f + whence) * size.zw)));
                if (changed > max(0.06f, 1.25f * most(abs(nows[i] - bares[i]))) && most(abs(bares[i] - bareAt(bareA, p))) < most_ * changed)
                    both |= 1u << i;
            }
            both &= said;
            said &= ~both;
        }
        float4 light = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float2 tint = float2(0.0f, 0.0f);
        float4 rest = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 changes = float4(-1.0f, -1.0f, -1.0f, -1.0f);
        float4 differs = float4(0.0f, 0.0f, 0.0f, 0.0f);
        [unroll] for (uint i = 0u; i < 4u; ++i)
        {
            const uint2 p = q + uint2(i & 1u, i >> 1u);
            const float3 now = nows[i];
            const float3 was = shownA.Load(int3(p, 0)).xyz;
            const float3 scene = shownA.SampleLevel(bilinear, (float2(p) + 0.5f + whence) * size.zw, 0.0f).xyz;
            const float still = most(abs(now - was));
            const float moved = most(abs(now - scene));
            if (((said >> i) & 1u) == 0u) // else the game says that it's interface
            {
                const float4 of = float4(dot(now, float3(0.25f, 0.5f, 0.25f)), dot(was, float3(0.25f, 0.5f, 0.25f)), now.x - now.z, was.x - was.z);
                bool stay = moved > 0.06f && still < most_ * moved;
                // What goes along with the motion, as a rail, looks the same without being still: past what a thing in front covered it would
                // be found
                float along = 0.0f;
                [branch] if (each || stay)
                    along = most(abs(now - shownB.SampleLevel(bilinear, (float2(p) + 0.5f - whence) * size.zw, 0.0f).xyz));
                if (each)
                {
                    changes[i] = still;
                    differs[i] = min(moved, along);
                }
                if (stay)
                {
                    stay = still < most_ * along && along > 0.04f;
                    if (stay && still < Still * min(moved, along))
                        ++sures;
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
                    if (still > 0.06f)
                    {
                        if (moved < 0.35f * still)
                            ++fits;
                        else if (moved > 0.06f)
                            ++misses;
                    }
                }
            }
        }
        lights[index] = light;
        ranges[index] = rest;
        tints[index] = tint;
        stills[index] = changes;
        clears[index] = differs;
        if (said != 0u)
            InterlockedOr(over, 1u << square);
        if (both != 0u)
            InterlockedOr(kept, 1u << square);
        if ((both | said) != 0u)
            InterlockedAdd(votes, countbits(both) | (countbits(said) << 16u));
        if (each && said != 15u && ((had >> (2u * square)) & 3u) != 3u) // without the pixels that the game says are interface
        {
            InterlockedAdd(sum, uint(dot(max(changes, 0.0f), float4(255.0f, 255.0f, 255.0f, 255.0f))));
            InterlockedAdd(count, 4u - countbits(said));
        }
        InterlockedAdd(has[square], stays | (gone << 5u) | ((said != 0u ? 0u : 1u) << 10u) | (fits << 15u) | (misses << 20u) | (sures << 25u));
    }
    GroupMemoryBarrierWithGroupSync();

    // How much less than the scene around each pixel changes, or than what would be there
    [branch] if (each)
    {
        const float around = float(sum) / (255.0f * float(max(count, 1u)));
        const float rate = 1.0f / float(min((hadPairs & 255u) + 1u, 32u));
        const float low = ((had >> (square * 2u)) & 2u) != 0u ? 1.0f : 0.9f; // where no line was found, one has to be clearer
        const float4 mine = stills[index];
        const float4 clear = clears[index];
        uint some = 0u;
        uint none = 0u;
        uint top = 0u;
        uint plain = 0u;
        [unroll] for (uint i = 0u; i < 4u; ++i)
        {
            const float all_ = max(around, 0.5f * clear[i]);
            const int2 p = int2(q + uint2(i & 1u, i >> 1u));
            const uint at = pixelsAt(p);
            const uint shift = uint(p.x & 3) * 8u;
            const uint own = opens ? 0u : (listed(at) >> shift) & 255u;
            uint now = own;
            [branch] if (mine[i] >= 0.0f && all_ >= 0.06f && max(mine[i], clear[i]) >= 0.5f * all_) // else it says nothing, as a plain part of the scene
            {
                const float fresh = low - 0.5f * min(mine[i] / all_, 2.0f);
                const float next = own == 0u ? fresh : lerp(float(own) / 255.0f, fresh, rate);
                const float dither = frac(dot(float2(p) + float(flowLast.w % 255u) * float2(47.0f, 17.0f) * 0.695f, float2(0.06711056f, 0.00583715f)) * 52.9829189f);
                now = clamp(uint(saturate(next) * 255.0f + dither), 1u, 255u);
                addCount(lists, at, (now - own) << shift);
            }
            if (now > Covers)
                some |= 1u << i;
            else if (now == 0u)
                none |= 1u << uint((p.x & 15) + (p.y & 1) * 16);
            top = max(top, now);
            plain += now >= Firm ? 0x100401u : now >= Plain ? 0x401u : now > Covers ? 1u : 0u;
        }
        const uint2 to = local * 2u;
        [branch] if (top > Sure)
        {
            InterlockedOr(covers[to.y + 2u], (some & 3u) << (to.x + 2u));
            InterlockedOr(covers[to.y + 3u], (some >> 2u) << (to.x + 2u));
        }
        if (plain != 0u)
            InterlockedAdd(clearOnes, plain);
        if (none != 0u)
            InterlockedOr(nothing[local.y], none);
    }
    // What the compositions go by: of a tile whose pixels are known, and of any that is next to one with a lot of it, whose lines may have their
    // rim here
    const bool known = isDrawn(had) && (hadPairs & 255u) >= (ago < 5u ? 1u : Learnt);
    const bool rows = known || scope;
    [branch] if (rows && index < 44u)
    {
        const int i = int(index);
        const int2 to = i < 32 ? int2(i < 16 ? -1 : 1, i & 15) : int2(i % 3 - 1, i < 38 ? i / 3 - 12 : i / 3 + 4);
        const int2 p = tile * 16 + to * int2(16, 1);
        if (all(p >= int2(0, 0)) && all(p < (end + 1) * 16))
        {
            const uint row = listed(rowsAt(p));
            const uint have = row & (row >> 16u);
            InterlockedOr(covers[to.y + 2], to.x < 0 ? have >> 14u : to.x == 0 ? have << 2u : (have << 18u) & 0xC0000u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    [branch] if (rows && index < 16u)
    {
        const uint y = index;
        const uint own = known ? 0xFFFFFu : 0xC0003u;
        const uint r[5] = { covers[y] & (y < 2u ? 0xFFFFFu : own), covers[y + 1u] & (y < 1u ? 0xFFFFFu : own), covers[y + 2u] & own,
                            covers[y + 3u] & (y > 14u ? 0xFFFFFu : own), covers[y + 4u] & (y > 13u ? 0xFFFFFu : own) };
        // Without the ones that have less than two next to them, which are there by chance
        uint three[3];
        [unroll] for (uint k = 0u; k < 3u; ++k)
        {
            const uint a = r[k];
            const uint b = r[k + 1u];
            const uint c = r[k + 2u];
            uint once = b << 1u;
            uint two = once & (b >> 1u);
            once |= b >> 1u;
            two |= once & a;
            once |= a;
            two |= once & (a << 1u);
            once |= a << 1u;
            two |= once & (a >> 1u);
            once |= a >> 1u;
            two |= once & c;
            once |= c;
            two |= once & (c << 1u);
            once |= c << 1u;
            two |= once & (c >> 1u);
            three[k] = b & two;
        }
        const uint by = three[0] | three[1] | three[2];
        const uint far = by | (r[0] & r[1]) | (r[4] & r[3]);
        const uint beside = ((by | (by << 1u) | (by >> 1u) | (by << 2u) | (by >> 2u) | far | (far << 1u) | (far >> 1u)) >> 2u) & 0xFFFFu;
        const uint unknown = known ? (nothing[y >> 1u] >> ((y & 1u) * 16u)) & 0xFFFFu : 0u;
        lists.Store((rowsAt(tile * 16) + y) * 4u, ((beside & ~unknown) << 16u) | ((three[1] >> 2u) & 0xFFFFu) | unknown);
    }
    AllMemoryBarrierWithGroupSync(); // one thread may write the rows again
    if (index != 0u)
        return;

    // Its squares with a piece of a line, by all the pairs that its pixels have been looked at: a thin one over grass is seen in few of them
    uint lined = 0u;
    [branch] if (each && scope && (hadPairs & 255u) >= Learnt)
    {
        [unroll] for (uint i = 0u; i < 16u; ++i)
        {
            const uint k = (i >> 2u) * 4u + 2u;
            const uint at = (i & 3u) * 4u + 2u;
            const uint n = countbits((covers[k] >> at) & 15u) + countbits((covers[k + 1u] >> at) & 15u) + countbits((covers[k + 2u] >> at) & 15u) +
                countbits((covers[k + 3u] >> at) & 15u);
            if (n >= 3u)
                lined |= 1u << i;
        }
    }
    uint around = 0u; // what the tiles around have
    uint any_ = 0u;   // and how many of them, with this one, have some
    bool beside = false; // whether there's any around, or here, that is sure
    uint next = 0u;
    {
        [unroll] for (int i = 0; i < 9; ++i)
        {
            const uint have = listed(drawnAt(tile + int2(i % 3, i / 3) - 1));
            around |= have;
            any_ += (have & 0xAAAAAAAAu) != 0u ? 1u : 0u;
            if (isDrawn(have))
            {
                beside = true;
                // The squares of this tile that are next to them, but for the ones across a corner of it
                uint s = squares16(have);
                s |= ((s & 0x7777u) << 1u) | ((s & 0xEEEEu) >> 1u);
                next |= i == 4 ? s | (s << 4u) | (s >> 4u) : i == 3 ? (s & 0x8888u) >> 3u : i == 5 ? (s & 0x1111u) << 3u : i == 1 ? s >> 12u :
                    i == 7 ? s << 12u : 0u;
            }
        }
    }
    uint seenAny = 0u; // of the squares of which any pixel was looked at
    uint fits = 0u;
    uint misses = 0u;
    {
        [unroll] for (uint i = 0u; i < 16u; ++i)
        {
            seenAny |= (has[i] >> 10u) & 31u;
            fits += (has[i] >> 15u) & 31u;
            misses += (has[i] >> 20u) & 31u;
        }
    }
    const bool told = fits >= misses; // where the scene doesn't go as the motion says, as in leaves or smoke, anything may look so by chance
    // Next to interface that the game does tell, it's the faintest of it, as a shadow, which differs too little
    // Of what differs, a third has to be in both, as its rim may not be: under an icon some of the scene may look as if it stayed, by chance
    const uint inBoth = votes & 0xFFFFu;
    const uint keeps = inBoth * 3u >= inBoth + (votes >> 16u) ? kept : 0u;
    const uint wideKeeps = keeps | ((keeps & 0x7777u) << 1u) | ((keeps & 0xEEEEu) >> 1u);
    const uint says = (over | (kept ^ keeps)) & ~(wideKeeps | (wideKeeps << 4u) | (wideKeeps >> 4u)); // nor is it the rim of what is in both
    const uint rim = says | ((says & 0x7777u) << 1u) | ((says & 0xEEEEu) >> 1u);
    const uint beyond = rim | (rim << 4u) | (rim >> 4u);
    // Each pair speaks for it or against it, and it's sure once three more do. With a lot of it already it's the lines of a scope, and less is
    // asked of each: over grass or leaves a thin one is only seen in one pair of every few, as what shows through it and next to it changes
    // too, but hardly ever where there's none. Until most of them have nothing: then it's gone, and is forgotten at once
    const uint seen = listed(drawnSeenAt(1u - turn));
    const bool gone = scope && listed(drawnStaysAt(1u - turn)) * 10u < seen * 7u;
    const uint whole = 15u;
    const uint proofAt = drawnProofAt(tile);
    uint proof[2] = { 0u, 0u };
    if (had != 0u) // it's never written before there's some
    {
        proof[0] = listed(proofAt);
        proof[1] = listed(proofAt + 1u);
    }
    uint sure = 0u;
    uint there = 0u;
    uint found = 0u;
    // A wide soft rim that stays, as the dark one around binoculars, is no mark: XeFG makes it right, and a mark would cut it in pieces. It's all
    // alike in each square, and goes from one light to another through the tile, or it's black. So may the inside of an icon be, but next to its
    // edge
    float ofSquare[16];
    float4 sides = float4(0.0f, 0.0f, 0.0f, 0.0f);
    {
        [unroll] for (uint i = 0u; i < 16u; ++i)
        {
            const uint k = ((i >> 2u) * 8u + (i & 3u)) * 2u;
            ofSquare[i] = (lights[k].x + lights[k + 1u].x + lights[k + 8u].x + lights[k + 9u].x + ranges[k].x + ranges[k + 1u].x + ranges[k + 8u].x +
                ranges[k + 9u].x) / 16.0f;
            sides += ofSquare[i] / 8.0f * float4((i & 2u) == 0u ? 1.0f : 0.0f, (i & 2u) != 0u ? 1.0f : 0.0f, (i & 8u) == 0u ? 1.0f : 0.0f,
                                                 (i & 8u) != 0u ? 1.0f : 0.0f);
        }
    }
    const bool ramp = max(abs(sides.x - sides.y), abs(sides.z - sides.w)) > 0.0025f;
    uint soft = 0u;
    uint edges = 0u;
    // It isn't of the color of what is next to it, in either frame, or has more than one: what a thing that moves left behind is all alike
    {
        [loop] for (uint i = 0u; i < 16u; ++i)
        {
            const uint n = has[i] & 31u;
            if (((beyond >> i) & 1u) == 0u && n >= 2u && (told || (has[i] >> 25u) >= 2u))
            {
                const uint k = ((i >> 2u) * 8u + (i & 3u)) * 2u;
                const float4 stay = (lights[k] + lights[k + 1u] + lights[k + 8u] + lights[k + 9u]) / float(n);
                const float4 off = float4(stay.xy, (tints[k] + tints[k + 1u] + tints[k + 8u] + tints[k + 9u]) / float(n))
                    - (ranges[k] + ranges[k + 1u] + ranges[k + 8u] + ranges[k + 9u]) / max(16.0f - float(n), 1.0f);
                const bool differs = n < 15u && ((off.x * off.y > 0.0f && min(abs(off.x), abs(off.y)) > 0.05f) ||
                    (off.z * off.w > 0.0f && min(abs(off.z), abs(off.w)) > 0.2f));
                const float varies = stay.w - stay.x * stay.x;
                if (differs || varies > 0.002f)
                    edges |= 1u << i;
                else if (varies < 0.0005f && (ramp || ofSquare[i] < 0.05f))
                    soft |= 1u << i;
                // Or it's the inside of a plain one, as a label: it's found from its rim on
                if (differs || varies > 0.002f || (n == 16u && (told ? beside : (around & 0xAAAAAAAAu) != 0u)))
                    found |= 1u << i;
            }
        }
    }
    const bool edge = countbits(edges) >= 2u;
    [branch] if (soft != 0u)
    {
        bool near = edge; // whether any that is sure around, or here, has a sharp edge
        [unroll] for (int i = 0; i < 9; ++i)
        {
            const int2 p = tile + int2(i % 3, i / 3) - 1;
            near = near || (((listed(pairsAt(p)) / EdgeOne) & 7u) != 0u && isDrawn(listed(drawnAt(p))));
        }
        if (near)
            soft = 0u;
        found &= ~soft;
    }
    // Where the motion isn't right, each pair without it says as much as one with it. One alone is by chance, and a line goes on in the next tiles
    const bool lot = countbits(found) >= ((around & 0xAAAAAAAAu) != 0u ? 1u : scope ? 2u : 3u);
    if (had == 0u && lot && told && found != 0u)
        addCount(lists, drawnNewAt(turn), 1u);
    const bool strong = ago == 0u && edge && lot; // it's sure at once
    const uint cap = told ? whole : (any_ >= 2u || scope) ? 12u : 9u;
    {
        [loop] for (uint i = 0u; i < 16u; ++i)
        {
            const uint n = (((beyond | soft) >> i) & 1u) == 0u ? has[i] & 31u : 0u;
            const uint goes_ = (has[i] >> 5u) & 31u;
            const uint looked = (has[i] >> 10u) & 31u;
            const uint shift = 4u * (i & 7u);
            const bool here = (((found | (lined & ~soft)) >> i) & 1u) != 0u;
            uint speaks = ((i < 8u ? proof[0] : proof[1]) >> shift) & 15u;
            if (((had >> (2u * i)) & 2u) != 0u && isDrawn(had) && (n > 0u || goes_ >= 4u))
                there |= n > 0u ? 3u : 1u;
            const bool goesOn = scope && !gone && ((next >> i) & 1u) != 0u;
            if (!told)
            {
                if (here && (lot || speaks >= 6u))
                    speaks = max(speaks, min(speaks + 4u, cap));
                else if (!here && n + goes_ >= 4u)
                    speaks -= min(speaks, 4u);
            }
            else if (here)
                speaks = min(speaks + (strong ? 10u : ago < 4u ? 6u : 4u), whole);
            else if (n > 0u && !gone)
            {
                if (speaks > 0u || goesOn)
                    speaks = min(speaks + (scope ? 2u : 1u) + (goesOn ? 1u : 0u), whole);
            }
            else if (looked >= 4u)
                speaks -= min(speaks, gone ? 4u : scope ? 1u : 4u);
            const uint cleared = ~(15u << shift);
            if (i < 8u)
                proof[0] = (proof[0] & cleared) | (speaks << shift);
            else
                proof[1] = (proof[1] & cleared) | (speaks << shift);
            sure |= (speaks >= 10u ? 3u : speaks >= 6u ? 2u : min(speaks, 1u)) << (2u * i);
        }
    }
    // What the scene shows through, as the ring of a see-through sight, is no mark either: only some of it would look so, in torn pieces. Of its
    // pixels and of those around it, most have to stay as if nothing showed through them
    // Next to a thing that stays by the game's motion too, while the rest moves, as whoever is played, its own rim looks like a thin line
    const bool aside = moving == 3u;
    [branch] if (sure != 0u)
    {
        uint all_ = (clearOnes & 1023u) / 4u;
        uint clearAll = ((clearOnes >> 10u) & 1023u) / 4u;
        uint firm = (clearOnes >> 20u) / 4u;
        uint sharp = ((hadPairs / EdgeOne) & 7u) + (edge ? 2u : 0u); // how lately there was a sharp edge, here or around
        [unroll] for (int i = 0; i < 9; ++i)
        {
            if (i != 4)
            {
                const uint n = listed(pairsAt(tile + int2(i % 3, i / 3) - 1));
                all_ += (n / SomeOne) & 127u;
                clearAll += (n / ClearOne) & 127u;
                firm += n >> 26u;
                sharp = max(sharp, (n / EdgeOne) & 7u);
            }
        }
        // The rims of a thin line are most of it, but not of a wide one, as an icon: that has some that hardly change at all, by which it's told,
        // and more so while little is known of it
        const float wide = aside ? 1.0f : LINEAR(40.0f, 64.0f, float(all_));
        const float slack = isDrawn(had) ? -0.04f : 0.0f;
        const float least = (hadPairs & 255u) < 10u ? 0.36f : 0.22f + 0.14f * LINEAR(110.0f, 160.0f, float(all_));
        const float ofAll = 1.0f / float(max(all_, 1u));
        const float thin = float(clearAll) * ofAll;
        const float past = float(firm) * ofAll - least;
        const bool may = all_ >= 3u && (wide < 0.5f || sharp > 4u); // a wide one without any sharp edge is a soft rim, whatever is seen through it
        const bool without = may && lerp(thin - 0.45f, past, wide) >= slack; // a doubt
        if (isDrawn(sure))
        {
            if (without)
                addCount(lists, drawnClearAt(turn), 1u);
        }
        // Once there are many without a doubt, as a scope's, or one opens, fainter ones are its too. Before that they may be the scene's
        const bool many = quick || listed(drawnClearAt(1u - turn)) * 300u >= tilesInAll();
        if (!without && !(many && may && lerp(thin - 0.15f, past, wide) >= slack))
            sure -= sure & (sure >> 1u) & 0x55555555u;
        if (isDrawn(sure))
            addCount(lists, drawnCountAt(turn), 1u); // a tile that isn't looked at has none
    }
    // Where there's none after all, what its pixels are is of no use, and would only speak against the tiles around
    const bool none = opens && sure == 0u;
    uint pairs = none ? listed(pairsAt(tile)) : hadPairs;
    if (none)
        clearOnes = 0u;
    [branch] if (had == 0u && sure != 0u && !opens) // it's kept while it isn't sure for a few pairs
    {
        [loop] for (uint i = 0u; i < 65u; ++i)
            lists.Store((pairsAt(tile) + i) * 4u, 0u);
        pairs &= HasRows;
    }
    else if (each && !none && seenAny != 0u)
        pairs = min((pairs & 255u) + 1u, 255u) | (pairs & ~255u);
    // It goes little by little where there's none anymore
    const uint held = (pairs / EdgeOne) & 7u;
    pairs = (pairs & 511u) | ((clearOnes & 1023u) / 4u * SomeOne) | (((clearOnes >> 10u) & 1023u) / 4u * ClearOne) | (min((clearOnes >> 20u) / 4u, 63u) << 26u) |
        ((edge ? min(held + 2u, 7u) : there != 0u ? held - min(held, 1u) : held) * EdgeOne);
    // Until its pixels are known, the squares with some, and once there's none anymore, nothing
    const bool young = isDrawn(sure) && !known;
    [branch] if (young || (!rows && (pairs & HasRows) != 0u))
    {
        [loop] for (uint i = 0u; i < 4u; ++i)
        {
            const uint four = young ? sure >> (i * 8u + 1u) : 0u;
            const uint row = ((four & 1u) | ((four & 4u) << 2u) | ((four & 16u) << 4u) | ((four & 64u) << 6u)) * 15u;
            lists.Store4((rowsAt(tile * 16) + i * 4u) * 4u, uint4(row, row, row, row));
        }
    }
    lists.Store(pairsAt(tile) * 4u, (young || rows) ? pairs | HasRows : pairs & ~HasRows);
    lists.Store2(proofAt * 4u, uint2(proof[0], proof[1]));
    if (there != 0u)
    {
        addCount(lists, drawnSeenAt(turn), 1u);
        if (there == 3u)
            addCount(lists, drawnStaysAt(turn), 1u);
    }
    lists.Store(drawnAt(tile) * 4u, sure);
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
        const uint turn = bare.x / 2u;
        bool some = allAgo() == 0u || (flowLast.w + uint(tile.x) * 3u + uint(tile.y) * 5u) % Turns == 0u;
        [unroll] for (int i = 0; i < 9; ++i)
            some = some || lists.Load(drawnAt(tile + int2(i % 3, i / 3) - 1) * 4u) != 0u;
        some = some && tile.y <= last.y;
        // What was looked at for long goes on with half as many pairs, unless it may be gone from the screen
        [branch] if (some && isDrawn(listed(drawnAt(tile))) && (listed(pairsAt(tile)) & 255u) >= 16u && ((flowLast.w + uint(tile.x + tile.y)) & 1u) != 0u &&
            listed(drawnStaysAt(1u - turn)) * 10u >= listed(drawnSeenAt(1u - turn)) * 7u)
        {
            some = false;
            addCount(lists, drawnCountAt(turn), 1u);
            const uint n = listed(pairsAt(tile));
            const uint inAll = (n / SomeOne) & 127u;
            if (inAll != 0u && ((n / ClearOne) & 127u) * 20u >= inAll * 9u)
                addCount(lists, drawnClearAt(turn), 1u);
        }
        looks[index] = some ? 1u : 0u;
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
