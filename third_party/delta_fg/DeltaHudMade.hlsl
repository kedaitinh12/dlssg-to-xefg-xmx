// SPDX-License-Identifier: GPL-3.0-or-later
// Port of xefg-FakeMichau-tuned-by-Valarck (v17, commit 2de78a5: src/shaders/tuned/TunedHudMade.comp, GPL-3.0) to HLSL cs_6_4.
// D3D12 cs_6_4 -> D12HudMadeRaw.dxil, D12HudMade.dxil, D12HudMadeOlder.dxil (layout: hud_warp).
//
// "Cleaner UI" where the game gives no picture without the interface: one made from what DeltaHudLayer.hlsl learns, for the composition that
// goes by the game's (DeltaHudBare.hlsli with MADE). Three kernels, once per pair of real frames:
// RAW: the real frame as it is, all of it. The two others only go through the tiles that may have interface.
// Without a define: the newer frame. A pixel is a times the scene behind it, plus rgb, so that is what is taken off. Where little or
// nothing of the scene shows through, what was there comes from the older frame's picture, by the motion vectors.
// FIX: the older one's again, by what is known now, and by what the newer one shows: the interface has to be the same in both, or it would
// be seen to come and go.
// The alpha tells whether what is behind a pixel is known. 1: it is, 2/3: it's as it's seen, but there may be interface, 1/3: it isn't, under
// interface that lets it through, 0: nor under one that hides it

cbuffer HudWarpParams : register(b6)
{
    uint4 unused0;
    uint4 source;
    uint4 origin;
    uint4 limit;        // words 12..13 = output width, height
    uint4 splat;
    float4 inverse;
    float4 flowStep;    // .w = t (TIME_RATIO = t/(1-t))
    uint4 flowLast;     // .w = stamp + (prevConsecutive ? 256 : 0)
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

Texture2D<float4> frameA : register(t2);
Texture2D<float4> frameB : register(t3); // RAW: the one to copy, either of them
RWByteAddressBuffer made : register(u21); // the picture, of 10 bits a color and 2 of alpha

#include "DeltaHudLists.hlsli"

uint packedMade(float4 c)
{
    const uint4 whole = uint4(saturate(c) * float4(1023.0f, 1023.0f, 1023.0f, 3.0f) + 0.5f);
    return whole.x | (whole.y << 10u) | (whole.z << 20u) | (whole.w << 30u);
}

float4 unpackedMade(uint c)
{
    return float4(float3(uint3(c, c >> 10u, c >> 20u) & 1023u) * (1.0f / 1023.0f), float(c >> 30u) * (1.0f / 3.0f));
}

uint madeAt(int2 at)
{
    return uint(at.y) * barePitch + uint(at.x) * 4u;
}

#ifdef RAW
[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x < limit.x && tid.y < limit.y)
        made.Store(madeAt(int2(tid.xy)), packedMade(float4(frameB.Load(int3(int2(tid.xy), 0)).xyz, 1.0f)));
}
#else
Texture2D<float2> motion : register(t4);
SamplerState bilinear : register(s0);
RWByteAddressBuffer maskCurr : register(u14); // DeltaHudMask.hlsl's
RWByteAddressBuffer other    : register(u20); // the other frame's picture
#ifdef FIX
RWByteAddressBuffer before   : register(u22); // the layer of the older frame
#endif
RWByteAddressBuffer now      : register(u23); // the layer of the newer frame
RWByteAddressBuffer scenes   : register(u24); // DeltaHudLayer.hlsl's: the mean of what there has been behind
ByteAddressBuffer listsRead  : register(t32);

#define TIME_RATIO (flowStep.w / (1.0f - flowStep.w))
#define MADE_LINEAR(fromVal, toVal, x) saturate(((x) - (fromVal)) * (1.0f / ((toVal) - (fromVal))))
static const float MadeKnown = 1.0f;
static const float MadeSeen = 2.0f / 3.0f;
static const float MadeOver = 1.0f / 3.0f;
static const float MadeHides = 0.0f;
static const float MadeOpaque = -1.0f / 256.0f; // DeltaHudLayer.hlsl's
static const float MadeFree = 0.97f;
static const float MadeLow = 0.35f;   // of the scene that shows through, from which on it's told by what is seen
static const float MadeNone = 0.01f;  // what an interface makes of the scene at the least,
static const float MadeFaint = 0.03f; // and one that the mask hasn't seen
static const uint MadeLoose = 6u;     // of the 16 pixels of a block
static const uint MadeSome = 3u;

float most(float3 v) { return max(max(v.x, v.y), v.z); }
float least(float3 v) { return min(min(v.x, v.y), v.z); }
bool isOver(float4 l) { return l.w >= 0.0f && l.w < MadeFree; }
bool tells(float4 l) { return l.w >= MadeLow && l.w < MadeFree; }

float2 moveAt(float2 p)
{
    const int2 cell = clamp(int2(p * size.zw * cells.xy), int2(0, 0), motionOrigin.zw - 1);
    return motion.Load(int3(motionOrigin.xy + cell, 0)).xy * motionScale.xy * cells.zw * (1.0f + TIME_RATIO);
}

float4 otherAt(int2 at)
{
    return unpackedMade(other.Load(madeAt(clamp(at, int2(0, 0), int2(limit.xy) - 1))));
}

// What the other frame's picture has at a place, by the texels where it's known. w: whether there are enough of them
float4 knownAt(float2 p)
{
    const float2 at = p * size.zw;
    if (any(p <= float2(0.5f, 0.5f)) || any(at >= 1.0f - 0.5f * size.zw))
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    const precise float2 pos = round((p - 0.5f) * 256.0f) * (1.0f / 256.0f);
    const int2 o = int2(floor(pos));
    const float2 f = frac(pos);
    const float4 c00 = otherAt(o);
    const float4 c10 = otherAt(o + int2(1, 0));
    const float4 c01 = otherAt(o + int2(0, 1));
    const float4 c11 = otherAt(o + int2(1, 1));
    const float4 whole = lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
    if (whole.w > 0.99f || whole.w < 0.2f)
        return whole.w < 0.2f ? float4(0.0f, 0.0f, 0.0f, 0.0f) : float4(whole.xyz, 1.0f);
    const float4 w = float4((1.0f - f.x) * (1.0f - f.y), f.x * (1.0f - f.y), (1.0f - f.x) * f.y, f.x * f.y) *
        step(float4(0.9f, 0.9f, 0.9f, 0.9f), float4(c00.w, c10.w, c01.w, c11.w));
    const float sum = w.x + w.y + w.z + w.w;
    if (sum < 0.2f)
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    return float4((w.x * c00.xyz + w.y * c10.xyz + w.z * c01.xyz + w.w * c11.xyz) / sum, 1.0f);
}

// What is behind a pixel by its layer. w: whether it can be so
float4 under(float3 shown, float4 l)
{
    const float3 bare = (shown - l.xyz) / l.w;
    return float4(saturate(bare), max(most(bare) - 1.0f, -least(bare)) < 0.02f / l.w ? 1.0f : 0.0f);
}

// Interface whose scene isn't known: it has to differ from what is seen, for who goes by the picture to take it for that
float4 hides(float3 shown)
{
    return float4(shown.x > 0.5f ? shown.x - 0.02f : shown.x + 0.02f, shown.y > 0.5f ? shown.y - 0.02f : shown.y + 0.02f,
                  shown.z > 0.5f ? shown.z - 0.02f : shown.z + 0.02f, MadeHides);
}

// Of each block of 4 x 4 pixels: the ones where it's known what is behind, and their mean by 1023. And what its translucent interface makes
// of the scenes that there have been behind it, by 4096, and its pixels
groupshared uint sums[64];
groupshared int makes[64];

float3 effect(int2 id, float4 l)
{
    return l.xyz - (1.0f - l.w) * unpackUnorm4x8(scenes.Load(uint(id.y * int(limit.x) + id.x) * 4u)).xyz;
}

void clearBlock(uint i)
{
    if (i < 64u)
    {
        sums[i] = 0u;
        makes[i] = 0;
    }
}

void addEffect(uint block, int2 id, float4 l)
{
    if (!tells(l))
        return;
    const int3 whole = int3(effect(id, l) * 4096.0f);
    InterlockedAdd(makes[block * 4u], whole.x);
    InterlockedAdd(makes[block * 4u + 1u], whole.y);
    InterlockedAdd(makes[block * 4u + 2u], whole.z);
    InterlockedAdd(makes[block * 4u + 3u], 1);
}

// How much of an interface there is by what it makes of them: vectors that are a bit off look like one that lets through less of the scene's
// detail, and a light that goes with the camera like one that adds a bit. Little by little, or there would be an edge that isn't in the scene
float much(uint block, int2 id, float4 l)
{
    if (!tells(l))
        return 1.0f;
    const float around = most(abs(float3(int3(makes[block * 4u], makes[block * 4u + 1u], makes[block * 4u + 2u])))) / (4096.0f * float(makes[block * 4u + 3u]));
    const float masked = sampleUnorm2Bilinear(maskCurr, (float2(id) + 0.5f) * size.zw, int2(limit.xy / 2u)).x;
    const float some = lerp(MadeFaint, MadeNone, MADE_LINEAR(0.05f, 0.3f, masked));
    return max(saturate((around - some) / (2.0f * some)), saturate((most(abs(effect(id, l))) - 0.03f - some) / some));
}

void addKnown(uint block, float4 bare)
{
    if (bare.w < 0.9f)
        return;
    const uint3 whole = uint3(bare.xyz * 1023.0f + 0.5f);
    InterlockedAdd(sums[block * 4u], whole.x);
    InterlockedAdd(sums[block * 4u + 1u], whole.y);
    InterlockedAdd(sums[block * 4u + 2u], whole.z);
    InterlockedAdd(sums[block * 4u + 3u], 1u);
}

// A loose one among others that aren't is a dot of another color, and so is a loose one that isn't among others that are
float4 together(uint block, float4 bare, bool over, float3 shown)
{
    const uint count = sums[block * 4u + 3u];
    if (bare.w > 0.9f && over && count < MadeLoose)
        return hides(shown);
    if (bare.w < 0.5f && count >= MadeSome)
        return float4(float3(uint3(sums[block * 4u], sums[block * 4u + 1u], sums[block * 4u + 2u])) / (1023.0f * float(count)), MadeKnown);
    return bare;
}

#ifdef FIX
[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
    uint2 tile;
    bool hold;
    if (!takeTile(listsRead, limit.xy, TrialTiles, gid.xy, tile, hold) || hold)
        return;
    const int2 id = int2(tile * 16u + ltid.xy);
    clearBlock(gidx);
    GroupMemoryBarrierWithGroupSync();
    const uint block = (ltid.y / 4u) * 4u + ltid.x / 4u;
    const bool outside = id.x >= int(limit.x) || id.y >= int(limit.y);
    const int2 dims = int2(limit.xy);
    const float4 was = loadLayerHalf4(before, id, dims);
    const float4 l = loadLayerHalf4(now, id, dims);
    const float3 shown = frameA.Load(int3(id, 0)).xyz;
    const float3 newer = frameB.Load(int3(id, 0)).xyz;
    float4 bare = outside ? float4(0.0f, 0.0f, 0.0f, 0.0f) : unpackedMade(made.Load(madeAt(id)));
    if (!outside)
        addEffect(block, id, l);
    GroupMemoryBarrierWithGroupSync();
    const float share = outside ? 0.0f : much(block, id, l);
    const bool over = share > 0.0f && (isOver(l) || l.w == MadeOpaque);
    const bool had = isOver(was);
    const bool raw = most(abs(bare.xyz - shown)) < 0.004f;
    if (share == 0.0f)
        bare = float4(shown, MadeKnown);
    else if (!over)
    {
        // The same is seen there in the newer one, and it isn't told from the scene: nor is it here
        if (!raw && most(abs(shown - newer)) < 0.03f && most(abs(otherAt(id).xyz - newer)) < 0.004f)
            bare = float4(shown, MadeSeen);
    }
    else if (bare.w < 0.9f || raw || share < 1.0f || !had || was.w < MadeLow)
    {
        const float4 mine = tells(l) ? under(shown, l) : float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (mine.w > 0.0f)
            bare = float4(lerp(shown, mine.xyz, share), MadeKnown);
        else if (!tells(l))
        {
            // Where it went to in the newer frame
            const float2 p = float2(id) + 0.5f;
            float2 to = p - moveAt(p);
            [unroll] for (int i = 0; i < 3; ++i)
                to = p - moveAt(to);
            const float2 off = to + moveAt(to) - p;
            float4 went = float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (dot(off, off) < 4.0f)
                went = knownAt(to);
            if (went.w > 0.0f)
                bare = went;
            else if (bare.w > 0.4f)
                bare = most(abs(shown - newer)) < 0.04f ? hides(shown) : float4(shown, MadeSeen);
        }
    }
    if (!outside)
        addKnown(block, bare);
    GroupMemoryBarrierWithGroupSync();
    if (!outside)
        made.Store(madeAt(id), packedMade(together(block, bare, share > 0.0f && (over || had), shown)));
}
#else
// Whether something else goes to a place of the older frame too, by the vectors that there are there now: one of the two hides the other
bool sharedPlace(float2 p, float2 q)
{
    float2 to = q - moveAt(q);
    [unroll] for (int i = 0; i < 2; ++i)
        to = q - moveAt(to);
    const float2 off = to + moveAt(to) - q;
    const float2 far = to - p;
    return dot(off, off) < 4.0f && dot(far, far) > 9.0f;
}

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
    uint2 tile;
    bool hold;
    if (!takeTile(listsRead, limit.xy, TrialTiles, gid.xy, tile, hold))
        return;
    const int2 id = int2(tile * 16u + ltid.xy);
    const bool ever = flowLast.w > 255u;
    const bool outside = id.x >= int(limit.x) || id.y >= int(limit.y);
    const float4 last = ever ? otherAt(id) : float4(0.0f, 0.0f, 0.0f, 0.0f);
    // Held too where the scene goes farther than the screen, and nothing tells what is interface: there, all of it has changed
    const float2 middle = moveAt(float2(tile * 16u) + 8.0f);
    [branch] if (hold && dot(middle, middle) <= 4.0f)
    {
        if (!outside)
            made.Store(madeAt(id), packedMade(last)); // nothing has changed there
        return;
    }
    clearBlock(gidx);
    GroupMemoryBarrierWithGroupSync();
    const uint block = (ltid.y / 4u) * 4u + ltid.x / 4u;
    const float2 p = float2(id) + 0.5f;
    const float2 move = moveAt(p);
    const float4 l = loadLayerHalf4(now, id, int2(limit.xy));
    const float3 shown = frameB.Load(int3(id, 0)).xyz;
    const bool moves = dot(move, move) > 4.0f;
    const bool may = isOver(l) || l.w == MadeOpaque;
    float4 came = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 mine = float4(0.0f, 0.0f, 0.0f, 0.0f);
    [branch] if (may && !outside)
    {
        addEffect(block, id, l);
        if (ever && moves)
            came = knownAt(p + move);
        if (came.w > 0.0f && sharedPlace(p, p + move))
            came.w = 0.0f;
        if (tells(l))
            mine = under(shown, l);
    }
    GroupMemoryBarrierWithGroupSync();
    float4 bare = float4(shown, MadeKnown);
    const float share = outside ? 0.0f : much(block, id, l);
    if (share == 0.0f)
    {
    }
    else if (may)
    {
        const float off = most(abs(mine.xyz - came.xyz));
        if (mine.w > 0.0f && came.w > 0.0f)
        {
            if (l.w < 0.9f && off > 0.08f / l.w)
                mine.w = 0.0f;
            else
                mine.xyz = lerp(mine.xyz, came.xyz, (1.0f - l.w) * saturate(2.0f - 20.0f * off));
        }
        if (mine.w > 0.0f)
            bare = float4(lerp(shown, mine.xyz, share), MadeKnown);
        else if (came.w > 0.0f && l.w < MadeLow)
            bare = came;
        else if (!moves && last.w > 0.9f)
            bare = last;
        else if (l.w < MadeLow)
            bare = hides(shown);
        else
            bare = float4(shown, MadeOver);
    }
    // Lost, but what is seen may still be the same interface: the last bits have how many times it told the frames
    else if (l.w < 0.0f && l.w > -MadeLow && (uint(-l.w * 2048.0f + 0.5f) & 7u) > 0u && all(shown > l.xyz - 0.03f) && all(shown < l.xyz - l.w + 0.03f))
        bare = hides(shown);
    else if (l.w < 0.0f || (l.w > MadeFree && l.w < 0.995f && sampleUnorm2Bilinear(maskCurr, p * size.zw, int2(limit.xy / 2u)).x > 0.3f))
        bare.w = MadeSeen;
    if (!outside)
        addKnown(block, bare);
    GroupMemoryBarrierWithGroupSync();
    if (!outside)
        made.Store(madeAt(id), packedMade(together(block, bare, may && share > 0.0f, shown)));
}
#endif // FIX
#endif // RAW
