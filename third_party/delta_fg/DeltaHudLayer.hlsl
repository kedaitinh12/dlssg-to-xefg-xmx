// SPDX-License-Identifier: GPL-3.0-or-later
// Port of Valarck82/Delta-FG Build 80 (kernels/DeltaHudLayer.comp, GPL-3.0) to HLSL cs_6_4.
// Dispatched indirectly from TrialTiles (list 3) via root SRV t32.
// Bounds-checked buffer writes (root UAVs do not clip out-of-bounds writes at non-multiple-of-16 resolutions like 1080p).
// D3D12 cs_6_4 -> D12HudLayer.dxil (layout: hud_warp).
//
// The interface apart from the scene, for the newer real frame of a pair. A pixel is a times the scene behind it, plus rgb. The mask only
// tells where the interface is. That's enough for an opaque one, but a thin or translucent one keeps the scene of a real frame in it, and
// leaves its copy where the generated frame reads through it. The scene behind is known: the motion vectors tell where the other frame
// shows it clean.
//
// So each pair of frames gives a pixel one more scene and what is seen with it, and a and rgb are the line through all of them: a least
// squares that goes on pair after pair, with the mean of the scenes and how much they vary. From the first one alone, as much of the scene
// as there can be: with less, the generated frame would keep more of a real frame's than there is. A pixel that isn't told by what was
// known of it is lost, by another interface or by vectors that are wrong, and isn't used until it's told again.
//
// A tile of 16 x 16 pixels, a group of the compositions, with enough pixels told, or a few of a small mark, is made by
// DeltaCompositionQuads.hlsl with LAYER.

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
    uint4 pad0[3];
    uint mapStride;
    uint mapRows;
    uint tilesX;
    uint tilesY;
};

Texture2D<float4> frameA : register(t2);
Texture2D<float4> frameB : register(t3);
Texture2D<float2> motion : register(t4);
SamplerState bilinear : register(s0);

RWByteAddressBuffer maskCurr  : register(u14);
RWByteAddressBuffer wideCurr  : register(u19);
RWByteAddressBuffer waysPrev  : register(u20);
RWByteAddressBuffer waysCurr  : register(u21); // x: whether the tile is used, above 0.5, y: above 0 if the layer has something in it
RWByteAddressBuffer layerPrev : register(u22);
RWByteAddressBuffer layerCurr : register(u23);
// Of the scenes that there have been behind each pixel, the mean, and the logarithm of their variance in the last byte. Only this one's
RWByteAddressBuffer scenes    : register(u24);
ByteAddressBuffer   listsRead : register(t32);

#define TIME_RATIO (flowStep.w / (1.0f - flowStep.w))
#include "DeltaHudLists.hlsli"

// Pixels told apart for a tile to be used, and for it to go on being: with a single number it comes and goes from pair to pair
static const uint LayerEnough = 128u;
static const uint LayerStays  = 64u;
// The same for the ones that hide the scene, for a tile that isn't by a large interface: an aiming mark has only those
static const uint LayerFew     = 12u;
static const uint LayerFewStay = 6u;
static const uint LayerLarge   = 3u; // tiles with LayerEnough around it
// How many of those is one that has told as many frames as there can be: a dot in the middle of the screen is where two tiles meet, or four,
// and leaves eight pixels in each, or only four
static const uint LayerTold    = 3u;
// Next to such a mark there's only the scene, and a light that goes with the camera makes it look like interface: it differs from what the
// vectors say, but as much as a bit farther, out of the region, or as where the mask knows that it's a light. In a tile with so many
// pixels of those, that differ by more than LayerLit
static const int LayerOutside = 8;
static const float LayerLit   = 0.012f;
static const float LayerAlike = 0.025f; // and by how much not from each other
// Interface that moves, as a map that scrolls: pixels of it that have another color than what was known. So many of those that had told
// LayerSure frames, or any where it moved in the last pair, in the tile or next to it. One of a mark that was wrong at the start isn't that
static const uint LayerBroken = 4u;
static const uint LayerSure   = 4u;
// Of the layer's a. Under 0, but for LayerOpaque, it's what is known of a pixel that isn't to be used
static const float LayerUnknown = 0.98828125f;     // may have interface. 1 is known not to, DeltaHud.hlsli
static const float LayerOpaque  = -1.0f / 256.0f;  // taken for it without knowing: the compositions go by the mask
static const float LayerFree    = 0.97f;           // over it, just the scene
static const float LayerGlow    = 0.95f;           // the most of the scene in a pixel that isn't
// How many times the pixel has told the frames goes in the last bits of its a: it's less than what is seen
static const uint LayerMost = 7u; // at most
static const uint LayerUsed = 3u; // from which on it's used
static const uint LayerLess = 3u; // what it loses when it's lost
static const float LayerSlowest = 0.125f; // the least that a new scene counts, for an interface that changes
static const float2 LayerLight = float2(0.5f, 2.5f) * HudLight; // as it's read between texels
static const float LayerNoise   = 2.5e-4f; // variance of the scenes that doesn't tell anything

groupshared uint gSome;       // whether any pixel is near any interface
groupshared uint gGood;       // pixels told apart, and those that hide the scene also in the high half
groupshared uint gPieces[16]; // of each 4 x 4: 1 for each pixel that is told apart, and 32 for each that is lost
groupshared int gOutside[4];  // how those pixels differ from the vectors' scene, by 4096, and how many there are
groupshared uint gBroken;     // those whose interface isn't what it was, and in the high half the ones that had told LayerSure
groupshared uint gLarge;      // tiles around with LayerEnough
groupshared uint gMoving;     // and where it moved

// By a tile's x in waysCurr, what it's written as below
bool layerMoved(float was) { return abs(abs(was - 0.885f) - 0.085f) < 0.02f; }

float layerPacked(float a, uint times)
{
    return (floor(a * 256.0f + 0.5f) * 8.0f + float(times)) / 2048.0f;
}

float layerMost(float3 v) { return max(max(v.x, v.y), v.z); }
float layerLeast(float3 v) { return min(min(v.x, v.y), v.z); }

bool layerInside(float2 p)
{
    return all(p > float2(0.5f, 0.5f)) && all(p * size.zw < float2(1.0f, 1.0f) - 0.5f * size.zw);
}

// The scene of a frame there, without the interface, and how well it can be told
float4 layerScene(Texture2D<float4> image, float2 texel, float2 p)
{
    if (!layerInside(p))
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 over = sampleLayerHalf4Bilinear(layerPrev, p * size.zw, int2(limit.xy));
    // Not where there is interface that isn't known yet
    if (over.w > LayerFree && sampleUnorm2Bilinear(maskCurr, p * size.zw, int2(limit.xy / 2u)).x > 0.3f)
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    return float4(saturate((image.SampleLevel(bilinear, p * texel, 0.0f).xyz - over.xyz) / max(over.w, 0.5f)),
                  smoothstep(0.8f, 0.97f, over.w));
}

// From a pixel of the newer frame to where the older one has the same, in pixels
float2 layerMoveAt(float2 p)
{
    const int2 cell = clamp(int2(p * size.zw * cells.xy), int2(0, 0), motionOrigin.zw - 1);
    return motion.Load(int3(motionOrigin.xy + cell, 0)).xy * motionScale.xy * cells.zw * (1.0f + TIME_RATIO);
}

// The scene behind a pixel in one of the two frames, by where the other one shows it, and in w how well it can be told. shown: that frame's
// pixel, a or b, and newest: whether it's b
float4 layerBehind(float2 p, float3 a, float3 b, out float3 shown, out bool newest)
{
    shown = b;
    newest = true;
    const float2 move = layerMoveAt(p);
    const float far = dot(move, move);
    if (far <= 4.0f)
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 newer = layerScene(frameA, inverse.xy, p + move);
    if (newer.w >= 0.5f)
        return newer;
    // Where the newer frame has what is behind it in the older one: the vectors of that place, not of this one, have to lead here
    float2 to = p - move;
    for (int i = 0; i < 3; ++i)
        to = p - layerMoveAt(to);
    const float2 off = to + layerMoveAt(to) - p;
    if (dot(off, off) >= 4.0f * max(far * 1.0e-4f, 1.0f))
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    shown = a;
    newest = false;
    return layerScene(frameB, inverse.zw, to);
}

// The most of the scene that there can be in a pixel
float layerBound(float3 seen, float3 behind)
{
    const float slack = 0.01f;
    return saturate(layerLeast(min((seen + slack) / (behind + 0.001f), (1.0f - seen + slack) / (1.001f - behind))));
}

// As the mask alone takes it
float4 layerAsMasked(float3 seen, float masked)
{
    const float isHud = smoothstep(0.05f, 0.4f, masked);
    return float4(seen * isHud, isHud > 0.98f ? LayerOpaque : layerPacked(min(1.0f - isHud, LayerUnknown), 0u));
}

// The layer of a pixel. near: whether there's any interface around; sure: how near; lit: whether it's a light by the mask; differs: from
// the scene behind it, by the vectors, or LayerUnseen; broke: for gBroken, if it hid most of the scene and has another color now
static const float LayerUnseen = 9.0f;
float4 layerTold(int2 id, float2 p, out bool near, out bool lit, out float sure, out float3 differs, out uint broke)
{
    lit = false;
    differs = float3(LayerUnseen, LayerUnseen, LayerUnseen);
    broke = 0u;
    const float2 region = sampleUnorm2Bilinear(wideCurr, p * size.zw, int2((limit.xy + 3u) / 4u));
    sure = region.x;
    const float2 found = sampleUnorm2Bilinear(maskCurr, p * size.zw, int2(limit.xy / 2u));
    const float masked = found.x;
    near = max(region.x, region.y) >= 0.02f;
    if (!near)
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    if (flowLast.w <= 255u)
        return float4(0.0f, 0.0f, 0.0f, LayerUnknown);

    // What was known
    const float3 a = frameA.Load(int3(id, 0)).xyz;
    const float3 b = frameB.Load(int3(id, 0)).xyz;
    const float4 was = loadLayerHalf4(layerPrev, id, int2(limit.xy));
    const uint bits = uint(abs(was.w) * 2048.0f + 0.5f);
    uint times = bits & LayerMost;
    float k = float(bits >> 3u) / 256.0f;
    if (times > 0u && k < 0.3f && layerMost(abs(b - was.xyz)) > k + 0.04f) // whatever the scene is
        broke = (times >= LayerSure) ? 65537u : 1u;
    float3 adds = was.xyz;
    bool lost = false;

    float3 shown;
    bool newest;
    const float4 behind = layerBehind(p, a, b, shown, newest);
    if (behind.w >= 0.5f && newest)
        differs = shown - behind.xyz;
    // A light by the mask: just the scene, if it isn't a pixel that is already told
    lit = masked < 0.05f && found.y > LayerLight.x && found.y < LayerLight.y && !(was.w > 0.0f && was.w < LayerFree);
    if (lit)
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    if (behind.w >= 0.5f)
    {
        const uint place = uint(id.y * int(limit.x) + id.x) * 4u;
        const float3 error = shown - k * behind.xyz - adds;
        if (times > 0u && layerMost(abs(error)) > 0.03f + 0.05f * k)
        {
            lost = true;
            times = (k < 0.05f) ? 0u : (times - min(times, LayerLess));
        }
        float3 mean;
        float varied;
        if (times == 0u)
        {
            // There's little to be wrong about in one that is nearly all scene
            k = layerBound(shown, behind.xyz);
            adds = shown - k * behind.xyz;
            mean = behind.xyz;
            varied = 0.0f;
            times = (k > 0.9f) ? 5u : 1u;
        }
        else
        {
            const uint had = scenes.Load(place);
            mean = unpackUnorm4x8(had).xyz;
            varied = ((had >> 24u) > 0u) ? exp2(float(had >> 24u) / 12.0f - 20.0f) : 0.0f;
            if (!lost)
            {
                const float gain = max(1.0f / float(times + 1u), LayerSlowest);
                const float3 change = behind.xyz - mean;
                varied = (1.0f - gain) * (varied + gain * dot(change, change));
                const float3 middle = k * mean + adds + gain * (shown - k * mean - adds);
                k = saturate(k + gain * (1.0f - gain) * dot(change, error) / (varied + LayerNoise));
                mean += gain * change;
                adds = middle - k * mean;
                times = min(times + 1u, LayerMost);
            }
        }
        // Not told yet, but it isn't the scene, and next to it there's interface that hides it, of the same color: a piece of the same letter
        [branch] if (times < LayerUsed + 1u && layerMost(abs(shown - behind.xyz)) > 0.1f && layerMost(abs(a - b)) < 0.04f)
        {
            for (int i = 0; i < 8; ++i)
            {
                const int2 beside = int2((i & 1) * (1 - (i & 2)), (1 - (i & 1)) * (1 - (i & 2)));
                const float4 next = loadLayerHalf4(layerPrev, id + ((i < 4) ? 1 : 2) * beside, int2(limit.xy));
                if (next.w >= 0.0f && next.w <= 0.2f && (uint(next.w * 2048.0f + 0.5f) & LayerMost) >= LayerUsed &&
                    layerMost(abs(shown - next.w * behind.xyz - next.xyz)) <= 0.02f)
                {
                    k = floor(next.w * 256.0f) / 256.0f;
                    adds = shown - k * behind.xyz;
                    times = LayerUsed;
                    lost = false;
                    mean = behind.xyz;
                    varied = 0.0f;
                    break;
                }
            }
        }
        const float3 glow = adds + (k - LayerGlow) * mean;
        adds = clamp(adds, float3(0.0f, 0.0f, 0.0f), float3(1.0f - k, 1.0f - k, 1.0f - k));
        scenes.Store(place, (packUnorm4x8(float4(mean, 0.0f)) & 0xFFFFFFu) |
            (uint(clamp((log2(varied + 1.0e-7f) + 20.0f) * 12.0f, 0.0f, 255.0f) + 0.5f) << 24u));
        // None, if what is seen is the scene. But not a glow, which adds more than it hides
        if (layerMost(abs((1.0f - k) * mean - adds)) < 0.005f && (1.0f - k) * (1.0f - k) * varied < 1.0e-4f)
        {
            k = 1.0f;
            adds = float3(0.0f, 0.0f, 0.0f);
        }
        else if (k >= LayerGlow)
        {
            k = LayerGlow;
            const float most = 1.0f - LayerGlow;
            adds = clamp(glow, float3(0.0f, 0.0f, 0.0f), float3(most, most, most));
        }
    }
    // The older frame may have told it, and the newer one not have it anymore
    if (k < 0.2f && (any(b < adds - 0.04f) || any(b > adds + k + 0.04f)))
    {
        lost = true;
        times = min(times, 1u);
    }
    // Interface that isn't told apart: as the mask alone takes it
    if (times == 0u)
        return (sure > 0.7f || masked > 0.05f) ? layerAsMasked(b, masked) : float4(0.0f, 0.0f, 0.0f, LayerUnknown);
    // From 1 up, a half doesn't have the last one of those bits
    if (k > LayerFree)
        return float4(0.0f, 0.0f, 0.0f, layerPacked(1.0f, min(times + 1u, 6u) & 6u));
    if (sure < 0.4f)
        return float4(0.0f, 0.0f, 0.0f, LayerUnknown);
    return float4(adds, (times >= LayerUsed && !lost) ? layerPacked(k, times) : -layerPacked(k, times));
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
    const bool inBounds = (id.x < int(limit.x) && id.y < int(limit.y));
    const uint place = uint(id.y * int(limit.x) + id.x) * 8u;
    const uint2 tileDims = tilesOf(limit.xy);
    const uint tilePlace = (tile.y * tileDims.x + tile.x) * 4u;
    const bool inTiles = tile.x < tileDims.x && tile.y < tileDims.y;
    if (hold)
    {
        // As it was, in the other buffer too. Once it's in both, there's nothing to do
        const float2 was = inTiles ? unpackUnorm2x8(waysPrev.Load(tilePlace)) : float2(0.0f, 0.0f);
        if (inBounds && was.y > 0.95f)
            layerCurr.Store2(place, layerPrev.Load2(place));
        if (gidx == 0u && inTiles)
            waysCurr.Store(tilePlace, packUnorm2x8(float2(was.x, min(was.y, 0.9f))));
        return;
    }

    // Without a pair before, all of both buffers has to be written: they have what was in them the last time
    const bool known = flowLast.w > 255u;
    if (gidx == 0u)
    {
        gSome = 0u;
        gGood = 0u;
        gBroken = 0u;
        uint count = 0u;
        uint moves = 0u;
        if (known)
        {
            [unroll] for (int i = 0; i < 9; ++i)
            {
                const float had = loadUnorm2(waysPrev, int2(tile) + int2(i % 3, i / 3) - 1, int2(tileDims)).x;
                count += (i != 4 && had > 0.9f) ? 1u : 0u;
                moves += layerMoved(had) ? 1u : 0u;
            }
        }
        gLarge = count;
        gMoving = moves;
    }
    if (gidx < 4u)
        gOutside[gidx] = 0;
    if (gidx < 16u)
        gPieces[gidx] = 0u;
    GroupMemoryBarrierWithGroupSync();

    const uint piece = (ltid.y / 4u) * 4u + ltid.x / 4u;
    const bool few = gLarge < LayerLarge; // no large interface around
    float4 next = float4(0.0f, 0.0f, 0.0f, 1.0f);
    float3 differs = float3(LayerUnseen, LayerUnseen, LayerUnseen);
    bool apart = false;
    uint before = 0u;
    if (inBounds)
    {
        bool near, lit;
        float sure;
        uint broke;
        next = layerTold(id, float2(id) + 0.5f, near, lit, sure, differs, broke);
        if (near)
            InterlockedOr(gSome, 1u, before);
        if (broke > 0u)
            InterlockedAdd(gBroken, broke, before);
        [branch] if (few && (lit || sure < 0.4f) && differs.x != LayerUnseen)
        {
            const int3 whole = int3(differs * 4096.0f);
            int had = 0;
            InterlockedAdd(gOutside[0], whole.x, had);
            InterlockedAdd(gOutside[1], whole.y, had);
            InterlockedAdd(gOutside[2], whole.z, had);
            InterlockedAdd(gOutside[3], 1, had);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const float3 outside = float3(float(gOutside[0]), float(gOutside[1]), float(gOutside[2]));
    const float ofThem = 4096.0f * float(gOutside[3]);
    if (inBounds)
    {
        [branch] if (few && next.w < 1.0f && gOutside[3] >= LayerOutside)
        {
            const float3 usual = outside / ofThem;
            if (layerMost(abs(usual)) > LayerLit && layerMost(abs(differs - usual)) < LayerAlike)
                next = float4(0.0f, 0.0f, 0.0f, 1.0f);
        }
        apart = next.w >= 0.0f && next.w < LayerFree;
        if (apart)
        {
            const bool told = (uint(next.w * 2048.0f + 0.5f) & LayerMost) == LayerMost;
            InterlockedAdd(gGood, 1u + (next.w >= 0.5f ? 0u : told ? LayerTold << 16u : 65536u), before);
            InterlockedAdd(gPieces[piece], 1u, before);
        }
        else if (next.w < 0.0f && next.w != LayerOpaque)
            InterlockedAdd(gPieces[piece], 32u, before);
    }
    GroupMemoryBarrierWithGroupSync();

    const float last = known ? loadUnorm2(waysPrev, int2(tile), int2(tileDims)).y : 1.0f;
    if (gidx == 0u && inTiles)
    {
        // What the tiles were in the last pair: 1 with LayerEnough, and less with a few, for these not to count as a large interface
        const float was = known ? loadUnorm2(waysPrev, int2(tile), int2(tileDims)).x : 0.0f;
        const bool enough = (gGood & 0xFFFFu) >= ((was > 0.9f) ? LayerStays : LayerEnough);
        const bool mark = few && (gGood >> 16u) >= ((was > 0.5f) ? LayerFewStay : LayerFew);
        // Other values for DeltaHudTiles.hlsl: 0.97 and 0.8 if the interface moves, and 0.92 and 0.85 over a light that goes with the camera
        const bool light = few && gOutside[3] >= LayerOutside && layerMost(abs(outside)) > LayerLit * ofThem;
        const bool moves = (gBroken >> 16u) >= LayerBroken || (gMoving > 0u && gBroken > 0u);
        const float use = enough ? (moves ? 0.97f : light ? 0.92f : 1.0f) : mark ? (moves ? 0.8f : light ? 0.85f : 0.75f) : 0.0f;
        waysCurr.Store(tilePlace, packUnorm2x8(float2(use, (gSome != 0u) ? 1.0f : max(last - 0.4f, 0.0f))));
    }
    // Nothing to write, nor left from the last pairs in either of the two buffers
    if ((gSome == 0u && last < 0.1f) || !inBounds)
        return;
    // Not a loose dot among others that are lost
    if (apart && (gPieces[piece] >> 5u) > (gPieces[piece] & 31u))
        next.w = -next.w;
    layerCurr.Store2(place, packHalf4x16(next));
}
