// SPDX-License-Identifier: GPL-3.0-or-later
// Port of Valarck82/Delta-FG Build 71 (kernels/DeltaHudLayer.comp, GPL-3.0) to HLSL cs_6_4.
// Dispatched indirectly from TrialTiles (list 3) via root SRV t32.
// Bounds-checked buffer writes (root UAVs do not clip out-of-bounds writes at non-multiple-of-16 resolutions like 1080p).
// D3D12 cs_6_4 -> D12HudLayer.dxil (layout: hud_warp).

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
RWByteAddressBuffer waysCurr  : register(u21);
RWByteAddressBuffer layerPrev : register(u22);
RWByteAddressBuffer layerCurr : register(u23);
ByteAddressBuffer   listsRead : register(t32);

#define TIME_RATIO (flowStep.w / (1.0f - flowStep.w))
#include "DeltaHudLists.hlsli"

static const float HudTrying = 0.4f;
static const float HudBetter = 0.45f;
static const float HudWorse  = 0.9f;
static const float HudBlind  = 0.2f;
static const float HudTells  = 0.1f;
static const uint  HudBlock  = 4u;
static const uint  HudBlocks = 16u / HudBlock;
static const float HudSeed   = 0.99f;
static const float HudSame   = 0.1f;

groupshared uint gSome, gCores, gApart, gBlind;
groupshared uint gTried, gByLayer, gByMask;
groupshared uint gRight[16];
groupshared uint gWrong[16];

float layerMost(float3 v) { return max(max(v.x, v.y), v.z); }
float layerLeast(float3 v) { return min(min(v.x, v.y), v.z); }

bool layerInside(float2 p)
{
    return all(p > float2(0.5f, 0.5f)) && all(p * size.zw < float2(1.0f, 1.0f) - 0.5f * size.zw);
}

float4 layerScene(Texture2D<float4> image, float2 texel, float2 p, int2 layerDims, int2 maskDims)
{
    if (!layerInside(p))
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 over = sampleLayerHalf4Bilinear(layerPrev, p * size.zw, layerDims);
    if (over.w > 0.97f && sampleUnorm2Bilinear(maskCurr, p * size.zw, maskDims).x > 0.3f)
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    return float4(saturate((image.SampleLevel(bilinear, p * texel, 0.0f).xyz - over.xyz) / max(over.w, 0.5f)),
                  smoothstep(0.8f, 0.97f, over.w));
}

float layerBound(float3 seen, float3 behind, float slack)
{
    return saturate(layerLeast(min((seen + slack) / (behind + 0.001f), (1.0f - seen + slack) / (1.001f - behind))));
}

float4 layerAsMasked(float3 seen, float masked)
{
    const float isHud = smoothstep(0.05f, 0.4f, masked);
    return float4(seen * isHud, min(1.0f - isHud, HudSeed));
}

uint layerBlockOf(uint2 ltid)
{
    return (ltid.y / HudBlock) * HudBlocks + (ltid.x / HudBlock);
}

float4 layerTold(int2 id, float2 p, uint2 ltid, float lastWay, int2 layerDims, int2 maskDims, int2 wideDims,
                 out float3 newer, out float masked, out float around)
{
    newer = float3(0.0f, 0.0f, 0.0f);
    masked = 0.0f;
    const float2 region = sampleUnorm2Bilinear(wideCurr, p * size.zw, wideDims);
    const float sure = region.x;
    around = region.y;
    if (max(region.x, region.y) < 0.02f)
        return float4(0.0f, 0.0f, 0.0f, 1.0f);

    const int2 clampedId = clamp(id, int2(0, 0), max(layerDims - 1, int2(0, 0)));
    const float3 a = frameA.Load(int3(clampedId, 0)).xyz;
    const float3 b = frameB.Load(int3(clampedId, 0)).xyz;
    newer = b;
    masked = sampleUnorm2Bilinear(maskCurr, p * size.zw, maskDims).x;

    uint dummy = 0u;
    if (masked > 0.5f)
    {
        InterlockedAdd(gCores, 1u, dummy);
        if (layerMost(abs(a - b)) > 0.1f)
            InterlockedAdd(gApart, 1u, dummy);
    }
    if (lastWay < HudTrying - 0.1f)
        return layerAsMasked(b, masked);

    float4 was = loadLayerHalf4(layerPrev, clampedId, layerDims);
    was.w = (was.w < -1.0f) ? (-1.0f - was.w) : abs(was.w);
    const float4 raw = was;

    const int2 cell = clamp(int2(p * size.zw * cells.xy), int2(0, 0), motionOrigin.zw - 1);
    const float2 move = motion.Load(int3(motionOrigin.xy + cell, 0)).xy * motionScale.xy * cells.zw * (1.0f + TIME_RATIO);

    if (any(a < was.xyz - 0.03f) || any(a > was.xyz + was.w + 0.03f))
        was = float4(0.0f, 0.0f, 0.0f, HudSeed);

    float4 behindA = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 behindB = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (dot(move, move) > 4.0f)
    {
        behindB = layerScene(frameA, inverse.xy, p + move, layerDims, maskDims);
        behindA = layerScene(frameB, inverse.zw, p - move, layerDims, maskDims);
    }

    if (masked > 0.5f && behindB.w <= 0.5f && dot(move, move) > 4.0f)
        InterlockedAdd(gBlind, 1u, dummy);

    if (behindB.w > 0.5f && (masked > 0.5f || raw.w < 0.97f))
    {
        const float byIt = layerMost(abs(b - raw.w * behindB.xyz - raw.xyz));
        const float byStill = layerMost(abs(b - (masked > 0.5f ? a : behindB.xyz)));
        InterlockedAdd(gTried, 1u, dummy);
        InterlockedAdd(gByLayer, uint(255.0f * byIt), dummy);
        InterlockedAdd(gByMask, uint(255.0f * byStill), dummy);
        if (raw.w < 0.97f)
        {
            const uint block = layerBlockOf(ltid);
            if (byIt < HudTells)
                InterlockedAdd(gRight[block], 1u, dummy);
            else
                InterlockedAdd(gWrong[block], 1u, dummy);
        }
    }

    const bool known = (was.w < 0.97f && was.w > 0.02f);
    float k = lerp(known ? was.w : 1.0f, 1.0f, (sure < 0.7f) ? 0.1f : 0.02f);
    const float both = (min(behindA.w, behindB.w) > 0.5f) ? 1.0f : 0.0f;
    if (both > 0.0f)
    {
        const float3 changes = a - b;
        const float3 moves = behindA.xyz - behindB.xyz;
        const float sq = dot(moves, moves);
        const float nowK = saturate((dot(changes, moves) + 0.003f * k) / (sq + 0.003f));
        const float off = layerMost(abs(changes - nowK * moves));
        k = lerp(k, nowK, (known ? 0.6f : 1.0f) * both * sq / (sq + 0.02f) * (1.0f - smoothstep(0.06f, 0.2f, off)));
    }

    float4 next;
    const float4 opaque = (layerMost(abs(a - b)) < HudSame) ? float4(b, 0.0f) : float4(0.0f, 0.0f, 0.0f, HudSeed);
    if (behindB.w > 0.5f)
    {
        const float slack = 0.025f + 0.15f * both * layerMost(abs(behindA.xyz - behindB.xyz));
        float lim = layerBound(b, behindB.xyz, slack);
        lim = max(lim, (both > 0.0f)
            ? layerBound(a, behindA.xyz, slack)
            : ((sure > 0.7f && layerMost(abs(a - b)) < HudSame) ? 0.0f : 1.0f));
        k = min(k, lim);
        next = float4(clamp(b - k * behindB.xyz, float3(0.0f, 0.0f, 0.0f), float3(1.0f - k, 1.0f - k, 1.0f - k)), k);
        const bool misses = (both > 0.0f) && (layerMost(abs(a - b - k * (behindA.xyz - behindB.xyz))) > 0.15f);
        if (k > 0.97f || misses)
            next = float4(0.0f, 0.0f, 0.0f, (both > 0.0f && !misses) ? 1.0f : HudSeed);
    }
    else if (sure > 0.72f && was.w > 0.97f && (dot(move, move) > 4.0f && !layerInside(p + move)))
    {
        next = opaque;
    }
    else if (sure > 0.85f && (dot(move, move) <= 4.0f || sampleUnorm2Bilinear(wideCurr, (p + move) * size.zw, wideDims).x > 0.85f))
    {
        next = opaque;
    }
    else if ((was.w < 0.97f || (was.w > 0.9985f && masked < 0.05f)) &&
             all(b > was.xyz - 0.02f) && all(b < was.xyz + was.w + 0.02f))
    {
        next = was;
    }
    else
    {
        next = (sure > 0.7f) ? opaque : float4(0.0f, 0.0f, 0.0f, HudSeed);
    }

    if (sure < 0.4f && next.w < 0.97f && !(known && layerMost(abs(a - b)) < 0.1f))
        next = float4(0.0f, 0.0f, 0.0f, HudSeed);
    if (next.w > 0.97f && (next.w < 0.9985f || (sure > 0.85f && masked > 0.5f)))
        next = layerAsMasked(b, masked);
    return next;
}

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(16, 16, 1)]
void main(uint3 gid : SV_GroupID, uint3 ltid : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
    uint2 tile;
    if (!takeTile(listsRead, limit.xy, TrialTiles, gid.xy, tile))
        return;

    if (gidx == 0u)
    {
        gSome = 0u; gCores = 0u; gApart = 0u; gTried = 0u; gByLayer = 0u; gByMask = 0u; gBlind = 0u;
    }
    if (gidx < (HudBlocks * HudBlocks))
    {
        gRight[gidx] = 0u;
        gWrong[gidx] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const int2 layerDims = int2(limit.xy);
    const int2 maskDims = int2(limit.xy / 2u);
    const int2 wideDims = int2((limit.xy + 3u) / 4u);
    const uint2 tileDims = tilesOf(limit.xy);
    const int2 iTileDims = int2(tileDims);

    const int2 id = int2(tile * 16u + ltid.xy);
    const bool inBounds = (id.x < layerDims.x && id.y < layerDims.y);
    const float2 p = float2(id) + 0.5f;
    const float2 last = (flowLast.w > 255u) ? loadUnorm2(waysPrev, int2(tile), iTileDims) : float2(0.0f, 1.0f);
    const float lastWay = last.x;

    float3 newer = float3(0.0f, 0.0f, 0.0f);
    float masked = 0.0f;
    float around = 0.0f;
    float4 next = float4(0.0f, 0.0f, 0.0f, 1.0f);
    if (inBounds)
    {
        next = layerTold(id, p, ltid.xy, lastWay, layerDims, maskDims, wideDims, newer, masked, around);
        if (masked > 0.05f || around > 0.02f)
        {
            uint prevSome = 0u;
            InterlockedOr(gSome, 1u, prevSome);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    float now = lastWay;
    const float layerError = float(gByLayer);
    const float maskError = float(gByMask);
    const bool enough = (gTried >= 8u) && (maskError > float(gTried) * 255.0f * 0.02f);
    if (now < HudTrying - 0.1f)
    {
        if (now > 0.0f)
            now = (now > 0.2f) ? 0.0f : (now + 0.01f);
        else if (gCores >= 8u && float(gApart) > 0.06f * float(gCores))
            now = HudTrying;
    }
    else if (enough && layerError < HudBetter * maskError && float(gBlind) < HudBlind * float(gTried))
    {
        now = 1.0f;
    }
    else if (enough && (layerError > HudWorse * maskError || float(gBlind) > 2.0f * HudBlind * float(gTried)))
    {
        now -= (now > 0.5f) ? 0.2f : 0.02f;
    }
    else if (!enough)
    {
        now -= (now > 0.5f) ? 0.01f : 0.02f;
    }
    if (lastWay >= HudTrying - 0.1f && now < HudTrying - 0.1f)
        now = 0.01f;

    if (gidx == 0u && tile.x < tileDims.x && tile.y < tileDims.y)
    {
        waysCurr.Store((tile.y * tileDims.x + tile.x) * 4u,
            packUnorm2x8(float2(now, (gSome != 0u) ? 1.0f : max(last.y - 0.4f, 0.0f))));
    }

    if (gSome == 0u && last.y < 0.1f)
        return;

    if (!inBounds)
        return;

    if (next.w < 0.97f && next.w > 0.02f)
    {
        const uint block = layerBlockOf(ltid.xy);
        const uint yes = gRight[block];
        const uint no = gWrong[block];
        if (now < 0.5f || ((yes + no > 0u) ? (no * 4u > yes) : true))
            next.w = (masked > 0.2f) ? -next.w : (-1.0f - next.w);
    }

    const float4 outVal = (now > HudTrying - 0.1f && lastWay > HudTrying - 0.1f) ? next : layerAsMasked(newer, masked);
    layerCurr.Store2(uint(id.y * layerDims.x + id.x) * 8u, packHalf4x16(outVal));
}
