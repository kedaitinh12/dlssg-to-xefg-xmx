// SPDX-License-Identifier: GPL-3.0-or-later
// Port of Valarck82/Delta-FG Build 71 (kernels/DeltaHud.comp, GPL-3.0, SMALL variant) to HLSL cs_6_4.
// Uses groupshared halves[2] + InterlockedAdd (wave-size independent) and TIME_RATIO per DX12 spec r3/r4.
// D3D12 cs_6_4 -> D12HudMask.dxil (layout: hud_warp).

cbuffer HudWarpParams : register(b6)
{
    uint4 unused0;
    uint4 source;
    uint4 origin;
    uint4 limit;        // words 12..13 = output width, height (populated from w[38], w[39])
    uint4 splat;
    float4 inverse;
    float4 flowStep;    // .w = t (TIME_RATIO = t/(1-t))
    uint4 flowLast;     // .w = pair stamp (1..255) + (prevIsConsecutive ? 256 : 0)
    float4 size;
    float4 cells;
    float4 motionScale;
    int4 motionOrigin;
    uint4 pad0[3];
    uint mapStride;     // word 60
    uint mapRows;       // word 61
    uint tilesX;        // word 62
    uint tilesY;        // word 63
};

Texture2D<float4> frameA : register(t2);
Texture2D<float4> frameB : register(t3);
Texture2D<float2> motion : register(t4);
SamplerState bilinear : register(s0);

RWByteAddressBuffer maskPrev   : register(u13);
RWByteAddressBuffer maskCurr   : register(u14);
RWByteAddressBuffer tileStamps : register(u15);
RWByteAddressBuffer listsWrite : register(u16);

#define TIME_RATIO (flowStep.w / (1.0f - flowStep.w))
#define DELTA_HUD_LISTS_WRITES
#include "DeltaHudLists.hlsli"

static const int HudN = 8;
static const int HudG = 2;
static const float2 HudAround[2] = { float2(-1.0f, -1.0f), float2(1.0f, 1.0f) };
static const float HudFlat = float(HudN) * 1.5e-5f;
static const float HudDifferent = 0.1f;
static const float HudNoise = float(HudN) * 1.0e-4f;
static const float HudOnce = 0.4f;
static const float HudFound = 0.5f;
static const float HudAgain = 0.3f;
static const float HudDenied = 0.1f;
static const float HudChanged = 0.08f;
static const float HudIdle = 0.02f;

bool hudInside(float2 q)
{
    return all(q >= float2(0.0f, 0.0f)) && all(q * size.zw < float2(1.0f, 1.0f));
}

float2 hudRemembered(float sum)
{
    return float2(saturate((sum - HudFound) * 8.0f), sum);
}

float4 hudTake(Texture2D<float4> img, float2 at, float2 texel, int idx)
{
    const float2 uv = at * texel;
    return (idx == 0) ? img.GatherRed(bilinear, uv) : img.GatherGreen(bilinear, uv);
}

float2 hudFind(int2 id, int2 maskDims)
{
    const float2 p = float2(id * 2) + 1.0f;
    const int2 cell = clamp(int2(p * size.zw * cells.xy), int2(0, 0), motionOrigin.zw - 1);
    const float2 move = motion.Load(int3(motionOrigin.xy + cell, 0)).xy * motionScale.xy * cells.zw * (1.0f + TIME_RATIO);
    const bool known = flowLast.w > 255u;
    const bool older = hudInside(p + move);
    const bool newer = hudInside(p - move);
    if (dot(move, move) <= 4.0f || !(older || newer))
    {
        return float2(0.0f, known ? loadUnorm2(maskPrev, id, maskDims).y : 0.0f);
    }

    float4 a[2], b[2], c[2], d[2];
    const float4 One = float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 sum[2] = { float4(0.0f, 0.0f, 0.0f, 0.0f), float4(0.0f, 0.0f, 0.0f, 0.0f) };
    float4 square = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 variance = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float3 product = float3(0.0f, 0.0f, 0.0f);
    float3 alike = float3(0.0f, 0.0f, 0.0f);
    float stillError = 0.0f;
    float olderError = 0.0f;
    float newerError = 0.0f;

    [unroll] for (int i = 0; i < HudG; ++i)
    {
        const float2 q = p + HudAround[i];
        b[i] = hudTake(frameB, q, inverse.zw, i);
        c[i] = hudTake(frameA, older ? (q + move) : (q - move), inverse.xy, i);
    }
    [unroll] for (int i = 0; i < HudG; ++i)
    {
        sum[i].yz = float2(dot(b[i], One), dot(c[i], One));
        square.yz += float2(dot(b[i], b[i]), dot(c[i], c[i]));
        product.y += dot(b[i], c[i]);
        const float4 toOlder = b[i] - c[i];
        olderError += dot(toOlder, toOlder);
    }
    variance.yz = square.yz - (sum[0].yz * sum[0].yz + sum[1].yz * sum[1].yz) * 0.25f;
    alike.y = (product.y - (sum[0].y * sum[0].z + sum[1].y * sum[1].z) * 0.25f) / (max(variance.y, variance.z) + HudFlat);

    const float was = known ? loadUnorm2(maskPrev, id, maskDims).y : 0.0f;
    const bool scene = older && (was <= HudFound);
    if (scene && olderError < 3.99f * HudNoise && (variance.y < 1.2f * HudFlat || variance.y / (variance.y + HudFlat) - alike.y < 0.149f))
        return float2(0.0f, 0.0f);

    [unroll] for (int i = 0; i < HudG; ++i)
        a[i] = hudTake(frameA, p + HudAround[i], inverse.xy, i);
    [unroll] for (int i = 0; i < HudG; ++i)
    {
        sum[i].x = dot(a[i], One);
        square.x += dot(a[i], a[i]);
        product.x += dot(a[i], b[i]);
        const float4 still = a[i] - b[i];
        stillError += dot(still, still);
    }
    variance.x = square.x - (sum[0].x * sum[0].x + sum[1].x * sum[1].x) * 0.25f;
    alike.x = (product.x - (sum[0].x * sum[0].y + sum[1].x * sum[1].y) * 0.25f) / (max(variance.x, variance.y) + HudFlat);

    if (alike.x <= 0.55f && stillError > HudDifferent)
        return (was - HudChanged > HudFound) ? hudRemembered(was - HudChanged) : float2(0.0f, 0.0f);
    if (scene && olderError < 3.99f * (stillError + HudNoise) && (alike.x < 0.549f || alike.x - alike.y < 0.149f))
        return float2(0.0f, 0.0f);

    [unroll] for (int i = 0; i < HudG; ++i)
    {
        const float2 q = p + HudAround[i];
        d[i] = hudTake(frameB, newer ? (q - move) : (q + move), inverse.zw, i);
    }
    [unroll] for (int i = 0; i < HudG; ++i)
    {
        sum[i].w = dot(d[i], One);
        square.w += dot(d[i], d[i]);
        product.z += dot(a[i], d[i]);
        const float4 toNewer = a[i] - d[i];
        newerError += dot(toNewer, toNewer);
    }
    variance.w = square.w - (sum[0].w * sum[0].w + sum[1].w * sum[1].w) * 0.25f;
    alike.z = (product.z - (sum[0].x * sum[0].w + sum[1].x * sum[1].w) * 0.25f) / (max(variance.x, variance.w) + HudFlat);

    [branch] if (!(older && newer))
    {
        float apartError = 0.0f;
        [unroll] for (int i = 0; i < HudG; ++i)
        {
            const float4 apart = c[i] - d[i];
            apartError += dot(apart, apart);
        }
        if (!older) { olderError = min(newerError, apartError); alike.y = alike.z; }
        if (!newer) { newerError = min(olderError, apartError); alike.z = alike.y; }
    }

    const float shape = smoothstep(0.55f, 0.8f, alike.x) * smoothstep(0.15f, 0.4f, alike.x - max(alike.y, alike.z));
    const float level = smoothstep(4.0f, 9.0f, min(olderError, newerError) / (stillError + HudNoise));
    const float now = max(shape, level);
    if (was > HudFound)
    {
        const float moved = smoothstep(2.0f, 5.0f, (stillError + HudNoise) / (min(olderError, newerError) + HudNoise));
        const float sumVal = min(was + HudAgain * now - HudDenied * moved * (1.0f - now) - HudIdle, 1.0f);
        if (sumVal > HudFound)
            return hudRemembered(sumVal);
    }
    else if (known && now > 0.0f)
    {
        const float2 texel = 2.0f * size.zw;
        const float2 lo = float2(id) * texel;
        const float2 hi = (float2(id) + 1.5f) * texel;
        const float before = (
            4.0f * sampleUnorm2Bilinear(maskPrev, lo, maskDims).y +
            2.0f * sampleUnorm2Bilinear(maskPrev, float2(hi.x, lo.y), maskDims).y +
            2.0f * sampleUnorm2Bilinear(maskPrev, float2(lo.x, hi.y), maskDims).y +
            sampleUnorm2Bilinear(maskPrev, hi, maskDims).y) / (9.0f * HudOnce);
        const float both = min(now, saturate((before - 0.2f) / 0.3f));
        if (both > 0.5f)
            return hudRemembered(HudFound + 0.4f * both);
    }
    return float2(0.0f, HudOnce * now);
}

groupshared uint halves[2];

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex)
{
    const int2 maskDims = int2(limit.xy / 2u);
    const bool inBounds = (int(tid.x) < maskDims.x) && (int(tid.y) < maskDims.y);
    float2 texel = float2(0.0f, 0.0f);
    if (inBounds)
    {
        texel = hudFind(int2(tid.xy), maskDims);
        maskCurr.Store(uint(int(tid.y) * maskDims.x + int(tid.x)) * 4u, packUnorm2x8(texel));
    }

    if (gidx < 2u)
        halves[gidx] = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint prevHalf = 0u;
    InterlockedAdd(halves[gidx / 32u], uint(texel.x * 65535.0f), prevHalf);
    GroupMemoryBarrierWithGroupSync();
    if (gidx != 0u)
        return;

    const uint2 tileDims = tilesOf(limit.xy);
    if (gid.x >= tileDims.x || gid.y >= tileDims.y)
        return;
    const uint stamp = flowLast.w & 255u;
    const float sum = float(max(halves[0], halves[1])) / 65535.0f;
    if (sum > 0.0f)
        listsWrite.Store(stampAt(limit.xy, int2(gid.xy)) * 4u, stamp);
    if (sum >= 1.0f)
        tileStamps.Store((gid.y * tileDims.x + gid.x) * 4u, stamp);
}
