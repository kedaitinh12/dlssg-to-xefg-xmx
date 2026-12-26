// SPDX-License-Identifier: GPL-3.0-or-later
// Port of Valarck82/Delta-FG Build 80 (kernels/DeltaHud.comp, GPL-3.0, SMALL variant) to HLSL cs_6_4.
// Uses groupshared halves[2] + InterlockedAdd (wave-size independent) and TIME_RATIO per DX12 spec r3/r4.
// D3D12 cs_6_4 -> D12HudMask.dxil (layout: hud_warp).

cbuffer HudWarpParams : register(b6)
{
    uint4 unused0;
    uint4 source;
    uint4 origin;       // .z: whether there is a layer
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
RWByteAddressBuffer layerPrev  : register(u22); // DeltaHudLayer.hlsl's, of the pair before. Only with origin.z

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
static const float HudDenied = 0.3f;
static const float HudChanged = 0.08f;
static const float HudIdle = 0.04f;
static const float HudHides = 0.35f; // of the scene, in what hides it
static const float HudOwn = 0.03f;   // how much its color may differ
static const float HudGone = 0.06f; // color that interface doesn't change by, whatever there is behind
// Interface that covers a flat area ends at an edge: from one pixel to the next, more than HudDrop of it goes. It's looked for by halving the
// way to where the vectors lead, until what is left is HudFine pixels or after so many halvings
static const float HudDrop = 0.7f;
static const float HudFine = 6.0f;
static const int HudHalvings = 4;

// The interface is drawn once the scene is done, so what is opaque of it comes out the same in both frames, within HudSame. The scene never
// does, not even what stays in its place while the camera turns, as the character that it follows. In blocks with at least HudSharp of contrast
// (xefg-FakeMichau-tuned-by-Valarck, v17)
static const float HudSame = 1.5f / 1023.0f;
static const float HudSharp = 0.15f;
static const uint HudProofs = 2u; // blocks of a group
static uint proof = 0u;
bool hudSame(float4 x, float4 y)
{
    return all(abs(x - y) < float4(HudSame, HudSame, HudSame, HudSame)) && max(max(y.x, y.y), max(y.z, y.w)) - min(min(y.x, y.y), min(y.z, y.w)) > HudSharp;
}

bool hudInside(float2 q)
{
    return all(q >= float2(0.0f, 0.0f)) && all(q * size.zw < float2(1.0f, 1.0f));
}

float2 hudRemembered(float sum)
{
    return float2(saturate((sum - HudFound) * 8.0f), sum);
}

// Whether what is here and isn't the scene ends at an edge, instead of little by little, as a light that goes with the camera does: a
// flashlight, a glow. own: how it differs from what the vectors say, by its square. The scene takes no part, being the same in both frames
bool hudEnds(float2 p, float2 move, float2 own)
{
    bool edge = false;
    float2 to = move;
    [loop] for (int side = 0; side < 2 && !edge; ++side)
    {
        // Where there's still most of it and where there isn't, as shares of the way, and how much there is at each
        float2 way = float2(0.0f, 1.0f);
        float2 left = float2(1.0f, 0.0f);
        float at = 1.0f;
        [loop] for (int i = 0; i <= HudHalvings; ++i)
        {
            const float2 q = p + at * to;
            const float2 differs = frameB.SampleLevel(bilinear, q * inverse.zw, 0.0f).xy - frameA.SampleLevel(bilinear, (q + move) * inverse.xy, 0.0f).xy;
            const float some = dot(differs, own);
            if (some > 0.5f)
            {
                way.x = at;
                left.x = some;
            }
            else
            {
                way.y = at;
                left.y = some;
            }
            at = 0.5f * (way.x + way.y);
            if (way.x == 1.0f || (way.y - way.x) * length(to) <= HudFine)
                break;
        }
        edge = way.x < 1.0f && left.x - left.y > HudDrop;
        to = -to;
    }
    return edge;
}

float4 hudTake(Texture2D<float4> img, float2 at, float2 texel, int idx)
{
    const float2 uv = at * texel;
    return (idx == 0) ? img.GatherRed(bilinear, uv) : img.GatherGreen(bilinear, uv);
}

// held: interface that is remembered, over what doesn't move
float2 hudFind(int2 id, int2 maskDims, out bool held)
{
    held = false;
    const float2 p = float2(id * 2) + 1.0f;
    const int2 cell = clamp(int2(p * size.zw * cells.xy), int2(0, 0), motionOrigin.zw - 1);
    const float2 move = motion.Load(int3(motionOrigin.xy + cell, 0)).xy * motionScale.xy * cells.zw * (1.0f + TIME_RATIO);
    const bool known = flowLast.w > 255u;
    const bool older = hudInside(p + move);
    const bool newer = hudInside(p - move);
    if (dot(move, move) <= 4.0f || !(older || newer))
    {
        // Nothing to tell it by, nor anything to clean: what was known stays for when it moves again. Unless it's of another color than its
        // layer can have, as where a menu has been closed
        float kept = known ? loadUnorm2(maskPrev, id, maskDims).y : 0.0f;
        [branch] if (kept > HudFound && origin.z != 0u)
        {
            const float4 own = sampleLayerHalf4Bilinear(layerPrev, p * size.zw, int2(limit.xy));
            const float3 seen = frameB.SampleLevel(bilinear, p * inverse.zw, 0.0f).xyz;
            if (own.w >= 0.0f && own.w < 0.97f && any(max(own.xyz - seen, seen - own.xyz - own.w) > float3(HudGone, HudGone, HudGone)))
                kept = 0.0f;
        }
        held = kept > HudFound;
        return float2(0.0f, kept);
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
    proof = (hudSame(a[0], b[0]) ? 1u : 0u) + (hudSame(a[1], b[1]) ? 1u : 0u);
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
    float level = smoothstep(4.0f, 9.0f, min(olderError, newerError) / (stillError + HudNoise));
    [branch] if (level > 0.0f && stillError > 3.0e-4f)
    {
        // Nor that alone: where the vectors are wrong the scene also looks more alike in place. What's opaque hardly changes, and through
        // what's translucent the change is a share of the one that the vectors say there is behind
        float changes = stillError;
        [branch] if (older && newer)
        {
            float along = 0.0f;
            float whole = 0.0f;
            [unroll] for (int i = 0; i < HudG; ++i)
            {
                const float4 here = a[i] - b[i];
                const float4 behind = d[i] - c[i];
                along += dot(here, behind);
                whole += dot(behind, behind);
            }
            const float through = along / (whole + 1.0e-6f);
            if (through > 0.2f && through < 0.9f)
                changes -= through * along;
        }
        // And around a thin mark there's the scene: in one of the blocks some pixels are the same, and not what the vectors say, and the
        // others something else than them in both frames
        bool thin = false;
        [unroll] for (int i = 0; i < HudG; ++i)
        {
            const float4 same = step(abs(a[i] - b[i]), float4(0.006f, 0.006f, 0.006f, 0.006f));
            const float count = dot(same, One);
            const float mark = dot(same, a[i]) / max(count, 1.0f);
            const float4 other = lerp(mark * One, d[i], same);
            const float4 another = lerp(mark * One, c[i], same);
            thin = thin || (count > 1.5f && all(min(abs(a[i] - other), abs(b[i] - another)) > 0.1f + 0.05f * same));
        }
        if (!thin)
            level *= 1.0f - smoothstep(3.0e-4f, 1.2e-3f, changes);
    }
    bool light = false;
    [branch] if (level > shape && older && newer)
    {
        // Nor a light, which is also still and flat. Four pixels in each block's sum
        const float2 own = float2(sum[0].y - sum[0].z, sum[1].y - sum[1].z);
        light = !hudEnds(p, move, 4.0f * own / (dot(own, own) + 1.0e-6f));
        if (light)
            level = 0.0f;
    }
    const float now = max(shape, level);
    if (was > HudFound)
    {
        // The layer already knows that there's only scene here
        [branch] if (origin.z != 0u)
        {
            if (all(gatherLayerW(layerPrev, p * size.zw, int2(limit.xy)) > float4(1.0012f, 1.0012f, 1.0012f, 1.0012f)))
                return float2(0.0f, 0.0f);
        }
        const float moved = smoothstep(2.0f, 5.0f, (stillError + HudNoise) / (min(olderError, newerError) + HudNoise));
        const float sumVal = min(was + HudAgain * now - HudDenied * moved * (1.0f - now) - HudIdle, 1.0f);
        [branch] if (origin.z != 0u)
        {
            // Over a scene of its own color nothing tells it: what hides the scene and is seen as its layer says is still there
            const float4 own = sampleLayerHalf4Bilinear(layerPrev, p * size.zw, int2(limit.xy));
            [branch] if (own.w >= 0.0f && own.w < HudHides)
            {
                const float3 seen = frameB.SampleLevel(bilinear, p * inverse.zw, 0.0f).xyz;
                if (all(seen > own.xyz - HudOwn) && all(seen < own.xyz + own.w + HudOwn))
                    return hudRemembered(max(sumVal, was));
            }
        }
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
    return float2(0.0f, max(HudOnce * now, light ? HudLight : 0.0f));
}

groupshared uint halves[2];
groupshared uint proofs;

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gidx : SV_GroupIndex)
{
    const int2 maskDims = int2(limit.xy / 2u);
    const bool inBounds = (int(tid.x) < maskDims.x) && (int(tid.y) < maskDims.y);
    float2 texel = float2(0.0f, 0.0f);
    bool held = false;
    if (inBounds)
    {
        texel = hudFind(int2(tid.xy), maskDims, held);
        maskCurr.Store(uint(int(tid.y) * maskDims.x + int(tid.x)) * 4u, packUnorm2x8(texel));
    }

    if (gidx < 2u)
        halves[gidx] = 0u;
    if (gidx == 0u)
        proofs = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint prevHalf = 0u;
    InterlockedAdd(halves[gidx / 32u], uint(texel.x * 65535.0f) + (held ? (1u << 24u) : 0u), prevHalf);
    if (proof != 0u)
        InterlockedAdd(proofs, proof, prevHalf);
    GroupMemoryBarrierWithGroupSync();
    if (gidx != 0u)
        return;

    const uint2 tileDims = tilesOf(limit.xy);
    if (gid.x >= tileDims.x || gid.y >= tileDims.y)
        return;
    const uint stamp = flowLast.w & 255u;
    const uint first = halves[0] & 0xFFFFFFu;
    const uint second = halves[1] & 0xFFFFFFu;
    const float sum = float(max(first, second)) / 65535.0f;
    const bool holds = (halves[0] | halves[1]) >= (1u << 24u);
    [branch] if (proofs >= HudProofs)
    {
        [unroll] for (int i = 0; i < 25; ++i)
            listsWrite.Store(provenAt(limit.xy, int2(gid.xy) / 4 + int2(i % 5, i / 5) - 2) * 4u, stamp);
        listsWrite.Store(provenAnyAt(limit.xy) * 4u, stamp);
    }
    if (sum > 0.0f || holds)
        listsWrite.Store(stampAt(limit.xy, int2(gid.xy)) * 4u, stamp | (sum > 0.0f ? HudSeen : 0u) | (holds ? HudHeld : 0u));
    if (sum >= 1.0f)
        tileStamps.Store((gid.y * tileDims.x + gid.x) * 4u, stamp);
}
