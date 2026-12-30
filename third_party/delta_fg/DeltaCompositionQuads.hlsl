// SPDX-License-Identifier: GPL-3.0-or-later
// Based on Valarck82/Delta-FG Build 63/64/80 (kernels/DeltaCompositionQuads.comp) + W1c r3 GPU divisions.
// W1d D3D12 2x2 quad composition shader (cs_6_4) -> D12ComposeQuads.dxil (+ Tier 4 LIST/HUD/LAYER variants).
// BARE: of the tiles with interface where the game gives a picture without it (DeltaHudBare.hlsli). SWAY, with BARE: of the ones where it
// goes from one place to another (xefg-FakeMichau-tuned-by-Valarck, v13, commit 424b3f3) -> D12ComposeQuadsBare.dxil, D12ComposeQuadsSway.dxil.
// MADE, with BARE: where that picture is one of DeltaHudMade.hlsl's (v17) -> D12ComposeQuadsMade.dxil.
// DRAWN, with BARE: of the ones that have what the game draws in both pictures over the scene, or read from ones with it (DeltaHudDrawn.hlsl,
// v23) -> D12ComposeQuadsDrawn.dxil. MARKS, with DRAWN: of the ones with that and no interface -> D12ComposeQuadsMarks.dxil.
// READS, with BARE: of the ones without interface that read from ones with it -> D12ComposeQuadsReads.dxil, and with MADE D12ComposeQuadsReadsMade.dxil.

cbuffer ComposeQuadsParams : register(b0)
{
    uint4 unused0;
    uint4 source;      // origin of the two unmoved frames in zw
    uint4 origin;      // of the image to write
    uint4 limit;       // its size
    uint4 unused1;
    float4 inverse;
    float4 flowStep;
    uint4 flowLast;
    float4 size;
    float4 cells;
    float4 motionScale;
    int4 motionOrigin;
    float4 flowFrame; // DeltaFlow.hlsli
    uint barePitch;    // word 52, DeltaHudApart.hlsli
    uint bareFormat;   // word 53
    uint bareExact;    // word 54: with MADE. The interface is told by the frame's alpha (src/HudByAlpha.cpp), and none can have been missed
    uint pad0;
    uint turn;         // word 56, DeltaTurn.hlsli
    uint pad1;
    uint edge;         // word 58, SHARP_EDGE
    uint pad3;
    uint mapStride;    // word 60
    uint mapRows;      // word 61
    uint2 pad2;
};

Texture2D<uint4> net : register(t0);
// XeFG's own views: structured, 16 bytes per element (PSV0 and metadata of efc1536e)
StructuredBuffer<uint4> d18 : register(t5);
StructuredBuffer<float4> d19 : register(t6);
StructuredBuffer<float4> d20 : register(t7);
Texture2D<float4> stillA : register(t11);
Texture2D<float4> stillB : register(t12);
RWTexture2D<unorm float4> image : register(u0);

ByteAddressBuffer fd : register(t17);
Texture2D<float4> warpA : register(t20);
Texture2D<float4> warpB : register(t21);
Texture2D<float2> motion : register(t29);
Texture2D<float> noise : register(t31);
RWByteAddressBuffer map0 : register(u10);
RWByteAddressBuffer map1 : register(u11);
#ifdef LIST
ByteAddressBuffer listsRead : register(t32);
#endif
#ifdef HUD
RWByteAddressBuffer hudMask : register(u13);
#ifdef LAYER
RWByteAddressBuffer hudWide : register(u15);
RWByteAddressBuffer hudLayerA : register(u16);
RWByteAddressBuffer hudLayerB : register(u17);
#endif
#endif
#ifdef BARE
#ifdef SWAY
RWByteAddressBuffer sways : register(u13); // DeltaHudSway.hlsl's
#endif
RWByteAddressBuffer bareA : register(u16); // the game's pictures without interface, of the older frame
RWByteAddressBuffer bareB : register(u17); // and the newer one
#endif
SamplerState bilinear : register(s0);

#define INVERSE_SIZE size.zw
#define CELLS motionOrigin.zw
#define MOTION_SCALE motionScale.xy
#define MOTION_ORIGIN motionOrigin.xy
#define MOVE cells.zw
#define MAP_STRIDE mapStride
#define MAP_ROWS mapRows
#define DELTA_MOTION_MAP_READER
#define SHARP_EDGE edge
#include "DeltaMotionMap.hlsli"
#include "DeltaFlow.hlsli"
#define TURN turn
#define TURN_TIME (flowStep.w / (1.0f - flowStep.w))
#include "DeltaTurn.hlsli"

#ifdef LIST
#include "DeltaHudLists.hlsli"
#endif
#ifdef HUD
#define TIME_RATIO (flowStep.w / (1.0f - flowStep.w))
#include "DeltaHud.hlsli"
#endif

float3 movedA(float2 here, float2 v) { return warpA.SampleLevel(bilinear, (here + (flowStep.w / (1.0f - flowStep.w)) * v * MOVE) * inverse.xy, 0.0f).xyz; }
float3 movedB(float2 here, float2 v) { return warpB.SampleLevel(bilinear, (here - MOVE * v) * inverse.zw, 0.0f).xyz; }

float weight(uint4 n, uint quad, uint k)
{
    const uint4 weights = d18[quad | (k * 4u)];
    int s = dot4add_i8packed(n.x, weights.x, 0);
    s = dot4add_i8packed(n.y, weights.y, s);
    s = dot4add_i8packed(n.z, weights.z, s);
    s = dot4add_i8packed(n.w, weights.w, s);
    return 1.0f / (exp2((d20[k][quad] + d19[k][quad] * float(s)) * (-1.44269502162933349609375f)) + 1.0f);
}

#define BLEND(a, b, w) (((a) - (b)) * (w) + (b))
#ifdef BARE
#include "DeltaHudBare.hlsli"
#endif

#ifdef LIST
[RootSignature(DELTA_OPTICAL_HUD_COMPOSE_ROOT_SIG)]
#ifdef COMPOSE_WAVE
[WaveSize(COMPOSE_WAVE)]
#endif
[numthreads(8, 8, 1)]
void main(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID)
{
    uint2 tile = uint2(0u, 0u);
    bool light, moves, blurred;
    if (!takeTile(listsRead, limit.xy, LIST, groupId.xy, tile, light, moves, blurred))
        return;
    const uint3 dispatchThreadId = uint3(tile * 8u + groupThreadId.xy, 0u);
#else
[RootSignature(DELTA_OPTICAL_COMPOSE_ROOT_SIG)]
#ifdef COMPOSE_WAVE
[WaveSize(COMPOSE_WAVE)]
#endif
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
#endif
    const uint4 q = dispatchThreadId.xyxy * 2u + uint4(0u, 0u, 1u, 1u);
    if (q.x >= limit.x || q.y >= limit.y)
        return;

    const float4 at = float4(q);
    const float4 here = at + 0.5f;
    const float4 fp = flowCells(at);
    float4 f = frac(fp);
    uint4 f0 = uint4(fp);
    if (f0.x >= flowLast.x) { f0.x = flowLast.x - 1u; f.x = 1.0f; }
    if (f0.z >= flowLast.x) { f0.z = flowLast.x - 1u; f.z = 1.0f; }
    const uint rowCells = flowLast.z & 0xFFFFu;
    const uint lastRow = flowLast.y & 0xFFFFu;
    const uint2 r0 = rowCells * min(f0.yw, uint2(lastRow, lastRow));
    const uint2 r1 = rowCells * min(f0.yw + 1u, uint2(lastRow, lastRow));
    const precise float4 place = size.zwzw * here * cells.xyxy + motionScale.zwzw; // in this order, as DeltaWarp.hlsl
    const int4 cell = int4(floor(place)) + 1;

    #define PX(i) ((i & 1u) * 2u)
    #define PY(i) ((i >> 1u) * 2u + 1u)
    #define PIXEL2_I(v, i) int2((v)[PX(i)], (v)[PY(i)])
    #define PIXEL2_U(v, i) uint2((v)[PX(i)], (v)[PY(i)])
    #define PIXEL2_F(v, i) float2((v)[PX(i)], (v)[PY(i)])
    #define EACH [unroll] for (uint i = 0u; i < 4u; ++i)

    uint4 near = uint4(0u, 0u, 0u, 0u);
    uint4 ab[4];
    uint4 cd[4];
    float3 sA[4], sB[4], mA[4], mB[4], oA[4], oB[4];
    float w[5][4];
    float4 op[4];

    const uint4 n = net.Load(int3(int2(dispatchThreadId.xy), 0));
    EACH near[i] = LoadMap0(PIXEL2_I(cell, i));
    EACH
    {
        const uint ia = (r0[i >> 1u] + f0[PX(i)]) * 2u;
        const uint ic = (r1[i >> 1u] + f0[PX(i)]) * 2u;
        ab[i] = fd.Load4(ia * 4u);
        cd[i] = fd.Load4(ic * 4u);
    }
    EACH sA[i] = stillA.Load(int3(int2(PIXEL2_U(q, i) + source.zw), 0)).xyz;
    EACH sB[i] = stillB.Load(int3(int2(PIXEL2_U(q, i) + source.zw), 0)).xyz;
#ifdef READS
    uint come = 0u; // the pixels
#ifndef MADE
    [branch] if (light)
    {
        EACH
        {
            const int2 p = int2(PIXEL2_U(q, i) + source.zw);
            if (apart(sA[i], bareAt(bareA, p)) || apart(sB[i], bareAt(bareB, p)))
                come |= 1u << i;
        }
    }
#endif
#endif
    [branch]
    if (FLOW_MOVED)
    {
        EACH op[i] = flowMoved(ab[i], cd[i], PIXEL2_F(f, i), PIXEL2_F(here, i));
    }
    else
    {
        EACH op[i] = flowOwn(ab[i], cd[i], PIXEL2_F(f, i), PIXEL2_F(here, i));
    }

    float2 v[4];
    EACH v[i] = UnpackHalf2x16(near[i]);
    const int4 codes = int4(near);
    [branch]
    if (max(max(codes.x, codes.y), max(codes.z, codes.w)) >= int(HOLE))
    {
        uint2 more[4];
        EACH more[i] = LoadMap1(PIXEL2_I(cell, i));
        EACH
        {
            if (CLOSER(near[i]))
                closerVector(near[i], more[i], PIXEL2_I(cell, i), PIXEL2_U(q, i), PIXEL2_F(here, i), v[i]);
        }
    }

#ifdef HUD
    // For the vectors' colors, with the interface here in w, and for the flow's, which the layer makes up for
    uint2 cleaning = uint2(0u, 0u);
#ifdef LAYER
    float2 so = float2(0.0f, 0.0f); // whether each warp's scene moves as the vectors say
#endif
    {
        const float2 middle = here.xy + 0.5f;
#ifdef LAYER
        const float2 older = TIME_RATIO * v[0] * MOVE;
        const float2 newer = -MOVE * v[0];
        so = float2(movesSo(middle, older, TIME_RATIO), movesSo(middle, newer, -1.0f));
        cleaning.x = packUnorm4x8(float4(cleaner(middle, older, newer, so), hudHere(middle)));
#else
        cleaning.x = packUnorm4x8(float4(cleaner(middle, TIME_RATIO * v[0] * MOVE, -MOVE * v[0]), hudHere(middle)));
#endif
#ifndef LAYER
        cleaning.y = packUnorm4x8(float4(cleaner(middle, op[0].xy / inverse.xy - here.xy, op[0].zw / inverse.zw - here.xy), 0.0f));
#endif
    }
#endif

    float3 s[4], o[4], m[4];
#ifdef HUD
    uint shown = 0u;
    [branch]
    if ((cleaning.x >> 24u) != 0u)
    {
        shown = packUnorm4x8(unpackUnorm4x8(cleaning.x).w * float4(
            hudUnchanged(sA[0], sB[0]),
            hudUnchanged(sA[1], sB[1]),
            hudUnchanged(sA[2], sB[2]),
            hudUnchanged(sA[3], sB[3])));
    }
#endif
    EACH { w[3][i] = weight(n, i, 3u); s[i] = BLEND(sA[i], sB[i], w[3][i]); }
    float2 turned[4]; // the pixels, each one where the straight line would have it
    EACH turned[i] = PIXEL2_F(here, i);
    [branch]
    if (TURN != 0u)
    {
        EACH
        {
            turned[i] += turnedBy(turned[i], -(1.0f + TURN_TIME) * MOVE * v[i]);
            op[i] += inverse * turnedBy(PIXEL2_F(here, i), op[i].zw / inverse.zw - op[i].xy / inverse.xy).xyxy;
        }
    }
    EACH mA[i] = movedA(turned[i], v[i]);
    EACH mB[i] = movedB(turned[i], v[i]);
    EACH oA[i] = warpA.SampleLevel(bilinear, op[i].xy, 0.0f).xyz;
    EACH oB[i] = warpB.SampleLevel(bilinear, op[i].zw, 0.0f).xyz;
    EACH
    {
        w[0][i] = weight(n, i, 0u);
        w[1][i] = weight(n, i, 1u);
        w[2][i] = weight(n, i, 2u);
        w[4][i] = weight(n, i, 4u);
    }

#ifdef HUD
    float3 color[4];
    float w0[4], w1[4];
    EACH { w0[i] = w[0][i]; w1[i] = w[1][i]; }
    EACH color[i] = BLEND(BLEND(mA[i], mB[i], w[0][i]), BLEND(oA[i], oB[i], w[2][i]), w[1][i]);
    [branch]
    if ((cleaning.x | cleaning.y) != 0u)
    {
        const float2 middle = here.xy + 0.5f;
        const float2 older = TIME_RATIO * v[0] * MOVE;
        const float2 newer = -MOVE * v[0];
        const float4 stays = hudStays(middle + (turned[0] - here.xy), older, newer,
            0.25f * (mA[0] + mA[1] + mA[2] + mA[3]),
            0.25f * (mB[0] + mB[1] + mB[2] + mB[3]));
        const float4 clean = unpackUnorm4x8(cleaning.x) * stays;
        const float4 cleanFlow = unpackUnorm4x8(cleaning.y) * stays;
        float3 now[4];
        EACH
        {
            w[0][i] = CLEANED(w[0][i], clean);
            w[2][i] = CLEANED(w[2][i], cleanFlow);
            w[1][i] = lerp(lerp(w[1][i], 0.0f, clean.z * (1.0f - cleanFlow.z)), 1.0f, cleanFlow.z * (1.0f - clean.z));
            now[i] = BLEND(mA[i], mB[i], w[0][i]);
            const float3 cleaned = BLEND(now[i], BLEND(oA[i], oB[i], w[2][i]), w[1][i]);
            color[i] = lerp(color[i], cleaned, hudStray(cleaned, color[i], sA[i], sB[i]));
        }
        [branch]
        if (shown != 0u)
        {
            const Behind behind = hudBehind(middle, older - newer);
            const float4 shownW = unpackUnorm4x8(shown);
            EACH w[4][i] *= 1.0f - shownW[i] * hudShown(behind, sA[i], sB[i], now[i]);
        }
    }
    EACH color[i] = BLEND(color[i], s[i], w[4][i]);
#ifdef LAYER
    {
        const float2 middle = here.xy + 0.5f;
        const float2 older = TIME_RATIO * v[0] * MOVE;
        const float2 newer = -MOVE * v[0];
        [branch]
        if (dot(older - newer, older - newer) > 4.0f && max(so.x, so.y) > 0.0f)
        {
            // The layers here first: hudApart has nothing to do where the interface isn't known or hides all the scene
            float4 hereA[4], hereB[4];
            EACH hereA[i] = loadLayerHalf4(hudLayerA, int2(PIXEL2_U(q, i)), hudLayerDims());
            EACH hereB[i] = loadLayerHalf4(hudLayerB, int2(PIXEL2_U(q, i)), hudLayerDims());
            const float4 k = float4(min(hereA[0].w, hereB[0].w), min(hereA[1].w, hereB[1].w), min(hereA[2].w, hereB[2].w), min(hereA[3].w, hereB[3].w));
            // Opaque, and not just the scene for one of the frames: as it's seen here, which the mask has only in part if it's thin
            EACH
            {
                if (k[i] > 0.0f && k[i] < 0.02f && max(hereA[i].w, hereB[i].w) < HudLayerNone)
                    color[i] = lerp(color[i], lerp(sA[i], sB[i], flowStep.w), HUD_LINEAR(0.2f, 0.1f, hudMost(abs(sA[i] - sB[i]))));
            }
            [branch]
            if (any(k >= float4(0.02f, 0.02f, 0.02f, 0.02f)))
            {
                // What it takes besides is 44 reads of buffers for the four pixels, where Delta-FG has 11 of textures
                const float regionA = hudRegion(middle + older);
                const float regionB = hudRegion(middle + newer);
                const float region = hudRegion(middle);
                float4 fromA[4], fromB[4];
                float2 hidden = float2(1.0f, 1.0f);
                EACH
                {
                    const float2 p = turned[i];
                    fromA[i] = sampleLayerHalf4Bilinear(hudLayerA, (p + TIME_RATIO * v[i] * MOVE) * INVERSE_SIZE, hudLayerDims());
                    fromB[i] = sampleLayerHalf4Bilinear(hudLayerB, (p - MOVE * v[i]) * INVERSE_SIZE, hudLayerDims());
                    hidden = min(hidden, float2(fromA[i].w, fromB[i].w));
                }
                // Where the interface hides one of them and the other is out of the screen, or doesn't move so, neither has the scene. Only
                // from near interface that is sure: a loose pixel of the scene that was lost isn't a copy
                const float2 none = HUD_LINEAR(0.6f, 0.35f, hidden) * (1.0f - so.yx) * HUD_LINEAR(0.7f, 0.8f, float2(regionA, regionB));
                const bool left = max(none.x, none.y) > 0.0f;
                // Many of the quads around the interface have nothing to do: there's none in any of these, or without it here both show the
                // same
                bool busy = left;
                EACH
                {
                    const float some = max(max(1.0f - k[i], hudMost(max(hereA[i].xyz, hereB[i].xyz))),
                        max(fromA[i].w > 0.0f ? 1.0f - fromA[i].w : 1.0f, fromB[i].w > 0.0f ? 1.0f - fromB[i].w : 1.0f));
                    busy = busy || (k[i] >= 0.02f && some > 0.02f && (k[i] <= HudLayerKnown || hudMost(abs(mA[i] - mB[i])) > 0.03f));
                }
                // Under a light that goes with the camera, the scene of one frame isn't as bright here as the other's. What is taken from
                // only one of them, because the other has interface there, would leave a darker or lighter hole of that shape. So it's given
                // by how much they differ around it, if that is about the same on every side
                float3 shade = float3(0.0f, 0.0f, 0.0f);
                [branch]
                if (light && ((min(hidden.x, hidden.y) < HudLayerKnown && max(hidden.x, hidden.y) >= HudLayerKnown) ||
                              any(float4(w0[0], w0[1], w0[2], w0[3]) != float4(w[0][0], w[0][1], w[0][2], w[0][3]))))
                {
                    const float beside = 9.0f; // pixels: farther than a small mark reaches
                    float3 sum = float3(0.0f, 0.0f, 0.0f);
                    float3 lo = float3(1.0f, 1.0f, 1.0f);
                    float3 hi = float3(-1.0f, -1.0f, -1.0f);
                    float count = 0.0f;
                    [unroll] for (int side = 0; side < 4; ++side)
                    {
                        const float2 to = (side < 2) ? float2(float(side * 2 - 1) * beside, 0.0f) : float2(0.0f, float(side * 2 - 5) * beside);
                        const float2 along = middle + (turned[0] - here.xy) + to;
                        const float2 pA = along + older;
                        const float2 pB = along + newer;
                        const float least = min(sampleLayerHalf4Bilinear(hudLayerA, pA * INVERSE_SIZE, hudLayerDims()).w,
                                                sampleLayerHalf4Bilinear(hudLayerB, pB * INVERSE_SIZE, hudLayerDims()).w);
                        const float3 differs = warpA.SampleLevel(bilinear, pA * inverse.xy, 0.0f).xyz - warpB.SampleLevel(bilinear, pB * inverse.zw, 0.0f).xyz;
                        if (least > HudLayerNone)
                        {
                            sum += differs;
                            count += 1.0f;
                            lo = min(lo, differs);
                            hi = max(hi, differs);
                        }
                    }
                    if (count > 1.5f)
                        shade = sum / count * HUD_LINEAR(0.06f, 0.04f, hudMost(hi - lo));
                    EACH color[i] = saturate(color[i] + (w0[i] - w[0][i]) * w[1][i] * w[4][i] * shade);
                }
                // The mask is wider than the interface. Where there's none by any of the four layers, XeFG's own color
                [branch]
                if (cleaning.x != 0u)
                {
                    EACH
                    {
                        if (min(min(hereA[i].w, hereB[i].w), min(fromA[i].w, fromB[i].w)) > HudLayerNone)
                            color[i] = BLEND(BLEND(BLEND(mA[i], mB[i], w0[i]), BLEND(oA[i], oB[i], w[2][i]), w1[i]), s[i], weight(n, i, 4u));
                    }
                }
                [branch]
                if (busy)
                {
                    // Instead of a copy of the interface, what the two frames show here, from one to the other little by little. Not where
                    // their interface isn't alike
                    [branch]
                    if (left)
                    {
                        EACH
                        {
                            if (k[i] >= 0.02f)
                            {
                                const float3 still = lerp(sA[i], sB[i], flowStep.w);
                                const float2 gone = none * hudAlike(hereA[i], hereB[i], sA[i], sB[i]);
                                const float3 used = w[4][i] * float3(w[1][i] * float2(w[0][i], 1.0f - w[0][i]), 1.0f - w[1][i]) *
                                    float3(gone, max(gone.x, gone.y));
                                color[i] = saturate(color[i] + used.x * (still - mA[i]) + used.y * (still - mB[i]) +
                                    used.z * (still - BLEND(oA[i], oB[i], w[2][i])));
                            }
                        }
                    }
                    EACH
                    {
                        Layered l;
                        l.here[0] = hereA[i];
                        l.here[1] = hereB[i];
                        l.from[0] = fromA[i];
                        l.from[1] = fromB[i];
                        color[i] = hudApart(l, shade, moves, so, region, regionA, regionB, mA[i], mB[i], sA[i], sB[i], w0[i],
                            BLEND(oA[i], oB[i], w[2][i]),
                            lerp(1.0f, w1[i], HUD_LINEAR(0.2f, 0.1f, hudMost(abs(oA[i] - oB[i])))),
                            color[i]);
                    }
                }
            }
        }
    }
#endif
    EACH image[origin.xy + PIXEL2_U(q, i)] = float4(color[i], 1.0f);
#else
#ifdef BARE
    float3 hA[4], hB[4]; // the pictures without interface, unmoved
#if defined(MARKS) || defined(READS) // as the shown ones
    hA = sA;
    hB = sB;
#elif defined(MADE)
    float has[4];
    EACH
    {
        const float4 a = bareAt4(bareA, int2(PIXEL2_U(q, i) + source.zw));
        const float4 b = bareAt4(bareB, int2(PIXEL2_U(q, i) + source.zw));
        hA[i] = a.xyz;
        hB[i] = b.xyz;
        has[i] = min(a.w, b.w);
    }
#else
    EACH hA[i] = bareAt(bareA, int2(PIXEL2_U(q, i) + source.zw));
    EACH hB[i] = bareAt(bareB, int2(PIXEL2_U(q, i) + source.zw));
#endif
#if defined(MARKS) || defined(READS)
    Quad quad = (Quad)0;
    quad.later = flowStep.w;
#else
    const Quad quad = quadOf(float2(q.xy) + 1.0f, blurred, moves, light, sA, sB, hA, hB);
#endif
#ifdef DRAWN
    {
        // Where the pixels read from, for the four at once
        float4 first = float4(1e9f, 1e9f, 1e9f, 1e9f);
        float4 last = -first;
        float4 firstFlow = first;
        float4 lastFlow = last;
        EACH
        {
            const float4 from = float4(turned[i] + (flowStep.w / (1.0f - flowStep.w)) * v[i] * MOVE, turned[i] - MOVE * v[i]);
            const float4 way = op[i] * float4(limit.xyxy);
            first = min(first, from);
            last = max(last, from);
            firstFlow = min(firstFlow, way);
            lastFlow = max(lastFlow, way);
        }
        lines = coversOfFour(first.xy, last.xy) | (coversOfFour(first.zw, last.zw) << 8u) | (coversOfFour(firstFlow.xy, lastFlow.xy) << 16u) |
            (coversOfFour(firstFlow.zw, lastFlow.zw) << 24u);
        marks = coversOfFour(PIXEL2_F(here, 0u) + float2(source.zw), PIXEL2_F(here, 3u) + float2(source.zw)) << 8u;
    }
#endif
#endif
    EACH
    {
        m[i] = BLEND(mA[i], mB[i], w[0][i]);
        o[i] = BLEND(oA[i], oB[i], w[2][i]);
        const float3 c = BLEND(m[i], o[i], w[1][i]);
#ifdef BARE
        const float2 p = PIXEL2_F(here, i);
        const float4 moved = float4(turned[i] + (flowStep.w / (1.0f - flowStep.w)) * v[i] * MOVE, turned[i] - MOVE * v[i]) * inverse;
        const float weights[5] = { w[0][i], w[1][i], w[2][i], w[3][i], w[4][i] };
#ifdef READS
        comes = ((come >> i) & 1u) != 0u;
#elif defined(MADE)
        behindHas = has[i];
#endif
        const float3 xefg = BLEND(c, s[i], w[4][i]);
#ifdef DRAWN
        ofFour = i;
#endif
#ifdef SWAY
        const float3 shown = hudSway(quad, p + float2(source.zw), moved, op[i], hA[i], hB[i],
            sA[i], sB[i], mA[i], mB[i], oA[i], oB[i], weights, xefg);
#elif defined(MARKS)
        float3 shown = xefg;
        [branch] if ((lines | marks) != 0u)
            shown = hudBare(quad, moved, op[i], hA[i], hB[i], sA[i], sB[i], mA[i], mB[i], oA[i], oB[i], weights, xefg);
#else
        float3 shown = hudBare(quad, moved, op[i], hA[i], hB[i], sA[i], sB[i], mA[i], mB[i], oA[i], oB[i], weights, xefg);
#endif
#ifdef DRAWN
        const int2 pixel = int2(PIXEL2_U(q, i) + source.zw);
        [branch] if (((marks >> i) & 0x4000000u) != 0u)
            shown = drawnOver(shown, xefg, sA[i], sB[i], lineOf(pixel, (marks >> (8u + 2u * i)) & 3u), pixel, MOVE * v[i] / (1.0f - flowStep.w));
#endif
        image[origin.xy + PIXEL2_U(q, i)] = float4(shown, 1.0f);
#else
        image[origin.xy + PIXEL2_U(q, i)] = float4(BLEND(c, s[i], w[4][i]), 1.0f);
#endif
    }
#endif
}
