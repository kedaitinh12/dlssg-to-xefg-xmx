// SPDX-License-Identifier: GPL-3.0-or-later
// Based on Valarck82/Delta-FG Build 63/64/71 (kernels/DeltaCompositionQuads.comp) + W1c r3 GPU divisions.
// W1d D3D12 2x2 quad composition shader (cs_6_4) -> D12ComposeQuads.dxil (+ Tier 4 LIST/HUD/LAYER variants).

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
    uint4 pad0[3]; // never a scalar array here: each element takes 16 bytes
    uint mapStride;    // word 60
    uint mapRows;      // word 61
    uint2 pad1;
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
SamplerState bilinear : register(s0);

#define INVERSE_SIZE size.zw
#define CELLS motionOrigin.zw
#define MOTION_SCALE motionScale.xy
#define MOTION_ORIGIN motionOrigin.xy
#define MOVE cells.zw
#define MAP_STRIDE mapStride
#define MAP_ROWS mapRows
#define DELTA_MOTION_MAP_READER
#include "DeltaMotionMap.hlsli"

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

#ifdef LIST
[RootSignature(DELTA_OPTICAL_HUD_COMPOSE_ROOT_SIG)]
#ifdef COMPOSE_WAVE
[WaveSize(COMPOSE_WAVE)]
#endif
[numthreads(8, 8, 1)]
void main(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID)
{
    uint2 tile = uint2(0u, 0u);
    if (!takeTile(listsRead, limit.xy, LIST, groupId.xy, tile))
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
    const float4 fp = (float2(flowLast.xy) / flowStep.xy).xyxy * at;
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
    EACH
    {
        const float2 l = PIXEL2_F(f, i);
        const float2 g = 1.0f - l;
        const float4 flow =
            ((float4(UnpackHalf2x16(ab[i].z), UnpackHalf2x16(ab[i].w)) * (g.y * l.x) +
              float4(UnpackHalf2x16(ab[i].x), UnpackHalf2x16(ab[i].y)) * (g.y * g.x)) +
             float4(UnpackHalf2x16(cd[i].x), UnpackHalf2x16(cd[i].y)) * (g.x * l.y)) +
            float4(UnpackHalf2x16(cd[i].z), UnpackHalf2x16(cd[i].w)) * (l.y * l.x);
        op[i] = inverse * (flowStep.z * flow + PIXEL2_F(here, i).xyxy);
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
        cleaning.y = packUnorm4x8(float4(cleaner(middle, op[0].xy / inverse.xy - here.xy, op[0].zw / inverse.zw - here.xy), 0.0f));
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
    EACH mA[i] = movedA(PIXEL2_F(here, i), v[i]);
    EACH mB[i] = movedB(PIXEL2_F(here, i), v[i]);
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
        const float4 stays = hudStays(middle, older, newer,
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
            // The layers here first: hudApart has nothing to do where the interface isn't known or hides all the scene.
            // What it takes besides is 56 reads of buffers for the four pixels, where Delta-FG has 14 of textures
            float4 hereA[4], hereB[4];
            EACH hereA[i] = loadLayerHalf4(hudLayerA, int2(PIXEL2_U(q, i)), hudLayerDims());
            EACH hereB[i] = loadLayerHalf4(hudLayerB, int2(PIXEL2_U(q, i)), hudLayerDims());
            const float4 k = float4(min(hereA[0].w, hereB[0].w), min(hereA[1].w, hereB[1].w), min(hereA[2].w, hereB[2].w), min(hereA[3].w, hereB[3].w));
            [branch]
            if (!all(k < float4(0.02f, 0.02f, 0.02f, 0.02f)))
            {
                const float2 regionA = hudRegion(middle + older);
                const float2 regionB = hudRegion(middle + newer);
                const float2 region = hudRegion(middle);
                EACH
                {
                    const float2 p = PIXEL2_F(here, i);
                    const float2 pA = p + TIME_RATIO * v[i] * MOVE;
                    const float2 pB = p - MOVE * v[i];
                    Layered l;
                    l.here[0] = hereA[i];
                    l.here[1] = hereB[i];
                    l.from[0] = sampleLayerHalf4Bilinear(hudLayerA, pA * INVERSE_SIZE, hudLayerDims());
                    l.from[1] = sampleLayerHalf4Bilinear(hudLayerB, pB * INVERSE_SIZE, hudLayerDims());
                    color[i] = hudApart(l, so, region, regionA, regionB, mA[i], mB[i], sA[i], sB[i], w0[i],
                        BLEND(oA[i], oB[i], w[2][i]),
                        lerp(1.0f, w1[i], HUD_LINEAR(0.2f, 0.1f, hudMost(abs(oA[i] - oB[i])))),
                        color[i]);
                }
            }
        }
    }
#endif
    EACH image[origin.xy + PIXEL2_U(q, i)] = float4(color[i], 1.0f);
#else
    EACH
    {
        m[i] = BLEND(mA[i], mB[i], w[0][i]);
        o[i] = BLEND(oA[i], oB[i], w[2][i]);
        const float3 c = BLEND(m[i], o[i], w[1][i]);
        image[origin.xy + PIXEL2_U(q, i)] = float4(BLEND(c, s[i], w[4][i]), 1.0f);
    }
#endif
}
