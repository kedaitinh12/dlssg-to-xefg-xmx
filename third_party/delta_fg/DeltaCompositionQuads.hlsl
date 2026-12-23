// SPDX-License-Identifier: GPL-3.0-or-later
// Based on Valarck82/Delta-FG Build 63/64 (kernels/DeltaCompositionQuads.comp) + W1c r3 GPU divisions.
// W1d D3D12 2x2 quad composition shader (cs_6_4) -> D12ComposeQuads.dxil.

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

[RootSignature(DELTA_OPTICAL_COMPOSE_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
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

    float3 s[4], o[4], m[4];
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
    EACH
    {
        m[i] = BLEND(mA[i], mB[i], w[0][i]);
        o[i] = BLEND(oA[i], oB[i], w[2][i]);
        const float3 c = BLEND(m[i], o[i], w[1][i]);
        image[origin.xy + PIXEL2_U(q, i)] = float4(BLEND(c, s[i], w[4][i]), 1.0f);
    }
}
