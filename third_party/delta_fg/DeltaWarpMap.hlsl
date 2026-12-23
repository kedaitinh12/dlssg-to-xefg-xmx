// SPDX-License-Identifier: GPL-3.0-or-later
// Based on Valarck82/Delta-FG Build 63/64 (kernels/DeltaWarpMap.comp).
// W1d D3D12 map-based warp shader (cs_6_4): computes U-Net input u0 without writing u1..u4.
// Compile twice: default (SDR) -> D12WarpMap.dxil, -DHDR -> D12WarpMapHdr.dxil.

cbuffer WarpMapParams : register(b6)
{
    uint4 rect;        // b6[7]
    float4 inverse;    // of the two frames' sizes
    float4 flowStep;   // last pixel of the flow's frame, the flow's scale, t
    uint4 flowLast;    // last flow cell, cells in a row
    float4 size;       // b6[2]
    float4 cells;      // of the motion vectors, b6[6].zw
    float4 motionScale;// b6[5]
    int4 motionOrigin; // b6[8].xy, cells again
    uint4 pad0[7];     // never a scalar array here: each element takes 16 bytes
    uint mapStride;    // word 60
    uint mapRows;      // word 61
    uint2 pad1;
};

cbuffer PackedConvolutionWeights : register(b2)
{
    uint4 W[80];
};

cbuffer ScaleCoefficients : register(b3)
{
    float4 scale[4];
};

cbuffer BiasCoefficients : register(b4)
{
    float4 bias[4];
};

ByteAddressBuffer fd : register(t0);
Texture2D<float4> frameA : register(t2);
Texture2D<float4> frameB : register(t3);
Texture2D<float2> motion : register(t4);
Texture2D<float> noise : register(t6);
RWTexture2DArray<uint4> netIn : register(u0);
RWByteAddressBuffer map0 : register(u10);
RWByteAddressBuffer map1 : register(u11);
SamplerState smp : register(s0);

#define INVERSE_SIZE size.zw
#define CELLS motionOrigin.zw
#define MOTION_SCALE motionScale.xy
#define MOTION_ORIGIN motionOrigin.xy
#define MOVE cells.zw
#define MAP_STRIDE mapStride
#define MAP_ROWS mapRows
#define DELTA_MOTION_MAP_READER
#include "DeltaMotionMap.hlsli"

#ifdef HDR
float3 network(float3 c)
{
    const float3 e = exp2(log2(c) * 0.0126833133399486541748046875f);
    return min(exp2(log2(max(e - 0.8359375f, 0.0f) / (18.8515625f - e * 18.6875f)) * 2.8533611297607421875f) * 4.589730739593505859375f, 1.0f);
}
#else
#define network(c) (c)
#endif

static float back;
float3 movedA(float2 here, float2 v) { return frameA.SampleLevel(smp, (here + back * v * MOVE) * inverse.xy, 0.0f).xyz; }
float3 movedB(float2 here, float2 v) { return frameB.SampleLevel(smp, (here - MOVE * v) * inverse.zw, 0.0f).xyz; }

#define JOIN(a, b, c) ((a) | (((b) & 255u) << 8u) | (((c) & 255u) << 16u))

static int4 sums[4];

void add(uint channel, uint v)
{
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        [unroll]
        for (uint j = 0u; j < 4u; ++j)
            sums[i][j] = dot4add_i8packed(v, W[channel * 4u + i][j], sums[i][j]);
    }
}

// Sum of a word's 4 signed bytes, plus 512 (Delta-FG Build 63)
uint total(uint w)
{
    w ^= 0x80808080u;
    w = (w & 0xFF00FFu) + ((w >> 8u) & 0xFF00FFu);
    return (w + (w >> 16u)) & 0xFFFFu;
}

uint3 bytes(float3 c) { return uint3(network(c) * 255.0f); }

void addColor(uint channel, float3 c[4])
{
    const uint3 a = bytes(c[0]);
    const uint3 b = bytes(c[1]);
    const uint3 d = bytes(c[2]);
    const uint3 e = bytes(c[3]);
    [unroll]
    for (uint j = 0u; j < 3u; ++j)
        add(channel + j, JOIN(a[j], b[j], d[j]) ^ ((e[j] & 255u) << 24u) ^ 0x80808080u);
}

[RootSignature(DELTA_OPTICAL_WARP_ROOT_SIG)]
[numthreads(8, 16, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const uint2 id = dispatchThreadId.xy;
    if ((id.x >= rect.x && id.x < rect.z) || (id.y >= rect.y && id.y < rect.w))
    {
        netIn[uint3(id, 0u)] = uint4(0u, 0u, 0u, 0u);
        return;
    }
    if (id.x >= rect.z || id.y >= rect.w)
        return;

    const uint4 q = id.xyxy * 2u + uint4(0u, 0u, 1u, 1u);
    const float4 at = float4(q);
    const float4 here = at + 0.5f;
    const float4 fp = (float2(flowLast.xy) / flowStep.xy).xyxy * at;
    back = flowStep.w / (1.0f - flowStep.w);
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

    uint4 near = uint4(0u, 0u, 0u, 0u);
    uint4 ab[4];
    uint4 cd[4];
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        near[i] = LoadMap0(PIXEL2_I(cell, i));
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        const uint ia = (r0[i >> 1u] + f0[PX(i)]) * 2u;
        const uint ic = (r1[i >> 1u] + f0[PX(i)]) * 2u;
        ab[i] = fd.Load4(ia * 4u);
        cd[i] = fd.Load4(ic * 4u);
    }

    float4 op[4];
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        const float2 w = PIXEL2_F(f, i);
        const float2 g = 1.0f - w;
        const float4 flow =
            ((float4(UnpackHalf2x16(ab[i].z), UnpackHalf2x16(ab[i].w)) * (g.y * w.x) +
              float4(UnpackHalf2x16(ab[i].x), UnpackHalf2x16(ab[i].y)) * (g.y * g.x)) +
             float4(UnpackHalf2x16(cd[i].x), UnpackHalf2x16(cd[i].y)) * (g.x * w.y)) +
            float4(UnpackHalf2x16(cd[i].z), UnpackHalf2x16(cd[i].w)) * (w.y * w.x);
        op[i] = inverse * (flowStep.z * flow + PIXEL2_F(here, i).xyxy);
    }

    int4 found[4];
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        [unroll]
        for (uint j = 0u; j < 4u; ++j)
        {
            const int f12 = (int(total(W[48u + i][j])) - 512) * 127;
            const int f19 = (int(total(W[76u + i][j])) - 512) << 7;
            found[i][j] = f12;
            sums[i][j] = f12 - f19;
        }
    }

    float2 v[4];
    uint mask = 0xFFFFFFFFu;
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        v[i] = UnpackHalf2x16(near[i]);
    const int4 codes = int4(near);
    [branch]
    if (max(max(codes.x, codes.y), max(codes.z, codes.w)) >= int(HOLE))
    {
        uint2 more[4];
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
            more[i] = LoadMap1(PIXEL2_I(cell, i));
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            if (CLOSER(near[i]) && closerVector(near[i], more[i], PIXEL2_I(cell, i), PIXEL2_U(q, i), PIXEL2_F(here, i), v[i]) == 0.0f)
                mask &= ~(255u << (8u * i));
        }
    }

    float3 stillA[4], stillB[4], mA[4], mB[4], oA[4], oB[4];
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        stillA[i] = frameA.Load(int3(int2(PIXEL2_U(q, i)), 0)).xyz;
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        stillB[i] = frameB.Load(int3(int2(PIXEL2_U(q, i)), 0)).xyz;
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        oA[i] = frameA.SampleLevel(smp, op[i].xy, 0.0f).xyz;
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        oB[i] = frameB.SampleLevel(smp, op[i].zw, 0.0f).xyz;
    addColor(13u, stillA);
    addColor(16u, stillB);
    addColor(6u, oA);
    addColor(9u, oB);

    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        mA[i] = movedA(PIXEL2_F(here, i), v[i]);
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        mB[i] = movedB(PIXEL2_F(here, i), v[i]);

    const uint2 outSz = asuint(size.xy);
    [branch]
    if (((outSz.x | outSz.y) & 1u) != 0u)
    {
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            if (any(PIXEL2_U(q, i) >= outSz))
            {
                mA[i] = float3(0.0f, 0.0f, 0.0f);
                mB[i] = float3(0.0f, 0.0f, 0.0f);
            }
        }
    }
    addColor(0u, mA);
    addColor(3u, mB);
    [branch]
    if (mask != 0xFFFFFFFFu)
    {
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
            sums[i] -= found[i];
        add(12u, mask ^ 0x80808080u);
    }

    uint4 o;
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        const uint4 b = uint4(clamp(scale[i] * float4(sums[i]) + bias[i], 0.0f, 127.0f));
        o[i] = JOIN(b.x, b.y, b.z) | ((b.w & 255u) << 24u);
    }
    netIn[uint3(id, 0u)] = o;
}
