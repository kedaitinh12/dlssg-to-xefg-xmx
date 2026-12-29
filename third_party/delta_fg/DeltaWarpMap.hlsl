// SPDX-License-Identifier: GPL-3.0-or-later
// Based on Valarck82/Delta-FG Build 63/64 (kernels/DeltaWarpMap.comp).
// W1d D3D12 map-based warp shader (cs_6_4): computes U-Net input u0 without writing u1..u4.
// Compile twice: default (SDR) -> D12WarpMap.dxil, -DHDR -> D12WarpMapHdr.dxil.
// -DMODEL16: for the warps of XeFG's model 16. Their flow is the one that DeltaFlowMap.hlsl leaves, and the network takes one input more,
// whether anything landed on the flow's cell that is nearest to the pixel. The rest is the same as model 18's.

cbuffer WarpMapParams : register(b6)
{
    uint4 rect;        // b6[7]
    float4 inverse;    // of the two frames' sizes
    float4 flowStep;   // last pixel of the flow's frame (MODEL16: its size), the flow's scale, t
    uint4 flowLast;    // last flow cell, cells in a row
    float4 size;       // b6[2]
    float4 cells;      // of the motion vectors, b6[6].zw
    float4 motionScale;// b6[5]
    int4 motionOrigin; // b6[8].xy, cells again
    uint4 pad0[6];     // never a scalar array here: each element takes 16 bytes
    uint turn;         // word 56, DeltaTurn.hlsli
    uint pad2;
    uint edge;         // word 58, SHARP_EDGE
    uint pad3;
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

#ifdef MODEL16
ByteAddressBuffer fd : register(t17); // two floats in a cell, in cells at the time of the frame. The first one's last bit: it landed
#else
ByteAddressBuffer fd : register(t0);
#endif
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
#define SHARP_EDGE edge
#include "DeltaMotionMap.hlsli"
#define TURN turn
#define TURN_TIME (flowStep.w / (1.0f - flowStep.w))
#include "DeltaTurn.hlsli"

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
#ifdef MODEL16
    const precise float4 fp = max(mad((float2(flowLast.xy + 1u) / flowStep.xy).xyxy, here, float4(-0.5f, -0.5f, -0.5f, -0.5f)), float4(0.0f, 0.0f, 0.0f, 0.0f));
#else
    const float4 fp = (float2(flowLast.xy) / flowStep.xy).xyxy * at;
#endif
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
#ifdef MODEL16
    uint flowMask = 0u;
    const float2 cellSize = float2(asuint(size.xy)) / float2(flowLast.xy + 1u);
    const float later = (1.0f - flowStep.w) / flowStep.w;
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        const float2 w = PIXEL2_F(f, i);
        const float2 g = 1.0f - w;
        const float4 share = float4(g.y * g.x, g.y * w.x, g.x * w.y, w.y * w.x);
        const float2 flow = ((asfloat(ab[i].xy) * share.x + asfloat(ab[i].zw) * share.y) + asfloat(cd[i].xy) * share.z) + asfloat(cd[i].zw) * share.w;
        const precise float2 older = mad(-cellSize, flow, PIXEL2_F(here, i));
        const precise float2 newer = mad(later * flow, cellSize, PIXEL2_F(here, i));
        op[i] = inverse * float4(older, newer);
        // The nearest cell: the first one of the largest share
        uint landed = ab[i].x;
        float most = share.x;
        if (share.y > most) { most = share.y; landed = ab[i].z; }
        if (share.z > most) { most = share.z; landed = cd[i].x; }
        if (share.w > most) landed = cd[i].z;
        flowMask |= (landed & 1u) != 0u ? 255u << (8u * i) : 0u;
    }
#else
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
#endif

    int4 found[4];
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        [unroll]
        for (uint j = 0u; j < 4u; ++j)
        {
            const int f12 = (int(total(W[48u + i][j])) - 512) * 127;
            found[i][j] = f12;
#ifdef MODEL16
            sums[i][j] = f12;
#else
            const int f19 = (int(total(W[76u + i][j])) - 512) << 7;
            sums[i][j] = f12 - f19;
#endif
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

    float2 turned[4]; // the pixels, each one where the straight line would have it
    [unroll] for (uint i = 0u; i < 4u; ++i) turned[i] = PIXEL2_F(here, i);
    [branch]
    if (TURN != 0u)
    {
        [unroll] for (uint i = 0u; i < 4u; ++i)
        {
            turned[i] += turnedBy(turned[i], -(1.0f + TURN_TIME) * MOVE * v[i]);
            op[i] += inverse * turnedBy(PIXEL2_F(here, i), op[i].zw / inverse.zw - op[i].xy / inverse.xy).xyxy;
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
#ifndef MODEL16
    addColor(6u, oA);
    addColor(9u, oB);
#endif

    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        mA[i] = movedA(turned[i], v[i]);
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        mB[i] = movedB(turned[i], v[i]);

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
#ifdef MODEL16
                oA[i] = float3(0.0f, 0.0f, 0.0f);
                oB[i] = float3(0.0f, 0.0f, 0.0f);
#endif
            }
        }
    }
#ifdef MODEL16
    addColor(6u, oA);
    addColor(9u, oB);
    add(19u, flowMask ^ 0x80808080u);
#endif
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
