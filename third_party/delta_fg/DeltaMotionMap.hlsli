// SPDX-License-Identifier: GPL-3.0-or-later
// Based on Valarck82/Delta-FG Build 64 (kernels/DeltaMotionMap.glsl).
// Shared motion-map helpers for D3D12 OpticalCompose (W1d).
// Includer must declare:
//   RWByteAddressBuffer map0 : register(u10);
//   RWByteAddressBuffer map1 : register(u11);
//   Texture2D<float2> motion;
//   Texture2D<float> noise;
// and define INVERSE_SIZE, CELLS, MOTION_SCALE, MOTION_ORIGIN, MOVE, MAP_STRIDE, MAP_ROWS, SHARP_EDGE.
#ifndef DELTA_MOTION_MAP_HLSLI
#define DELTA_MOTION_MAP_HLSLI

// The tables are XeFG's own descriptors, in its warp's and its composition's order. Its warps of model 16 have one more in the first table,
// so what comes after t8 there (u0) has a table of its own. t17: the optical flow as XeFG's model 18 has it, 4 halves in a cell. Of model 16
// it's DeltaFlowMap.hlsl's, which no descriptor of XeFG's is of: both by address

#define DELTA_OPTICAL_WARP_ROOT_SIG \
    "RootFlags(0)," \
    "DescriptorTable(" \
        "SRV(t0, numDescriptors=1, space=0, flags=DATA_VOLATILE)," \
        "SRV(t8, numDescriptors=1, space=0, flags=DATA_VOLATILE))," \
    "DescriptorTable(SRV(t2, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t3, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t4, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t5, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(" \
        "CBV(b1, numDescriptors=1, space=0, flags=0)," \
        "CBV(b2, numDescriptors=1, space=0, flags=0)," \
        "CBV(b3, numDescriptors=1, space=0, flags=0)," \
        "CBV(b4, numDescriptors=1, space=0, flags=0)," \
        "SRV(t6, numDescriptors=1, space=0, flags=0))," \
    "CBV(b6, space=0, flags=DATA_VOLATILE)," \
    "UAV(u10, space=0, flags=DATA_VOLATILE)," \
    "UAV(u11, space=0, flags=DATA_VOLATILE)," \
    "DescriptorTable(UAV(u0, numDescriptors=1, space=0, flags=0))," \
    "SRV(t17, space=0, flags=DATA_VOLATILE)," \
    "StaticSampler(s0," \
        "filter=FILTER_MIN_MAG_MIP_LINEAR," \
        "addressU=TEXTURE_ADDRESS_CLAMP," \
        "addressV=TEXTURE_ADDRESS_CLAMP," \
        "addressW=TEXTURE_ADDRESS_WRAP," \
        "mipLODBias=0.0f," \
        "maxAnisotropy=16," \
        "comparisonFunc=COMPARISON_LESS_EQUAL," \
        "borderColor=STATIC_BORDER_COLOR_OPAQUE_WHITE," \
        "minLOD=0.0f," \
        "maxLOD=3.402823466e+38f)"

#define DELTA_OPTICAL_COMPOSE_ROOT_SIG \
    "RootFlags(0)," \
    "DescriptorTable(SRV(t0, numDescriptors=5, space=0, flags=0))," \
    "DescriptorTable(SRV(t5, numDescriptors=3, space=0, flags=0))," \
    "DescriptorTable(UAV(u0, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t8, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t9, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t10, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t11, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t12, numDescriptors=1, space=0, flags=0))," \
    "SRV(t17, space=0, flags=DATA_VOLATILE)," \
    "DescriptorTable(SRV(t20, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t21, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t29, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t31, numDescriptors=1, space=0, offset=4, flags=0))," \
    "CBV(b0, space=0, flags=DATA_VOLATILE)," \
    "UAV(u10, space=0, flags=DATA_VOLATILE)," \
    "UAV(u11, space=0, flags=DATA_VOLATILE)," \
    "StaticSampler(s0," \
        "filter=FILTER_MIN_MAG_MIP_LINEAR," \
        "addressU=TEXTURE_ADDRESS_CLAMP," \
        "addressV=TEXTURE_ADDRESS_CLAMP," \
        "addressW=TEXTURE_ADDRESS_WRAP," \
        "mipLODBias=0.0f," \
        "maxAnisotropy=16," \
        "comparisonFunc=COMPARISON_LESS_EQUAL," \
        "borderColor=STATIC_BORDER_COLOR_OPAQUE_WHITE," \
        "minLOD=0.0f," \
        "maxLOD=3.402823466e+38f)"

#define DELTA_OPTICAL_SPLAT_ROOT_SIG \
    "RootFlags(0)," \
    "DescriptorTable(SRV(t0, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t1, numDescriptors=1, space=0, flags=0))," \
    "RootConstants(num32BitConstants=12, b0, space=0)," \
    "UAV(u12, space=0, flags=DATA_VOLATILE)"

#define DELTA_OPTICAL_WARP2_ROOT_SIG \
    "RootFlags(0)," \
    "DescriptorTable(" \
        "SRV(t0, numDescriptors=1, space=0, flags=DATA_VOLATILE)," \
        "SRV(t8, numDescriptors=1, space=0, flags=DATA_VOLATILE))," \
    "DescriptorTable(SRV(t2, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t3, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t4, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t5, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(" \
        "CBV(b1, numDescriptors=1, space=0, flags=0)," \
        "CBV(b2, numDescriptors=1, space=0, flags=0)," \
        "CBV(b3, numDescriptors=1, space=0, flags=0)," \
        "CBV(b4, numDescriptors=1, space=0, flags=0)," \
        "SRV(t6, numDescriptors=1, space=0, flags=0))," \
    "CBV(b6, space=0, flags=DATA_VOLATILE)," \
    "UAV(u10, space=0, flags=DATA_VOLATILE)," \
    "UAV(u11, space=0, flags=DATA_VOLATILE)," \
    "UAV(u12, space=0, flags=DATA_VOLATILE)," \
    "UAV(u13, space=0, flags=DATA_VOLATILE)," \
    "UAV(u14, space=0, flags=DATA_VOLATILE)," \
    "UAV(u15, space=0, flags=DATA_VOLATILE)," \
    "UAV(u16, space=0, flags=DATA_VOLATILE)," \
    "UAV(u17, space=0, flags=DATA_VOLATILE)," \
    "UAV(u18, space=0, flags=DATA_VOLATILE)," \
    "UAV(u19, space=0, flags=DATA_VOLATILE)," \
    "UAV(u20, space=0, flags=DATA_VOLATILE)," \
    "UAV(u21, space=0, flags=DATA_VOLATILE)," \
    "UAV(u22, space=0, flags=DATA_VOLATILE)," \
    "UAV(u23, space=0, flags=DATA_VOLATILE)," \
    "StaticSampler(s0," \
        "filter=FILTER_MIN_MAG_MIP_LINEAR," \
        "addressU=TEXTURE_ADDRESS_CLAMP," \
        "addressV=TEXTURE_ADDRESS_CLAMP," \
        "addressW=TEXTURE_ADDRESS_WRAP," \
        "mipLODBias=0.0f," \
        "maxAnisotropy=16," \
        "comparisonFunc=COMPARISON_LESS_EQUAL," \
        "borderColor=STATIC_BORDER_COLOR_OPAQUE_WHITE," \
        "minLOD=0.0f," \
        "maxLOD=3.402823466e+38f)"

// The splat that Sharper motion reads: this mod's own, of a column for each vector, or XeFG's
#define DELTA_SPLAT_COLUMNS "UAV(u12, space=0, flags=DATA_VOLATILE),"
#define DELTA_SPLAT_XEFG "SRV(t33, space=0, flags=DATA_VOLATILE),"

#define DELTA_OPTICAL_COMPOSE2_ROOT_SIG_WITH(SPLAT) \
    "RootFlags(0)," \
    "DescriptorTable(SRV(t0, numDescriptors=5, space=0, flags=0))," \
    "DescriptorTable(SRV(t5, numDescriptors=3, space=0, flags=0))," \
    "DescriptorTable(UAV(u0, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t8, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t9, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t10, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t11, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t12, numDescriptors=1, space=0, flags=0))," \
    "SRV(t17, space=0, flags=DATA_VOLATILE)," \
    "DescriptorTable(SRV(t20, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t21, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t29, numDescriptors=1, space=0, flags=0))," \
    "DescriptorTable(SRV(t31, numDescriptors=1, space=0, offset=4, flags=0))," \
    "CBV(b0, space=0, flags=DATA_VOLATILE)," \
    "UAV(u10, space=0, flags=DATA_VOLATILE)," \
    "UAV(u11, space=0, flags=DATA_VOLATILE)," \
    SPLAT \
    "UAV(u13, space=0, flags=DATA_VOLATILE)," \
    "UAV(u14, space=0, flags=DATA_VOLATILE)," \
    "UAV(u15, space=0, flags=DATA_VOLATILE)," \
    "UAV(u16, space=0, flags=DATA_VOLATILE)," \
    "UAV(u17, space=0, flags=DATA_VOLATILE)," \
    "StaticSampler(s0," \
        "filter=FILTER_MIN_MAG_MIP_LINEAR," \
        "addressU=TEXTURE_ADDRESS_CLAMP," \
        "addressV=TEXTURE_ADDRESS_CLAMP," \
        "addressW=TEXTURE_ADDRESS_WRAP," \
        "mipLODBias=0.0f," \
        "maxAnisotropy=16," \
        "comparisonFunc=COMPARISON_LESS_EQUAL," \
        "borderColor=STATIC_BORDER_COLOR_OPAQUE_WHITE," \
        "minLOD=0.0f," \
        "maxLOD=3.402823466e+38f)"
#define DELTA_OPTICAL_COMPOSE2_ROOT_SIG DELTA_OPTICAL_COMPOSE2_ROOT_SIG_WITH(DELTA_SPLAT_COLUMNS)

#define BORDER 0x7FFF7FFFu
#define HOLE 0x7FFE7FFFu
#define CLOSER(near) (int(near) >= int(HOLE))

float2 UnpackHalf2x16(uint v)
{
    return float2(f16tof32(v), f16tof32(v >> 16u));
}

uint MapIndexClamped(int2 cell, uint stride, uint rows)
{
    const int2 clamped = clamp(cell, int2(0, 0), int2(int(stride) - 1, int(rows) - 1));
    return uint(clamped.y) * stride + uint(clamped.x);
}

#ifdef DELTA_MOTION_MAP_READER
uint LoadMap0(int2 cell)
{
    return map0.Load(MapIndexClamped(cell, MAP_STRIDE, MAP_ROWS) * 4u);
}

uint2 LoadMap1(int2 cell)
{
    return map1.Load2(MapIndexClamped(cell, MAP_STRIDE, MAP_ROWS) * 8u);
}

// From which step on a pixel near the picture's edge drops its vector. SHARP_EDGE, the includer's: not 0 where only the ones that point past the edge
// are dropped (src/SharperEdge.h)
float edgeStep(int2 at)
{
    return SHARP_EDGE != 0u ? 1.0f / 255.0f : noise.Load(int3(at, 0));
}

float closerVector(uint near, uint2 more, int2 cell, uint2 q, float2 here, out float2 v)
{
    v = asfloat(more);
    float mask = 0.0f;
    [branch]
    if (near != HOLE)
    {
        v = UnpackHalf2x16(more.x);
        mask = 1.0f;
        const float2 e1 = abs(INVERSE_SIZE * 2.0f * (here - MOVE * v) - 1.0f);
        const float m1 = max(e1.x, e1.y);
        if (!(m1 <= 0.899999f))
        {
            const float2 e0 = abs(here * 2.0f * INVERSE_SIZE - 1.0f);
            const float e = clamp((max(e0.x, e0.y) - 0.800000011920928955078125f) * 5.000000476837158203125f + 0.25f, 0.0f, 1.0f) * 0.099000036716461181640625f;
            if (!(1.0f - clamp(((-0.89999997615814208984375f - e) + m1) / (0.10000002384185791015625f - e), 0.0f, 1.0f) >= edgeStep(int2(q & 31u))))
                mask = 0.0f;
        }
        [branch]
        if (mask == 0.0f)
        {
            const uint k = more.y * 2u;
            const int2 n = clamp(cell - 2 + int2((0x188u >> k) & 3u, (0x1A0u >> k) & 3u), int2(0, 0), CELLS - 1);
            v = MOTION_SCALE * motion.Load(int3(MOTION_ORIGIN + n, 0)).xy;
        }
    }
    return mask;
}

float mapVector(int2 cell, uint2 q, float2 here, out float2 v)
{
    const uint near = LoadMap0(cell);
    float mask = 1.0f;
    v = UnpackHalf2x16(near);
    [branch]
    if (CLOSER(near))
        mask = closerVector(near, LoadMap1(cell), cell, q, here, v);
    return mask;
}
#endif

#endif
