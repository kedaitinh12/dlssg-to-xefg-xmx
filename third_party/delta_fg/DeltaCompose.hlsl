// SPDX-License-Identifier: GPL-3.0-or-later
// Based on Valarck82/Delta-FG Build 64 (kernels/DeltaOptical.comp, MAP branch only, unrounded).
// W1d D3D12 per-pixel composition shader (cs_6_4) -> D12ComposeMap.dxil.

cbuffer ComposeMapParams : register(b0)
{
    float4 composition[5];
    float4 inverse;
    float4 flowStep;
    uint4 flowLast;
    float4 size;
    float4 cells;
    float4 motionScale;
    int4 motionOrigin;
    float4 flowFrame; // DeltaFlow.hlsli
    uint4 pad0;
    uint turn;      // word 56, DeltaTurn.hlsli
    uint pad2;
    uint edge;      // word 58, SHARP_EDGE
    uint pad3;
    uint mapStride; // word 60
    uint mapRows;   // word 61
    uint2 pad1;
};

Texture2D<uint4> net : register(t0);
// XeFG's own views: structured, 16 bytes per element (PSV0 and metadata of efc1536e)
StructuredBuffer<uint4> d18 : register(t5);
StructuredBuffer<float4> d19 : register(t6);
StructuredBuffer<float4> d20 : register(t7);
#ifdef STORED // tools/D3D12ComposeCompare only: read what the warp stored, as XeFG's own pass does (PACKED: as the one of 8-bit outputs)
Texture2D<float4> storedOpticalA : register(t1);
Texture2D<float4> storedOpticalB : register(t2);
Texture2D<float4> storedMotionA : register(t3);
Texture2D<float4> storedMotionB : register(t4);
#endif
Texture2D<float4> _21 : register(t8);
Texture2D<float4> _22 : register(t9);
Texture2D<float4> _23 : register(t10);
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
#define SHARP_EDGE edge
#include "DeltaMotionMap.hlsli"
#include "DeltaFlow.hlsli"
#define TURN turn
#define TURN_TIME (flowStep.w / (1.0f - flowStep.w))
#include "DeltaTurn.hlsli"

void optical(uint2 q, out float4 A, out float4 B)
{
    const uint2 fmx = flowLast.xy;
    const uint pitch = flowLast.z & 0xFFFFu;
    const uint lastRow = flowLast.y & 0xFFFFu;
    const float2 fp = flowCells(float2(q).xyxy).xy;
    float2 f = frac(fp);
    uint2 f0 = uint2(fp);
    if (f0.x >= fmx.x) { f0.x = fmx.x - 1u; f.x = 1.0f; }
    const uint ia = (pitch * min(f0.y, lastRow) + f0.x) * 2u;
    const uint ic = (pitch * min(f0.y + 1u, lastRow) + f0.x) * 2u;
    const uint4 ab = fd.Load4(ia * 4u);
    const uint4 cd = fd.Load4(ic * 4u);
    const float2 here = float2(q) + 0.5f;
    float4 op;
    [branch]
    if (FLOW_MOVED)
        op = flowMoved(ab, cd, f, here);
    else
        op = flowOwn(ab, cd, f, here);
    [branch]
    if (TURN != 0u)
        op += inverse * turnedBy(here, op.zw / inverse.zw - op.xy / inverse.xy).xyxy;
    A = warpA.SampleLevel(bilinear, op.xy, 0.0f);
    B = warpB.SampleLevel(bilinear, op.zw, 0.0f);
}

void motionWarps(uint2 q, out float4 A, out float4 B)
{
    const float2 here = float2(q) + 0.5f;
    float2 v;
    const precise float2 place = size.zw * here * cells.xy + motionScale.zw; // in this order, as DeltaWarp.hlsl
    mapVector(int2(floor(place)) + 1, q, here, v);
    float2 turned = here; // the pixel, where the straight line would have it
    [branch]
    if (TURN != 0u)
        turned += turnedBy(here, -(1.0f + TURN_TIME) * MOVE * v);
    A = warpA.SampleLevel(bilinear, (turned + (flowStep.w / (1.0f - flowStep.w)) * v * MOVE) * inverse.xy, 0.0f);
    B = warpB.SampleLevel(bilinear, (turned - MOVE * v) * inverse.zw, 0.0f);
}

float weight(uint4 n, uint quad, uint k)
{
    const uint4 weights = d18[quad | (k * 4u)];
    int s = dot4add_i8packed(n.x, weights.x, 0);
    s = dot4add_i8packed(n.y, weights.y, s);
    s = dot4add_i8packed(n.z, weights.z, s);
    s = dot4add_i8packed(n.w, weights.w, s);
    return 1.0f / (exp2((d20[k][quad] + d19[k][quad] * float(s)) * (-1.44269502162933349609375f)) + 1.0f);
}

[RootSignature(DELTA_OPTICAL_COMPOSE_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const uint2 q = dispatchThreadId.xy;
    const uint4 _64 = asuint(composition[3]);
    if (q.x >= _64.x || q.y >= _64.y)
        return;

    const uint4 _73 = asuint(composition[0]);
    const uint4 _84 = asuint(composition[1]);
    const uint2 _76_77 = _73.xy + q;
    const uint2 _80_81 = _73.zw + q;
    const uint2 _87_88 = _84.xy + q;
    const uint2 _91_92 = _84.zw + q;
    const uint _93 = q.x >> 1u;
    const uint _94 = q.y >> 1u;
    const uint4 _95 = net.Load(int3(int2(_93, _94), 0));
    const uint _106 = ((q.y << 1u) & 2u) | (q.x & 1u);

    const float _585 = weight(_95, _106, 0u);
    const float _589 = weight(_95, _106, 1u);
    const float _593 = weight(_95, _106, 2u);
    const float _597 = weight(_95, _106, 3u);
    const float _601 = weight(_95, _106, 4u);

    float4 _602, _607;
    float4 _612, _617;
#ifdef STORED
    const int3 at = int3(int2(q), 0);
    _612 = storedOpticalA.Load(at);
    _617 = storedOpticalB.Load(at);
    _602 = storedMotionA.Load(at);
#ifdef PACKED
    _607 = float4(_612.w, _617.w, _602.w, 0.0f);
#else
    _607 = storedMotionB.Load(at);
#endif
#else
    motionWarps(q, _602, _607);
    optical(q, _612, _617);
#endif
    const float4 _622 = stillA.Load(int3(int2(_91_92), 0));
    const float4 _627 = stillB.Load(int3(int2(_91_92), 0));

    const float3 _647 = (_612.xyz - _617.xyz) * _593 + _617.xyz;
    const float3 _665 = (_622.xyz - _627.xyz) * _597 + _627.xyz;
    const float3 mBlend = (_602.xyz - _607.xyz) * _585 + _607.xyz;
    const float3 moBlend = (mBlend - _647) * _589 + _647;
    const float3 _674 = (moBlend - _665) * _601 + _665;

    const uint _680 = _64.z;
    float3 _818 = _674;
    if (_680 == 2u)
    {
        const float4 _794 = _23.Load(int3(int2(_76_77), 0));
        const float _804 = clamp(_22.Load(int3(int2(_80_81), 0)).w * 10.0f, 0.0f, 1.0f);
        const float _808 = (_804 * _804) * (3.0f - (_804 * 2.0f));
        _818 = _808 * (_794.xyz - _674) + _674;
    }
    else if (_680 == 3u)
    {
        const float4 _781 = _22.Load(int3(int2(_80_81), 0));
        const float _787 = 1.0f - _781.w;
        _818 = _787 * _674 + _781.xyz;
    }
    else if (_680 == 4u)
    {
        const float4 _746 = _21.Load(int3(int2(_87_88), 0));
        const float4 _751 = _23.Load(int3(int2(_76_77), 0));
        const float3 diff = _746.xyz - _751.xyz;
        const float _766 = clamp(sqrt(dot(diff, diff)) * 20.0f, 0.0f, 1.0f);
        const float _771 = 1.0f - ((_766 * _766) * (3.0f - (_766 * 2.0f)));
        _818 = _771 * (_674 - _746.xyz) + _751.xyz;
    }
    else if (_680 == 5u)
    {
        const float4 _685 = _21.Load(int3(int2(_87_88), 0));
        const float4 _690 = _23.Load(int3(int2(_76_77), 0));
        const float4 _695 = _22.Load(int3(int2(_80_81), 0));
        const float _701 = 1.0f - _695.w;
        const float3 _705 = _701 * _685.xyz + _695.xyz;
        const float3 diff = _705 - _690.xyz;
        const float _720 = clamp(sqrt(dot(diff, diff)) * 20.0f, 0.0f, 1.0f);
        const float _727 = 1.0f - ((_720 * _720) * (3.0f - (_720 * 2.0f)));
        _818 = (_690.xyz - (_727 * _705)) + (_727 * ((_701 * _674) + _695.xyz));
    }

    float3 _872 = _818;
    if (_64.w != 0u)
    {
        const uint4 _825 = asuint(composition[2]);
        const uint _829 = (_825.z + 7u) & 4294967288u;
        const uint _839 = asuint(composition[4]).x << 4u;
        const uint _843 = _93 + 32u;
        const bool _845 = _843 >= _829;
        const bool _851 = (_94 + 32u) >= ((_825.w + 1u) & 4294967294u);
        const bool _868 =
            (((_843 + _839) >= _829) && (((_93 + 24u) + _839) < _829)) ||
            (((_93 >= (_839 + 24u)) && (_93 < (_839 + 32u))) ||
             ((_845 && _851) ||
              ((((q.y | q.x) < 64u) || ((q.y < 64u) && _845)) || ((q.x < 64u) && _851))));
        _872 = _868 ? float3(1.0f, 0.0f, 1.0f) : _818;
    }

    const uint4 _877 = asuint(composition[2]);
    image[_877.xy + q] = float4(_872, 1.0f);
}
