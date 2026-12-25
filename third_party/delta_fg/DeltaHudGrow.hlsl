// SPDX-License-Identifier: GPL-3.0-or-later
// Port of Valarck82/Delta-FG Build 78 (kernels/DeltaHudGrow.comp, GPL-3.0) to HLSL cs_6_4.
// Reads `lists` via root SRV t32 (NON_PIXEL_SHADER_RESOURCE | INDIRECT_ARGUMENT).
// D3D12 cs_6_4 -> D12HudGrow.dxil (layout: hud_warp).

cbuffer HudWarpParams : register(b6)
{
    uint4 unused0;
    uint4 source;
    uint4 origin;
    uint4 limit;        // words 12..13 = output width, height
    uint4 splat;
    float4 inverse;
    float4 flowStep;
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

RWByteAddressBuffer maskCurr   : register(u14);
RWByteAddressBuffer tileStamps : register(u15);
RWByteAddressBuffer widePrev   : register(u18);
RWByteAddressBuffer wideCurr   : register(u19);
RWByteAddressBuffer waysPrev   : register(u20);
ByteAddressBuffer   listsRead  : register(t32);

#include "DeltaHudLists.hlsli"

float most4(float4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }

float maskMaxAt(float2 p, int2 maskDims)
{
    return most4(gatherUnorm2X(maskCurr, p * size.zw, maskDims));
}

bool tileHasStamp(float2 t, int2 tileDims, uint stamp)
{
    return gatherTileStampMatches(tileStamps, t / float2(tileDims), tileDims, stamp);
}

[RootSignature(DELTA_OPTICAL_HUD_WARP_ROOT_SIG)]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    const int2 wideDims = int2((limit.xy + 3u) / 4u);
    if (int(tid.x) >= wideDims.x || int(tid.y) >= wideDims.y)
        return;

    const int2 maskDims = int2(limit.xy / 2u);
    const int2 tileDims = int2(tilesOf(limit.xy));
    const uint stamp = flowLast.w & 255u;
    const float2 p = float2(tid.xy) * 4.0f + 2.0f;
    float found = 0.0f;

    uint anyMark = 0u;
    for (int i = 0; i < 16; ++i)
    {
        const int2 tCoord = int2(gid.xy) * 2 + int2(i & 3, i >> 2) - 1;
        const uint had = listsRead.Load(stampAt(limit.xy, tCoord) * 4u);
        if ((had & 255u) == stamp)
            anyMark |= had;
    }
    const uint own = listsRead.Load(stampAt(limit.xy, int2(p) / 16) * 4u);
    // And only near what is interface for sure: something else may stay in its place too, as the character that the camera follows. An aiming
    // mark may let some of the scene through all over, which is never for sure: in the middle, wherever there's any
    const float2 off = abs(p - 0.5f * float2(limit.xy));
    const bool middle = max(off.x, off.y) < float(limit.y) / 24.0f;
    const uint provenPlace = middle ? provenAnyAt(limit.xy) : provenAt(limit.xy, int2(p) / 64);
    const bool sure = isProven(listsRead.Load(provenPlace * 4u), stamp, flowLast.w > 255u);
    const bool some = sure && (anyMark & HudSeen) != 0u;
    // What is known of the interface stays while what is behind doesn't move
    const bool holds = (!some && (anyMark & HudHeld) != 0u) || ((own & 255u) == stamp && (own & HudHeld) != 0u);

    [branch] if (some)
    {
        float nearVal = 0.0f;
        float farVal = 0.0f;
        for (int i = 0; i < 4; ++i)
        {
            const float2 d = float2(float((i & 1) * 2 - 1), float((i & 2) - 1));
            const float2 side = (i < 2) ? float2(d.x * 7.0f, 0.0f) : float2(0.0f, d.x * 7.0f);
            nearVal = max(nearVal, maskMaxAt(p + d * 2.0f, maskDims));
            farVal = max(farVal, max(maskMaxAt(p + d * 6.0f, maskDims), maskMaxAt(p + side, maskDims)));
        }
        found = max(max(maskMaxAt(p, maskDims) * 0.8f, nearVal * 0.7f), farVal * 0.5f);
    }

    const float2 t = p / 16.0f;
    int corners = 0;
    for (int i = 0; i < 4; ++i)
    {
        const float2 d = float2(float((i & 1) * 2 - 1), float((i & 2) - 1));
        corners += tileHasStamp(t + d * 2.5f, tileDims, stamp) ? 1 : 0;
    }
    [branch] if (sure && corners >= 3)
    {
        const bool l = tileHasStamp(t - float2(1.5f, 0.0f), tileDims, stamp) || tileHasStamp(t - float2(3.5f, 0.0f), tileDims, stamp);
        const bool r = tileHasStamp(t + float2(1.5f, 0.0f), tileDims, stamp) || tileHasStamp(t + float2(3.5f, 0.0f), tileDims, stamp);
        const bool u = tileHasStamp(t - float2(0.0f, 1.5f), tileDims, stamp) || tileHasStamp(t - float2(0.0f, 3.5f), tileDims, stamp);
        const bool b = tileHasStamp(t + float2(0.0f, 1.5f), tileDims, stamp) || tileHasStamp(t + float2(0.0f, 3.5f), tileDims, stamp);
        if (l && r && u && b)
            found = 1.0f;
    }

    const float2 was = (flowLast.w > 255u) ? loadUnorm2(widePrev, int2(tid.xy), wideDims) : float2(0.0f, 0.0f);
    float around = 0.0f;
    if (flowLast.w > 255u)
    {
        for (int i = 0; i < 4; ++i)
        {
            const float2 d = float2(float((i & 1) * 2 - 1), float((i & 2) - 1));
            const float4 w = gatherUnorm2X(waysPrev, (t + d) / float2(tileDims), tileDims);
            if (most4(w) > 0.5f)
                around = 1.0f;
        }
    }

    // Little by little: something of the scene that looks still for a pair or two never gets to count
    const float2 now = min(float2(found, around), was + 0.2f);
    wideCurr.Store(uint(int(tid.y) * wideDims.x + int(tid.x)) * 4u, packUnorm2x8(holds ? max(now, was) : now));
}
