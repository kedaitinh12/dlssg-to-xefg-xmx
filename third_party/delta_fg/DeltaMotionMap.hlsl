// SPDX-License-Identifier: GPL-3.0-or-later
// Based on Valarck82/Delta-FG Build 64 (kernels/DeltaMotionMap.comp).
// W1d D3D12 motion-map prepass (cs_6_4): computes nearest projected motion vector per cell
// into root UAV RWByteAddressBuffers map0 (4 B/cell) and map1 (8 B/cell).
// With -DCOLUMNS: reads single-column splat from root UAV u12 (stride ssz.x + 1) using WARP2 root signature.

#include "DeltaMotionMap.hlsli"

cbuffer MotionMapParams : register(b6)
{
    float4 C[12];
    uint hdr;
    uint unused;
    float when;
    uint pad0;
    uint4 pad1[2]; // never a scalar array here: each element takes 16 bytes
    uint mapStride; // word 60
    uint mapRows;   // word 61
    uint2 pad2;
};

#ifdef COLUMNS
RWByteAddressBuffer cols : register(u12);
#else
ByteAddressBuffer sd : register(t8);
#endif
Texture2D<float2> motion : register(t4);
Texture2D<float> depth : register(t5);
RWByteAddressBuffer map0 : register(u10);
RWByteAddressBuffer map1 : register(u11);

#define KEY(w, code) (((w) & 0xFFFF0000u) | ((code) & 0xFFFFu))

uint hole(float z)
{
    return 0x80000000u | (min(asuint(1000.0f + z) - 0x447A0000u, 0x7FFFu) << 16u);
}

uint nearest(uint c, uint ul, uint ur, uint dl, uint dr)
{
    return max(max(max(ul, ur), max(dl, dr)), c);
}

#ifdef COLUMNS
#define SPLAT_ROW (ssz.x + 1)
uint load1(uint i)
{
    return max(cols.Load(i * 4u), cols.Load((i + 1u) * 4u));
}
uint4 load4(uint i)
{
    const uint4 r = cols.Load4(i * 4u);
    return max(r, uint4(r.yzw, cols.Load((i + 4u) * 4u)));
}
#else
#define SPLAT_ROW ssz.x
uint load1(uint i)
{
    return sd.Load(i * 4u);
}
uint4 load4(uint i)
{
    return sd.Load4(i * 4u);
}
#endif

#ifdef COLUMNS
[RootSignature(DELTA_OPTICAL_WARP2_ROOT_SIG)]
#else
[RootSignature(DELTA_OPTICAL_WARP_ROOT_SIG)]
#endif
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const int2 msz = int2(asuint(C[3]).xy);
    const int2 ssz = int2(asuint(C[4]).xy);
    const int2 smx = ssz - 1;
    const int2 org = int2(asuint(C[8]).zw);
    const int2 c0 = int2(dispatchThreadId.xy) * 2;
    const int2 w0 = c0 - 2;
    if (any(c0 >= msz + 2))
        return;

    uint best[4];
    if (all(w0 >= int2(0, 0)) && all((w0 + 3) < min(msz, ssz)))
    {
        uint4 r[4];
        const uint b = uint(SPLAT_ROW * w0.y + w0.x);
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
            r[i] = load4(b + uint(SPLAT_ROW) * i);
        const uint4 m = min(min(r[0], r[1]), min(r[2], r[3]));
        [branch]
        if (min(min(m.x, m.y), min(m.z, m.w)) < 0x80000000u)
        {
            float4 z[4];
            [unroll]
            for (int i = 0; i < 4; ++i)
            {
                [unroll]
                for (int j = 0; j < 4; ++j)
                    z[i][j] = depth.Load(int3(w0 + org + int2(j, i), 0));
            }
            [unroll]
            for (int i = 0; i < 4; ++i)
            {
                [unroll]
                for (int j = 0; j < 4; ++j)
                    r[i][j] = (r[i][j] == 0u) ? hole(z[i][j]) : (r[i][j] & 0x7FFFFFFFu);
            }
        }
        #define PICK(i, j) nearest(KEY(r[i][j], 4u), KEY(r[(i) - 1][(j) - 1], 0u), KEY(r[(i) - 1][(j) + 1], 1u), KEY(r[(i) + 1][(j) - 1], 2u), KEY(r[(i) + 1][(j) + 1], 3u))
        best[0] = PICK(1, 1);
        best[1] = PICK(1, 2);
        best[2] = PICK(2, 1);
        best[3] = PICK(2, 2);
        #undef PICK
    }
    else
    {
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
        {
            const int2 m = c0 - 1 + int2(int(i & 1u), int(i >> 1u));
            [unroll]
            for (uint k = 0u; k < 5u; ++k)
            {
                const int2 t = m + int2((0x188u >> (2u * k)) & 3u, (0x1A0u >> (2u * k)) & 3u) - 1;
                const int2 u = clamp(t, int2(0, 0), smx);
                const uint w = load1(uint(SPLAT_ROW * u.y + u.x));
                const int2 dcoord = (k == 4u) ? (t + org) : clamp(t + org, org, org + msz - 1);
                const uint v = KEY((w == 0u) ? hole(depth.Load(int3(dcoord, 0))) : (w & 0x7FFFFFFFu), k);
                best[i] = (k == 0u) ? v : max(best[i], v);
            }
        }
    }

    const float2 cs = 1.0f / float2(msz);
    const float2 flow = 2.0f * C[2].zw * C[6].zw;
    int2 n[4];
    uint wx[4];
    uint wy[4];
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        const uint k = (best[i] & 7u) * 2u;
        n[i] = clamp(c0 + int2(int(i & 1u), int(i >> 1u)) - 2 + int2((0x188u >> k) & 3u, (0x1A0u >> k) & 3u), int2(0, 0), msz - 1);
        const uint ni = uint(SPLAT_ROW * n[i].y + n[i].x);
        wx[i] = load1(ni);
        wy[i] = load1(ni + uint(ssz.y * SPLAT_ROW));
    }

    uint code[4];
    uint both[4];
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        const int2 cell = c0 + int2(int(i & 1u), int(i >> 1u));
        both[i] = (wx[i] & 0xFFFFu) | (wy[i] << 16u);
        const float2 at = 2.0f * cs * (float2(cell) - 0.5f - C[5].zw) - 1.0f;
        const float2 e = abs(at - flow * UnpackHalf2x16(both[i])) + cs;
        const float2 own = abs(at) - cs;
        const float spare = clamp((max(own.x, own.y) - 0.8f) * 5.0f + 0.25f, 0.0f, 1.0f) * 0.099f;
        code[i] = (wx[i] == 0u) ? HOLE : (max(e.x, e.y) <= 0.898f + spare ? both[i] : BORDER);
        if (uint(cell.x) < mapStride && uint(cell.y) < mapRows)
            map0.Store((uint(cell.y) * mapStride + uint(cell.x)) * 4u, code[i]);
    }

    [branch]
    if (max(max(int(code[0]), int(code[1])), max(int(code[2]), int(code[3]))) < int(HOLE))
        return;

    float2 game[4];
    const int2 mvOrg = int2(asuint(C[8]).xy);
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
        game[i] = C[5].xy * motion.Load(int3(mvOrg + n[i], 0)).xy;
    [unroll]
    for (uint i = 0u; i < 4u; ++i)
    {
        const int2 cell = c0 + int2(int(i & 1u), int(i >> 1u));
        if (uint(cell.x) < mapStride && uint(cell.y) < mapRows)
        {
            const uint2 val = (code[i] == HOLE) ? asuint(game[i]) : uint2(both[i], best[i] & 7u);
            map1.Store2((uint(cell.y) * mapStride + uint(cell.x)) * 8u, val);
        }
    }
}
