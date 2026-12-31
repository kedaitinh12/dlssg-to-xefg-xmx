// SPDX-License-Identifier: GPL-3.0-or-later
// Based on Valarck82/Delta-FG Build 64 (kernels/DeltaMotionMap.comp); the cells shared by a group, on its tree after Build 72.
// W1d D3D12 motion-map prepass (cs_6_4): computes nearest projected motion vector per cell
// into root UAV RWByteAddressBuffers map0 (4 B/cell) and map1 (8 B/cell).
// With -DCOLUMNS: reads single-column splat from root UAV u12 (stride ssz.x + 1) using WARP2 root signature.
// For XeFG's other warps (Delta-FG Build 70): -DNORMAL_DEPTH, depth that isn't inverted; -DFULL_MOTION, motion vectors of the output's size,
// where there's nothing to search for: a pixel takes the vector that landed on it, whatever its jitter (0 in C[5].zw).

#include "DeltaMotionMap.hlsli"

cbuffer MotionMapParams : register(b6)
{
    float4 C[12];
    uint hdr;
    uint unused;
    float when;
    uint fill; // word 51: FILL_*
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
SamplerState s0 : register(s0); // clamps. A gather takes the four texels as they are, whatever it filters
RWByteAddressBuffer map0 : register(u10);
RWByteAddressBuffer map1 : register(u11);

#define KEY(w, code) (((w) & 0xFFFF0000u) | ((code) & 0xFFFFu))

uint hole(float z)
{
#ifdef NORMAL_DEPTH
    return 0x80000000u | (min(asuint(1000.0f - z) - 0x4479C000u, 0x7FFFu) << 16u);
#else
    return 0x80000000u | (min(asuint(1000.0f + z) - 0x447A0000u, 0x7FFFu) << 16u);
#endif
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
void load6(uint i, out uint r[6])
{
    const uint4 a = cols.Load4(i * 4u);
    const uint3 b = cols.Load3((i + 4u) * 4u);
    r[0] = max(a.x, a.y);
    r[1] = max(a.y, a.z);
    r[2] = max(a.z, a.w);
    r[3] = max(a.w, b.x);
    r[4] = max(b.x, b.y);
    r[5] = max(b.y, b.z);
}
#else
#define SPLAT_ROW ssz.x
uint load1(uint i)
{
    return sd.Load(i * 4u);
}
void load6(uint i, out uint r[6])
{
    const uint4 a = sd.Load4(i * 4u);
    const uint2 b = sd.Load2((i + 4u) * 4u);
    r[0] = a.x;
    r[1] = a.y;
    r[2] = a.z;
    r[3] = a.w;
    r[4] = b.x;
    r[5] = b.y;
}
#endif

// The cells that the group's threads look at. Each takes 4 x 4 of them, 1024 reads of only 18 x 18 different ones, so the group reads
// them once: as load1() gives them, and past the edge of the splat, the nearest one in it
#define WINDOW 18
groupshared uint window[WINDOW * WINDOW];
#define WINDOW_AT(cell) window[(cell).y * WINDOW + (cell).x]

void fillWindow(int2 first, int2 ssz, uint thread)
{
    if (thread >= 54u) // six in a row by each of the first 54 threads
        return;
    const int2 own = int2(int(thread % 3u) * 6, int(thread / 3u));
    const int2 cell = first + own;
    uint r[6];
    [branch]
    if (all(first >= int2(0, 0)) && all((first + WINDOW - 1) < ssz))
    {
        load6(uint(SPLAT_ROW * cell.y + cell.x), r);
    }
    else
    {
        [unroll]
        for (int j = 0; j < 6; ++j)
        {
            const int2 u = clamp(cell + int2(j, 0), int2(0, 0), ssz - 1);
            r[j] = load1(uint(SPLAT_ROW * u.y + u.x));
        }
    }
    [unroll]
    for (int j = 0; j < 6; ++j)
        WINDOW_AT(own + int2(j, 0)) = r[j];
}

// Where nothing of the newer frame lands, the game has the vector of what is there in the newer frame. That is right for what stays in view, but not
// where a thing hasn't come to yet at the time of this frame: what is behind it still shows there, and goes its own way.
#define FILL_BEHIND 1u // the motion of what is behind it, from what landed around
#define FILL_SURE 2u   // and it counts as one that landed
#define FILL_CRACKS 4u // also the cracks within a thing

// own: the depth there in the newer frame. The nearest of what landed around and is farther away
bool behind(int2 cell, uint own, int2 msz, int2 ssz, out uint2 w)
{
    #define FAR(x) (((x) >> 16u) & 0x7FFFu) // what landed has the highest bit
    static const int2 ways[8] = { int2(1, 0), int2(0, 1), int2(-1, 0), int2(0, -1), int2(1, 1), int2(-1, 1), int2(-1, -1), int2(1, -1) };
    const uint most = own - own / 8u;
    // Where the picture is stretched, the thing itself lands with cracks: what is on both sides of one is as near as it
    [unroll]
    for (int side = 0; side < 4; ++side)
    {
        const int2 to = side == 3 ? int2(-1, 1) : ways[side * 2 - (side == 1 ? 1 : 0)];
        if (any(cell - abs(to) < 0) || any(cell + abs(to) >= min(msz, ssz)))
            continue;
        const uint one = load1(uint(SPLAT_ROW * (cell.y + to.y) + cell.x + to.x)), other = load1(uint(SPLAT_ROW * (cell.y - to.y) + cell.x - to.x));
        if ((fill & FILL_CRACKS) == 0u && one != 0u && other != 0u && FAR(one) >= most && FAR(other) >= most)
            return false;
    }
    w = uint2(load1(uint(SPLAT_ROW * cell.y + cell.x)), load1(uint(SPLAT_ROW * (cell.y + ssz.y) + cell.x)));
    if (w.x != 0u && FAR(w.x) < most)
        return true;
    [loop]
    for (int far = 1; far <= 64; far *= 2)
    {
        uint least = most;
        [unroll]
        for (int i = 0; i < 8; ++i)
        {
            const int2 to = cell + ways[i] * far;
            if (any(to < 0) || any(to >= min(msz, ssz)))
                continue;
            const uint x = load1(uint(SPLAT_ROW * to.y + to.x));
            if (x != 0u && FAR(x) < least)
            {
                least = FAR(x);
                w = uint2(x, load1(uint(SPLAT_ROW * (to.y + ssz.y) + to.x)));
            }
        }
        if (least < most)
            return true;
    }
    return false;
}

#ifdef COLUMNS
[RootSignature(DELTA_OPTICAL_WARP2_ROOT_SIG)]
#else
[RootSignature(DELTA_OPTICAL_WARP_ROOT_SIG)]
#endif
[numthreads(8, 8, 1)]
void main(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID, uint groupIndex : SV_GroupIndex)
{
    const int2 msz = int2(asuint(C[3]).xy);
    const int2 ssz = int2(asuint(C[4]).xy);
    const int2 org = int2(asuint(C[8]).zw);
    const int2 first = int2(groupId.xy) * 16 - 2;
    const int2 own = int2(groupThreadId.xy) * 2; // w0 in the window
    const int2 w0 = first + own;
    const int2 c0 = w0 + 2;
#ifndef FULL_MOTION
    fillWindow(first, ssz, groupIndex);
    GroupMemoryBarrierWithGroupSync(); // before any thread returns
#endif
    if (any(c0 >= msz + 2))
        return;

    uint best[4];
#ifdef FULL_MOTION
    best[0] = best[1] = best[2] = best[3] = 4u; // the one in the middle
#else
    if (all(w0 >= int2(0, 0)) && all((w0 + 3) < min(msz, ssz)))
    {
        uint4 r[4];
        [unroll]
        for (int i = 0; i < 4; ++i)
        {
            [unroll]
            for (int j = 0; j < 4; ++j)
                r[i][j] = WINDOW_AT(own + int2(j, i));
        }
        const uint4 m = min(min(r[0], r[1]), min(r[2], r[3]));
        [branch]
        if (min(min(m.x, m.y), min(m.z, m.w)) < 0x80000000u)
        {
            // Four gathers instead of 16 reads. Each is asked for where its four texels meet, half a texel away from taking others. They come
            // as below left, below right, right, and the one itself
            uint2 dsz;
            depth.GetDimensions(dsz.x, dsz.y);
            const float2 meet = (float2(w0 + org) + 1.0f) / float2(dsz);
            const float4 a = depth.GatherRed(s0, meet), b = depth.GatherRed(s0, meet, int2(2, 0));
            const float4 c = depth.GatherRed(s0, meet, int2(0, 2)), d = depth.GatherRed(s0, meet, int2(2, 2));
            const float4 z[4] = { float4(a.wz, b.wz), float4(a.xy, b.xy), float4(c.wz, d.wz), float4(c.xy, d.xy) };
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
                const uint w = WINDOW_AT(t - w0 + own);
                const int2 dcoord = (k == 4u) ? (t + org) : clamp(t + org, org, org + msz - 1);
                const uint v = KEY((w == 0u) ? hole(depth.Load(int3(dcoord, 0))) : (w & 0x7FFFFFFFu), k);
                best[i] = (k == 0u) ? v : max(best[i], v);
            }
        }
    }
#endif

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
        wy[i] = load1(ni + uint(ssz.y * SPLAT_ROW));
#ifdef FULL_MOTION
        wx[i] = load1(ni);
#else
        // A splat smaller than the vectors: XeFG reads on past the end of its row, and the window doesn't
        [branch]
        if (any(ssz < msz))
            wx[i] = load1(ni);
        else
            wx[i] = WINDOW_AT(n[i] - w0 + own);
#endif
    }

    uint code[4];
    uint both[4];
    bool filled[4];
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
        filled[i] = false;
        [branch]
        if (wx[i] == 0u && (fill & FILL_BEHIND) != 0u && all(cell >= 1) && all(cell <= min(msz, ssz)))
        {
            uint2 w;
            const uint there = (hole(depth.Load(int3(n[i] + org, 0))) & 0x7FFFFFFFu) >> 16u;
            filled[i] = behind(cell - 1, there, msz, ssz, w);
            if (filled[i])
            {
                both[i] = (w.x & 0xFFFFu) | (w.y << 16u);
                const float2 to = abs(at - flow * UnpackHalf2x16(both[i])) + cs;
                if ((fill & FILL_SURE) != 0u && max(to.x, to.y) <= 0.898f + spare)
                    code[i] = both[i];
            }
        }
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
            const uint2 val = (code[i] == HOLE) ? asuint(filled[i] ? UnpackHalf2x16(both[i]) : game[i]) : uint2(both[i], best[i] & 7u);
            map1.Store2((uint(cell.y) * mapStride + uint(cell.x)) * 8u, val);
        }
    }
}
