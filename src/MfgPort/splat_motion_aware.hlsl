// splat.1: RTXMFG's own replacement for XeFG's motion-vector splat program (native program,
// SHA-256 3f3f91d2..., in libxess_fg 3.0.2 ec5e0c65), run once per generated frame.
//
// Same work as the replaced program:
// - Each source pixel moves by its motion vector times `scale`.
// - It writes key = depth key << 16 | half bits of the displacement into a 2x2 destination
//   footprint, with an unsigned atomic max per entry (two planes of dst W*H uints: x, then y).
// - The per-pixel math (validity, rounding, key bits) is the same operation for operation.
//
// Only the group's shared tile placement differs:
// - The replaced program centres a 16x24 tile on the group's own pixels, so any splat that
//   moves more than ~4 px becomes a global atomic.
// - Here the tile covers the bounding box of the group's targets, so camera motion stays in
//   shared memory. Groups whose box does not fit use a tile centred on their own pixels.
//
// An unsigned max is order independent, so the destination buffer is byte-identical
// (tests/xess_backend/splat_program_tests.cpp). The root signature matches the replaced
// program: t0, t1 and u0 tables, then 10 root constants at b0.
// splat.2: compiled a second time with SPLAT_INVERTED_DEPTH=1 for the program's inverted-depth
// variant (SHA-256 c3649191..., the one OptiScaler's XeFG uses).
//
// SPLAT_PADDED=1 (v17r61): optional edge-padded variant adapted from upstream dlssg-to-xefg
// (https://github.com/FakeMichau/dlssg-to-xefg, src/shaders/XeFGSplatPadded.hlsl, GPL-3.0; see NOTICE.md).
// Used ONLY when padSplat is active (half-res or upscaler-smaller MVs): writes 1 cell at full
// depth priority, and the cells between it and the next pixel of the same surface where that lands
// further off, so nothing behind shows through a surface that comes nearer. Next to something else
// it pads the 8 surrounding cells at priority 0 (bit 31 set, depthKey 0), but not from behind a thin
// object: the hole beside that one tells the network what is hidden in one of the frames
// (archive deab695). Standard SPLAT_PADDED=0 remains byte-identical to Intel's native splat.
#define SPLAT_ROOT_SIGNATURE \
    "DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), DescriptorTable(UAV(u0)), " \
    "RootConstants(num32BitConstants = 10, b0)"
#define TILE_W 40
#define TILE_H 48

cbuffer Constants : register(b0)
{
    uint2 srcSize;
    uint2 dstSize;
    float2 scale;
    int2 motionOffset;
    int2 depthOffset;
};
Texture2D<float2> Motion : register(t0);
Texture2D<float> Depth : register(t1);
RWByteAddressBuffer Target : register(u0);

groupshared uint tileX[TILE_W * TILE_H];
groupshared uint tileY[TILE_W * TILE_H];
// One slot per wave: 32 covers every legal D3D12 wave size for 128 threads (Wave4 on WARP .. Wave128).
// SM 6.0 has no wave id, so waves are numbered SV_GroupIndex / WaveGetLaneCount(); this relies on each wave
// holding consecutive group indices, which holds on AMD, NVIDIA and Intel hardware (the WMMA layers rely on it too).
groupshared int waveBox[32][4];

// The program's float -> half packing (round half up on the magnitude), integer ops only.
uint PackHalf(float value)
{
    const uint b = asuint(value) + 4096u;
    const uint e8 = b >> 23; // exponent with the sign bit above it
    const uint e = e8 & 255u;
    const uint m = b & 8388607u;
    const uint sign = (b >> 16) & 32768u;
    const uint normal = e > 112u ? (((e8 << 10) + 16384u) & 31744u) | (m >> 13) : 0u;
    const uint denormal = (e - 102u) < 11u ? (((m + 8384512u) >> ((125u - e8) & 31u)) + 1u) >> 1 : 0u;
    const uint overflow = e > 143u ? 32767u : 0u;
    return sign | overflow | normal | denormal;
}

#if SPLAT_PADDED
int2 ComputeLanding(int2 coord, float2 mvScaled)
{
    if (srcSize.x == dstSize.x && srcSize.y == dstSize.y)
        return int2(floor(mvScaled + 0.5f)) + coord;
    return int2(round(((float2(coord) + 0.5f) + mvScaled) * float2(dstSize) / float2(srcSize)));
}

void WriteCell(int x, int y, int ox, int oy, int w, int h, uint vx, uint vy)
{
    if (x < 0 || y < 0 || x >= int(dstSize.x) || y >= int(dstSize.y))
        return;
    const int lx = x - ox, ly = y - oy;
    if (lx >= 0 && ly >= 0 && lx < w && ly < h)
    {
        const uint slot = uint(ly * w + lx);
        InterlockedMax(tileX[slot], vx);
        InterlockedMax(tileY[slot], vy);
    }
    else
    {
        uint ignored;
        Target.InterlockedMax(uint(y * int(dstSize.x) + x) * 4u, vx, ignored);
        Target.InterlockedMax(uint((y + int(dstSize.y)) * int(dstSize.x) + x) * 4u, vy, ignored);
    }
}

// How near a pixel is, 0 at the far plane
float Nearness(int2 coord)
{
    const float depth = Depth.Load(int3(coord + depthOffset, 0));
#if SPLAT_INVERTED_DEPTH
    return depth;
#else
    return 1.0f - depth;
#endif
}

// Whether two pixels can be of one surface
bool Alike(float a, float b) { return abs(a - b) <= 0.1f * max(a, b); }
#endif

[RootSignature(SPLAT_ROOT_SIGNATURE)]
[numthreads(8, 16, 1)]
void main(uint3 group : SV_GroupID, uint3 pixel : SV_DispatchThreadID, uint index : SV_GroupIndex)
{
    // v17r40: Defer LDS clear until after bounding box is known (clears only w*h compact entries
    // instead of all 1,920, cutting LDS clear traffic ~10-12x with the same 3 barriers).

    bool valid = false;
    int tx = 0, ty = 0;
    uint keyX = 0u, keyY = 0u;
#if SPLAT_PADDED
    bool pads = false;
    int2 low = int2(0, 0), high = int2(0, 0); // the cells of the gaps to the next pixels of the same surface
    uint padKeyX = 0u, padKeyY = 0u;
#endif
    if (pixel.x < srcSize.x && pixel.y < srcSize.y)
    {
        const float2 mv = Motion.Load(int3(int(motionOffset.x + pixel.x), int(motionOffset.y + pixel.y), 0));
#if SPLAT_INVERTED_DEPTH
        // splat.2: the inverted-depth specialisation (XeFG init flag INVERTED_DEPTH, OptiScaler's default).
        // Valid pixels flip their depth, then the key is built after the branch from 1 - depth, as the
        // replaced program does; the two subtractions stay in separate blocks like the original's.
        float z = Depth.Load(int3(int(depthOffset.x + pixel.x), int(depthOffset.y + pixel.y), 0));
        float keyMotionX = mv.x, keyMotionY = mv.y;
#else
        const float z = Depth.Load(int3(int(depthOffset.x + pixel.x), int(depthOffset.y + pixel.y), 0));
#endif
        if (isfinite(mv.x) && isfinite(mv.y))
        {
            // Clamp finite motion vectors to +/- 2x source canvas so extreme RG16F cut/sentinel values
            // (e.g. +/-65504) cannot overflow PackHalf or blow up the group tile bounding box.
            const float maxDx = 2.0f * float(srcSize.x);
            const float maxDy = 2.0f * float(srcSize.y);
            const float dx = clamp(scale.x * mv.x, -maxDx, maxDx);
            const float dy = clamp(scale.y * mv.y, -maxDy, maxDy);
            valid = true;
            if (srcSize.x == dstSize.x && srcSize.y == dstSize.y)
            {
                tx = int(floor(dx + 0.5f)) + int(pixel.x);
                ty = int(floor(dy + 0.5f)) + int(pixel.y);
            }
            else
            {
                tx = int(round(((float(pixel.x) + 0.5f) + dx) * float(dstSize.x) / float(srcSize.x)));
                ty = int(round(((float(pixel.y) + 0.5f) + dy) * float(dstSize.y) / float(srcSize.y)));
            }
#if SPLAT_PADDED
            padKeyX = PackHalf(dx) | 0x80000000u;
            padKeyY = PackHalf(dy) | 0x80000000u;
            const int2 landing = int2(tx, ty);
            const float near = Nearness(int2(pixel.xy));
            const int gap = 2;  // cells a pixel of the same surface can land off its place next to this one
            const int wide = 4; // pixels something in front has to go on for
            [unroll] for (uint n = 0u; n < 4u; ++n)
            {
                const int2 step = int2(n == 0u ? -1 : n == 1u ? 1 : 0, n == 2u ? -1 : n == 3u ? 1 : 0);
                const int2 nb = int2(pixel.xy) + step;
                if (nb.x < 0 || nb.y < 0 || uint(nb.x) >= srcSize.x || uint(nb.y) >= srcSize.y)
                    continue;
                const float2 other = Motion.Load(int3(motionOffset.x + nb.x, motionOffset.y + nb.y, 0));
                if (!isfinite(other.x) || !isfinite(other.y))
                {
                    pads = true;
                }
                else
                {
                    const float2 otherScaled = float2(
                        clamp(scale.x * other.x, -maxDx, maxDx),
                        clamp(scale.y * other.y, -maxDy, maxDy));
                    const int2 off = ComputeLanding(nb, otherScaled) - landing - step;
                    if (any(off != int2(0, 0)))
                    {
                        const float beside = Nearness(nb);
                        if (all(abs(off) <= gap) && Alike(near, beside))
                        {
                            // The gaps to the left and above are those pixels' own, and one that lands nearer leaves none
                            if ((n & 1u) != 0u)
                            {
                                const int2 between = max(off, n == 1u ? int2(0, -gap) : int2(-gap, 0));
                                low = min(low, between);
                                high = max(high, between);
                            }
                        }
                        else if (beside <= near)
                            pads = true;
                        else
                        {
                            const int2 beyond = int2(pixel.xy) + step * wide;
                            pads = pads || (all(beyond >= int2(0, 0)) && all(uint2(beyond) < srcSize) && Alike(Nearness(beyond), beside));
                        }
                    }
                }
            }
#endif
#if SPLAT_INVERTED_DEPTH
            z = 1.0f - z;
            keyMotionX = dx;
            keyMotionY = dy;
#else
            const uint depthKey = min(uint((1.0f - z) * 32767.0f), 32767u) << 16;
            keyX = PackHalf(dx) | depthKey | 0x80000000u;
            keyY = PackHalf(dy) | depthKey | 0x80000000u;
#endif
        }
#if SPLAT_INVERTED_DEPTH
        const uint depthKey = min(uint((1.0f - z) * 32767.0f), 32767u) << 16;
        keyX = PackHalf(keyMotionX) | depthKey | 0x80000000u;
        keyY = PackHalf(keyMotionY) | depthKey | 0x80000000u;
#endif
    }
#if SPLAT_PADDED
    // Priority 0 is the padding's
    if (valid)
    {
        if ((keyX & 0x7FFF0000u) == 0u) { keyX |= 0x10000u; keyY |= 0x10000u; }
    }
    // Padded footprint: 1 cell when smooth, with the gaps to the next pixels, and 3x3 around the landing cell where it pads.
    const int2 lower = pads ? min(low, int2(-1, -1)) : low, upper = pads ? max(high, int2(1, 1)) : high;
    const int x0 = max(tx + lower.x, 0);
    const int x1 = min(tx + upper.x, int(dstSize.x) - 1);
    const int y0 = max(ty + lower.y, 0);
    const int y1 = min(ty + upper.y, int(dstSize.y) - 1);
#else
    // The footprint (tx..tx+1, ty..ty+1) clipped to the destination; box over the clipped taps.
    const int x0 = max(tx, 0), x1 = min(tx + 1, int(dstSize.x) - 1);
    const int y0 = max(ty, 0), y1 = min(ty + 1, int(dstSize.y) - 1);
#endif
    const bool any = valid && x0 <= x1 && y0 <= y1;
    const int waveX0 = WaveActiveMin(any ? x0 : 0x7fffffff), waveY0 = WaveActiveMin(any ? y0 : 0x7fffffff);
    const int waveX1 = WaveActiveMax(any ? x1 : -0x7fffffff), waveY1 = WaveActiveMax(any ? y1 : -0x7fffffff);
    const uint laneCount = WaveGetLaneCount();
    const uint waveId = index / laneCount;
    const uint numWaves = 128u / laneCount;
    if (WaveIsFirstLane()) // lanes without taps contribute the neutral values
    {
        waveBox[waveId][0] = waveX0;
        waveBox[waveId][1] = waveY0;
        waveBox[waveId][2] = waveX1;
        waveBox[waveId][3] = waveY1;
    }
    GroupMemoryBarrierWithGroupSync(); // Barrier 1: waveBox ready (zero LDS atomics)

    int bx0 = 0x7fffffff, by0 = 0x7fffffff, bx1 = -0x7fffffff, by1 = -0x7fffffff;
    for (uint wIdx = 0u; wIdx < numWaves; ++wIdx)
    {
        bx0 = min(bx0, waveBox[wIdx][0]);
        by0 = min(by0, waveBox[wIdx][1]);
        bx1 = max(bx1, waveBox[wIdx][2]);
        by1 = max(by1, waveBox[wIdx][3]);
    }
    if (bx1 < bx0) return; // no taps in this group; uniform, so every thread returns (0 LDS clears)

    const bool fits = bx1 - bx0 < TILE_W && by1 - by0 < TILE_H;
    const int ox = fits ? bx0 : int(group.x * 8u) - (TILE_W - 8) / 2;
    const int oy = fits ? by0 : int(group.y * 16u) - (TILE_H - 16) / 2;
    const int w = fits ? (bx1 - bx0 + 1) : TILE_W;
    const int h = fits ? (by1 - by0 + 1) : TILE_H;
    const uint boxN = uint(w * h);

    // Clear only the compact w*h box (contiguous stride w)
    for (uint e = index; e < boxN; e += 128u) { tileX[e] = 0u; tileY[e] = 0u; }
    GroupMemoryBarrierWithGroupSync(); // Barrier 2: compact tile cleared

    if (any)
    {
#if SPLAT_PADDED
        for (int row = low.y; row <= high.y; ++row)
            for (int column = low.x; column <= high.x; ++column)
                WriteCell(tx + column, ty + row, ox, oy, w, h, keyX, keyY);
        if (pads)
        {
            [unroll] for (uint k = 0u; k < 9u; ++k)
            {
                if (k != 4u)
                    WriteCell(tx + int(k % 3u) - 1, ty + int(k / 3u) - 1, ox, oy, w, h, padKeyX, padKeyY);
            }
        }
#else
        [unroll] for (uint k = 0; k < 4; ++k)
        {
            const int x = tx + int(k & 1u), y = ty + int((k >> 1) & 1u);
            if (x < 0 || y < 0 || x >= int(dstSize.x) || y >= int(dstSize.y)) continue;
            const int lx = x - ox, ly = y - oy;
            if (lx >= 0 && ly >= 0 && lx < w && ly < h)
            {
                const uint slot = uint(ly * w + lx);
                InterlockedMax(tileX[slot], keyX);
                InterlockedMax(tileY[slot], keyY);
            }
            else
            {
                uint ignored;
                Target.InterlockedMax(uint(y * int(dstSize.x) + x) * 4u, keyX, ignored);
                Target.InterlockedMax(uint((y + int(dstSize.y)) * int(dstSize.x) + x) * 4u, keyY, ignored);
            }
        }
#endif
    }
    GroupMemoryBarrierWithGroupSync(); // Barrier 3: splats complete

    // Linear flush over compact stride-w tile: skip empty cells before division, avoid % via multiply-sub
    const uint uw = uint(w);
    for (uint e = index; e < boxN; e += 128u)
    {
        const uint vx = tileX[e];
        if ((vx & 0x80000000u) == 0u) continue;
        const uint ly = e / uw;
        const uint lx = e - ly * uw;
        const int x = ox + int(lx), y = oy + int(ly);
        if (x < 0 || y < 0 || x >= int(dstSize.x) || y >= int(dstSize.y)) continue;
        uint ignored;
        Target.InterlockedMax(uint(y * int(dstSize.x) + x) * 4u, vx, ignored);
        Target.InterlockedMax(uint((y + int(dstSize.y)) * int(dstSize.x) + x) * 4u, tileY[e], ignored);
    }
}
