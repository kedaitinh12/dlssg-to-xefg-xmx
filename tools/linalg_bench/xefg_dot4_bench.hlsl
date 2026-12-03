// SPDX-License-Identifier: MIT
//
// Standalone SM 6.6 dot4add_i8packed baseline shader matching the exact same 17 XeFG layer shapes
// and memory layout as xefg_linalg_bench.hlsl for 1-to-1 GPU timestamp comparison.

#ifndef LAYER_FAMILY
#define LAYER_FAMILY 0
#endif

#ifndef LAYER_IN
#define LAYER_IN 1
#endif

#ifndef LAYER_OUT
#define LAYER_OUT 1
#endif

#ifndef LAYER_TILE_H
#define LAYER_TILE_H 16
#endif

#ifndef LAYER_ZSPLIT
#define LAYER_ZSPLIT 1
#endif

#ifndef LOCAL_SIZE_X
#if (LAYER_FAMILY != 2) && (LAYER_TILE_H >= 16)
#define LOCAL_SIZE_X 256
#else
#define LOCAL_SIZE_X 128
#endif
#endif

#if LAYER_FAMILY == 2
#define Z_BLOCKS 2
#else
#define Z_BLOCKS ((LAYER_OUT) / (LAYER_ZSPLIT))
#endif

static const uint NUM_WAVES = LOCAL_SIZE_X / 32u;
static const uint TILE_M    = 16u;
static const uint TILE_N    = 16u;
static const uint TILE_K    = 16u;
static const uint K_ITERS   = uint(LAYER_IN) * 9u;

ByteAddressBuffer   gActBuf : register(t0);
ByteAddressBuffer   gWgtBuf : register(t1);
RWByteAddressBuffer gOutBuf : register(u0);

cbuffer BenchCB : register(b0)
{
    uint cActStrideBytes;
    uint cWgtStrideBytes;
    uint cOutStrideBytes;
    uint cActMask;
    uint cVerifyTilesPerZ; // 0 = benchmark addressing; >0 = unique per-tile output slots for --verify
};

[WaveSize(32)]
[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint waveIdx = tid >> 5u;
    const uint lane    = tid & 31u;
    const uint px      = lane & 15u;       // 0..15 spatial row (M)
    const uint halfCh  = lane >> 4u;       // 0 or 1 (8 output channels each)
    const uint rawTile = (groupID.y * 256u + groupID.x) * NUM_WAVES + waveIdx;
    const uint tileId  = rawTile & cActMask;
    const uint actBase = tileId * (TILE_M * TILE_K);

    [unroll]
    for (uint zb = 0u; zb < uint(Z_BLOCKS); ++zb)
    {
        int acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        const uint wgtBaseZ = ((groupID.z * uint(Z_BLOCKS) + zb) & 15u) * (K_ITERS * TILE_K * TILE_N);

        for (uint k = 0u; k < K_ITERS; ++k)
        {
            const uint aOff = actBase + px * cActStrideBytes + (k & 15u) * 16u;
            uint4 act4 = gActBuf.Load4(aOff);
            const uint bBase = wgtBaseZ + k * (TILE_K * TILE_N) + halfCh * (8u * 16u);

            [unroll]
            for (uint r = 0u; r < 8u; ++r)
            {
                uint4 w4 = gWgtBuf.Load4(bBase + r * 16u);
                int s = acc[r];
                s = dot4add_i8packed(act4.x, w4.x, s);
                s = dot4add_i8packed(act4.y, w4.y, s);
                s = dot4add_i8packed(act4.z, w4.z, s);
                s = dot4add_i8packed(act4.w, w4.w, s);
                acc[r] = s;
            }
        }

        const uint outSlot = (cVerifyTilesPerZ != 0u)
            ? ((groupID.z * cVerifyTilesPerZ + rawTile) * uint(Z_BLOCKS) + zb)
            : ((tileId + zb) & cActMask);
        const uint outOff = outSlot * (TILE_M * TILE_N * 4u)
                          + px * cOutStrideBytes + halfCh * 32u;
        gOutBuf.Store4(outOff + 0u,  uint4(asuint(acc[0]), asuint(acc[1]), asuint(acc[2]), asuint(acc[3])));
        gOutBuf.Store4(outOff + 16u, uint4(asuint(acc[4]), asuint(acc[5]), asuint(acc[6]), asuint(acc[7])));
    }
}
