// SPDX-License-Identifier: MIT
//
// Standalone SM 6.10 Linear Algebra (dx::linalg::Matrix, MatrixScope::Wave) micro-benchmark shader
// modeling the exact 16x16x16 INT8->INT32 matrix multiply-accumulate workload of XeFG's 17 layers.
//
// Compiled per layer with DXC 1.10.2611+ (Agility SDK 1.621 Retail):
//   dxc.exe -I <dxc_dir>\include\hlsl -T cs_6_10 -E main -O3 -DLAYER_IN=... -DLAYER_OUT=... ...
//
// NOTE: Uses the real HLSL SM 6.10 Wave-scope Matrix API (<dx/linalg.h>):
//   Matrix<ComponentType::I8,  16, 16, MatrixUse::A,           MatrixScope::Wave>
//   Matrix<ComponentType::I8,  16, 16, MatrixUse::B,           MatrixScope::Wave>
//   Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>
//   acc.MultiplyAccumulate(matA, matB)

#include <dx/linalg.h>
using namespace dx::linalg;

#ifndef LAYER_FAMILY
#define LAYER_FAMILY 0 // 0 = PoolConv, 1 = UpSkip, 2 = Flow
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

#ifndef LAYER_POOL
#define LAYER_POOL 0
#endif

#ifndef LOCAL_SIZE_X
#if (LAYER_FAMILY != 2) && (LAYER_TILE_H >= 16)
#define LOCAL_SIZE_X 256
#else
#define LOCAL_SIZE_X 128
#endif
#endif

// Number of 16-channel output blocks computed per workgroup
#if LAYER_FAMILY == 2
#define Z_BLOCKS 2
#else
#define Z_BLOCKS ((LAYER_OUT) / (LAYER_ZSPLIT))
#endif

// Each Wave32 computes one 16x16 INT8->INT32 matrix tile (M=16 spatial pixels, N=16 out channels, K=16 in channels)
static const uint NUM_WAVES = LOCAL_SIZE_X / 32u;
static const uint TILE_M    = 16u;
static const uint TILE_N    = 16u;
static const uint TILE_K    = 16u;

// Total K-iterations per output tile = LAYER_IN slices * 9 spatial taps (3x3 convolution)
static const uint K_ITERS   = uint(LAYER_IN) * 9u;

// Activations (M x K_total int8, 128-byte aligned ByteAddressBuffer)
// Weights     (K_total x N int8, 128-byte aligned ByteAddressBuffer)
// Output      (M x N int32, 128-byte aligned RWByteAddressBuffer)
ByteAddressBuffer   gActBuf : register(t0);
ByteAddressBuffer   gWgtBuf : register(t1);
RWByteAddressBuffer gOutBuf : register(u0);

cbuffer BenchCB : register(b0)
{
    uint cActStrideBytes; // Row stride of A matrix in bytes (multiple of 16)
    uint cWgtStrideBytes; // Row stride of B matrix in bytes (multiple of 16)
    uint cOutStrideBytes; // Row stride of C matrix in bytes (multiple of 64)
    uint cActMask;        // Power-of-two - 1 tile index mask to keep accesses inside allocated buffer
    uint cVerifyTilesPerZ; // 0 = benchmark addressing; >0 = unique per-tile output slots for --verify
};

[WaveSize(32)]
[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint tid : SV_GroupIndex)
{
    using MatrixATy = Matrix<ComponentType::I8,  16, 16, MatrixUse::A,           MatrixScope::Wave>;
    using MatrixBTy = Matrix<ComponentType::I8,  16, 16, MatrixUse::B,           MatrixScope::Wave>;
    using MatrixCTy = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

    const uint waveIdx = tid >> 5u;
    const uint rawTile = (groupID.y * 256u + groupID.x) * NUM_WAVES + waveIdx;
    const uint tileId  = rawTile & cActMask;
    const uint actBase = tileId * (TILE_M * TILE_K); // 256 bytes per 16x16 int8 tile

    [unroll]
    for (uint zb = 0u; zb < uint(Z_BLOCKS); ++zb)
    {
        MatrixCTy acc = MatrixCTy::Splat(0);
        const uint wgtBaseZ = ((groupID.z * uint(Z_BLOCKS) + zb) & 15u) * (K_ITERS * TILE_K * TILE_N);

        for (uint k = 0u; k < K_ITERS; ++k)
        {
            const uint aOff = actBase + (k & 15u) * 16u;
            const uint bOff = wgtBaseZ + k * (TILE_K * TILE_N);

            MatrixATy matA = MatrixATy::Load(gActBuf, aOff, cActStrideBytes, MatrixLayout::RowMajor);
            MatrixBTy matB = MatrixBTy::Load(gWgtBuf, bOff, cWgtStrideBytes, MatrixLayout::RowMajor);
            acc.MultiplyAccumulate(matA, matB);
        }

        const uint outSlot = (cVerifyTilesPerZ != 0u)
            ? ((groupID.z * cVerifyTilesPerZ + rawTile) * uint(Z_BLOCKS) + zb)
            : ((tileId + zb) & cActMask);
        const uint outOff = outSlot * (TILE_M * TILE_N * 4u);
        acc.Store(gOutBuf, outOff, cOutStrideBytes, MatrixLayout::RowMajor);
    }
}
