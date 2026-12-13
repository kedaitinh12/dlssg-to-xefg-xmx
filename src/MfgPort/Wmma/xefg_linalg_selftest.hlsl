// SPDX-License-Identifier: MIT
//
// Standalone SM 6.10 DirectX Linear Algebra (dx::linalg) 16x16x16 INT8->INT32
// Wave Matrix GPU self-test shader.
//
// Computes C = A * B for the deterministic 16x16 signed int8 matrices A and B
// matching d3d12_native_wmma.h::SelfTestRefCell(row, col) (256/256 unique outputs,
// positive & negative inputs) and stores the 256 int32 results row-major into uOut[0..255].
//
// Compile with DXC 1.10+ (-T cs_6_10 -O3):
//   dxc.exe -T cs_6_10 -E main -O3 -DWAVE_SIZE=32 xefg_linalg_selftest.hlsl -Fo xefg_linalg_selftest.dxil

#include <dx/linalg.h>

using namespace dx::linalg;

#ifndef WAVE_SIZE
#define WAVE_SIZE 32
#endif

#if (WAVE_SIZE != 32) && (WAVE_SIZE != 64)
#error "WAVE_SIZE must be 32 or 64"
#endif

#define RS "UAV(u0)"

RWStructuredBuffer<int> uOut : register(u0);

groupshared uint gsA[64];
groupshared uint gsB[64];
groupshared uint gsC[256];

using MatrixA   = Matrix<ComponentType::I8,  16, 16, MatrixUse::A,           MatrixScope::Wave>;
using MatrixB   = Matrix<ComponentType::I8,  16, 16, MatrixUse::B,           MatrixScope::Wave>;
using MatrixAcc = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

int TestA(uint i, uint k)
{
    return int((i * 23u + k * 11u + ((i * k) & 15u) * 3u) % 199u) - 99;
}

int TestB(uint k, uint j)
{
    return int((k * 29u + j * 13u + ((k ^ j) * 5u)) % 199u) - 99;
}

uint Pack4S8(int b0, int b1, int b2, int b3)
{
    return (uint(b0) & 0xFFu)
         | ((uint(b1) & 0xFFu) << 8u)
         | ((uint(b2) & 0xFFu) << 16u)
         | ((uint(b3) & 0xFFu) << 24u);
}

[RootSignature(RS)]
[WaveSize(WAVE_SIZE)]
[numthreads(WAVE_SIZE, 1, 1)]
void main(uint tid : SV_GroupIndex)
{
    for (uint idx = tid; idx < 64u; idx += uint(WAVE_SIZE))
    {
        const uint row = idx >> 2u;
        const uint k0  = (idx & 3u) * 4u;
        gsA[idx] = Pack4S8(TestA(row, k0 + 0u), TestA(row, k0 + 1u), TestA(row, k0 + 2u), TestA(row, k0 + 3u));

        const uint col = idx >> 2u;
        gsB[idx] = Pack4S8(TestB(k0 + 0u, col), TestB(k0 + 1u, col), TestB(k0 + 2u, col), TestB(k0 + 3u, col));
    }
    GroupMemoryBarrierWithGroupSync();

    MatrixA aMat = MatrixA::Load(gsA, 0u, 16u, MatrixLayout::RowMajor);
    MatrixB bMat = MatrixB::Load(gsB, 0u, 16u, MatrixLayout::ColMajor);
    MatrixAcc acc = MatrixAcc::Splat(0);
    acc.MultiplyAccumulate(aMat, bMat);
    acc.Store(gsC, 0u, 16u, MatrixLayout::RowMajor);
    GroupMemoryBarrierWithGroupSync();

    for (uint idx = tid; idx < 256u; idx += uint(WAVE_SIZE))
        uOut[idx] = asint(gsC[idx]);
}
