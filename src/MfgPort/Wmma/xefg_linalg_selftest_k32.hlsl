// SPDX-License-Identifier: MIT
//
// SM 6.10 DirectX Linear Algebra (dx::linalg) 16x32x8 INT8->INT32 Wave32 GPU self-test (v17r81, NVIDIA RTX).
//
// Checks the shape and the loads exactly as xefg_linalg_layers.hlsl uses them with LINALG_K32=1:
//   - A (16x32) RowMajor from a window of 16-byte texels with a 16-byte stride, so row i is texel i and texel i + 1
//     (overlapping rows);
//   - B (32x8) ColMajor with a 32-byte stride, both 8-column halves of 16 output channels, zero rows in the middle;
//   - the 16x8 accumulators stored RowMajor into 16-word rows at word offsets 0 and 8.
//
// Texel t holds A(t, 0..7) in bytes 0..7 and A(t - 1, 8..15) in bytes 8..15, so row i reads
//   [A(i, 0..7), A(i - 1, 8..15), A(i + 1, 0..7), A(i, 8..15)].
// B's K rows are B(0..7, j), zeros, zeros, B(8..15, j), so C(i, j) = sum over k < 16 of A(i, k) * B(k, j): the same
// 256 values as xefg_linalg_selftest.hlsl and d3d12_native_wmma.h SelfTestRefCell(row, col), stored row-major into
// uOut[0..255]. A wrong K order, stride or half offset gives other values.
//
// Compile with DXC 1.10+ (-T cs_6_10 -O3):
//   dxc.exe -T cs_6_10 -E main -O3 xefg_linalg_selftest_k32.hlsl -Fo linalg_k32\xefg_linalg_selftest.dxil

#include <dx/linalg.h>

using namespace dx::linalg;

#define RS "UAV(u0)"

RWStructuredBuffer<int> uOut : register(u0);

// 17 texels of 4 words, plus one texel read only against zero weights. Sized 512 bytes: the DXIL validator wants the
// array to hold a full 16x32 A (it does not count the overlapping 16-byte stride); words past 18 texels stay zero.
groupshared uint gsW[128];
// [half][8 columns][8 words]
groupshared uint gsB[2 * 8 * 8];
groupshared uint gsC[256];

using MatrixA   = Matrix<ComponentType::I8,  16, 32, MatrixUse::A,           MatrixScope::Wave>;
using MatrixB   = Matrix<ComponentType::I8,  32,  8, MatrixUse::B,           MatrixScope::Wave>;
using MatrixAcc = Matrix<ComponentType::I32, 16,  8, MatrixUse::Accumulator, MatrixScope::Wave>;

int TestA(int i, int k)
{
    if (i < 0 || i > 15)
        return 0;
    return int((uint(i) * 23u + uint(k) * 11u + ((uint(i) * uint(k)) & 15u) * 3u) % 199u) - 99;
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
[WaveSize(32)]
[numthreads(32, 1, 1)]
void main(uint tid : SV_GroupIndex)
{
    // Window: word w of texel t
    for (uint idx = tid; idx < 128u; idx += 32u)
    {
        const int t  = int(idx >> 2u);
        const uint w = idx & 3u;
        const int k0 = int(w) * 4;
        uint v = 0u;
        if (t <= 16) // texel 17 (row 15's pair partner of a zero K half) and the size padding stay zero
        {
            if (w < 2u)
                v = Pack4S8(TestA(t, k0 + 0), TestA(t, k0 + 1), TestA(t, k0 + 2), TestA(t, k0 + 3));
            else
                v = Pack4S8(TestA(t - 1, k0 + 0), TestA(t - 1, k0 + 1), TestA(t - 1, k0 + 2), TestA(t - 1, k0 + 3));
        }
        gsW[idx] = v;
    }

    // B column (half h, column c) = output column j = h * 8 + c; word w covers K rows 4w..4w+3
    for (uint idx = tid; idx < 2u * 8u * 8u; idx += 32u)
    {
        const uint w = idx & 7u;
        const uint j = idx >> 3u;
        uint v = 0u;
        if (w < 2u)
        {
            const uint k0 = w * 4u;
            v = Pack4S8(TestB(k0 + 0u, j), TestB(k0 + 1u, j), TestB(k0 + 2u, j), TestB(k0 + 3u, j));
        }
        else if (w >= 6u)
        {
            const uint k0 = (w - 4u) * 4u; // K rows 24..31 hold B(8..15, j)
            v = Pack4S8(TestB(k0 + 0u, j), TestB(k0 + 1u, j), TestB(k0 + 2u, j), TestB(k0 + 3u, j));
        }
        gsB[idx] = v;
    }
    GroupMemoryBarrierWithGroupSync();

    const MatrixA aMat = MatrixA::Load(gsW, 0u, 16u, MatrixLayout::RowMajor);
    [unroll]
    for (uint h = 0u; h < 2u; ++h)
    {
        const MatrixB bMat = MatrixB::Load(gsB, h * 256u, 32u, MatrixLayout::ColMajor);
        MatrixAcc acc = MatrixAcc::Splat(0);
        acc.MultiplyAccumulate(aMat, bMat);
        acc.Store(gsC, h * 8u, 16u, MatrixLayout::RowMajor);
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint idx = tid; idx < 256u; idx += 32u)
        uOut[idx] = asint(gsC[idx]);
}
