// SPDX-License-Identifier: MIT
//
// Standalone AMD D3D12 Driver Extension (AmdExtD3DShaderIntrinsics) 16x16x16 INT8->INT32
// Wave32 WMMA register-layout self-test shader (supports both RDNA 4 and RDNA 3).
//
// Shared between runtime startup verification (wmma_route.cpp::Install) and the Phase 0
// verification harness. Computes C = A * B for fixed signed int8 16x16 matrices A and B
// whose 256 int32 outputs are pairwise distinct (256/256 unique, both positive and negative
// signed inputs, zero zeros) and stores each lane's 8 accumulator registers at uOut[lane*8 + r].
//
// Layout variants:
//   - AMD_EXT_RDNA3 == 0 (default, RDNA 4 / gfx12):
//       Each lane holds 8 K-bytes (uint2: K = (lane/16)*8 .. +7).
//       Output C: row = (lane/16)*8 + r, col = lane % 16.
//   - AMD_EXT_RDNA3 != 0 (RDNA 3 / gfx11):
//       Each lane holds all 16 K-bytes (uint4: K = 0..15, duplicated across both wave halves).
//       Output C: row = r*2 + (lane/16), col = lane % 16.
//
// Caller MUST call IAmdExtD3DShaderIntrinsics::Enable() BEFORE CreateComputePipelineState.
//
// Compile with DXC (-T cs_6_6 -O3):
//   RDNA 4: dxc.exe -T cs_6_6 -E main -O3 xefg_amd_ext_selftest.hlsl -Fo xefg_amd_ext_selftest.dxil
//   RDNA 3: dxc.exe -T cs_6_6 -E main -O3 -DAMD_EXT_RDNA3=1 xefg_amd_ext_selftest.hlsl -Fo xefg_amd_ext_selftest_rdna3.dxil

#ifndef AMD_EXT_RDNA3
#define AMD_EXT_RDNA3 0
#endif

#define RS "UAV(u0), UAV(u0, space=2147420894)"

RWStructuredBuffer<int> uOut : register(u0);
RWByteAddressBuffer AmdExtD3DShaderIntrinsicsUAV : register(u0, space2147420894);

uint AmdMagic(uint opcode, uint phase, uint data, uint arg0, uint arg1)
{
    uint code = (0x5u << 28) | ((data & 0xFFFFu) << 8) | ((phase & 0x3u) << 24) | (opcode & 0xFFu);
    uint ret;
    AmdExtD3DShaderIntrinsicsUAV.InterlockedCompareExchange(code, arg0, arg1, ret);
    return ret;
}

uint MatrixIO(uint channel, uint reg, uint type)
{
    return channel | (reg << 4) | (type << 8);
}

#if AMD_EXT_RDNA3
#ifndef AMD_EXT_RDNA3_EMU
#define AMD_EXT_RDNA3_EMU 0
#endif
// C += A * B, 16x16x16 signed int8 -> int32 (Wave32 RDNA 3 layout: 16 K-bytes per lane).
// When AMD_EXT_RDNA3_EMU=1, emulates the exact RDNA 3 register layout on RDNA 4 hardware using
// WaveReadLaneAt(lane ^ 16u) so RDNA 3 input/epilogue/pool logic can be verified byte-exact on RX 9000.
void MatMulAccI8(uint4 a, uint4 b, inout uint c[8])
{
    const uint MulAcc = 0x28u, RegA = 1u, RegB = 2u, RegC = 3u, OpI32I8 = 0xCu;
#if AMD_EXT_RDNA3_EMU
    const uint lane = WaveGetLaneIndex();
    const uint h    = lane >> 4u;
    const uint peerLane = lane ^ 16u;
    uint peerIn[8];
    [unroll]
    for (uint i = 0u; i < 8u; ++i)
        peerIn[i] = WaveReadLaneAt(c[i], peerLane);

    uint c4[8];
    if (h == 0u)
    {
        c4[0] = c[0]; c4[1] = peerIn[0];
        c4[2] = c[1]; c4[3] = peerIn[1];
        c4[4] = c[2]; c4[5] = peerIn[2];
        c4[6] = c[3]; c4[7] = peerIn[3];
    }
    else
    {
        c4[0] = peerIn[4]; c4[1] = c[4];
        c4[2] = peerIn[5]; c4[3] = c[5];
        c4[4] = peerIn[6]; c4[5] = c[6];
        c4[6] = peerIn[7]; c4[7] = c[7];
    }

    const uint2 a4 = (h == 0u) ? a.xy : a.zw;
    const uint2 b4 = (h == 0u) ? b.xy : b.zw;
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 0u, RegA), a4.x, a4.y);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 0u, RegA), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 1u, RegA), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 1u, RegA), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 0u, RegB), b4.x, b4.y);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 0u, RegB), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 1u, RegB), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 1u, RegB), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 0u, RegC), c4[0], c4[1]);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 0u, RegC), c4[2], c4[3]);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 1u, RegC), c4[4], c4[5]);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 1u, RegC), c4[6], c4[7]);
    AmdMagic(MulAcc, 1u, OpI32I8, 0u, 0u);
    [unroll]
    for (uint r = 0u; r < 8u; ++r)
        c4[r] = AmdMagic(MulAcc, 2u, MatrixIO(r & 3u, r >> 2u, 0u), 0u, 0u);

    uint peerOut[8];
    [unroll]
    for (uint i = 0u; i < 8u; ++i)
        peerOut[i] = WaveReadLaneAt(c4[i], peerLane);

    if (h == 0u)
    {
        c[0] = c4[0];      c[1] = c4[2];      c[2] = c4[4];      c[3] = c4[6];
        c[4] = peerOut[0]; c[5] = peerOut[2]; c[6] = peerOut[4]; c[7] = peerOut[6];
    }
    else
    {
        c[0] = peerOut[1]; c[1] = peerOut[3]; c[2] = peerOut[5]; c[3] = peerOut[7];
        c[4] = c4[1];      c[5] = c4[3];      c[6] = c4[5];      c[7] = c4[7];
    }
#else
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 0u, RegA), a.x, a.y);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 0u, RegA), a.z, a.w);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 1u, RegA), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 1u, RegA), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 0u, RegB), b.x, b.y);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 0u, RegB), b.z, b.w);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 1u, RegB), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 1u, RegB), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 0u, RegC), c[0], c[1]);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 0u, RegC), c[2], c[3]);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 1u, RegC), c[4], c[5]);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 1u, RegC), c[6], c[7]);
    AmdMagic(MulAcc, 1u, OpI32I8, 0u, 0u);
    [unroll]
    for (uint r = 0u; r < 8u; ++r)
        c[r] = AmdMagic(MulAcc, 2u, MatrixIO(r & 3u, r >> 2u, 0u), 0u, 0u);
#endif
}
#else
// C += A * B, 16x16x16 signed int8 -> int32 (Wave32 RDNA 4 layout: 8 K-bytes per lane).
void MatMulAccI8(uint2 a, uint2 b, inout uint c[8])
{
    // Same AmdExtD3DShaderIntrinsics WaveMatrixMulAcc (0x28) sequence as xefg_amd_ext_phase0.hlsl
    // (and upstream dlssg-to-xefg XeFGConvWmma.hlsl, verified on RDNA 4).
    const uint MulAcc = 0x28u, RegA = 1u, RegB = 2u, RegC = 3u, OpI32I8 = 0xCu;
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 0u, RegA), a.x, a.y);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 0u, RegA), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 1u, RegA), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 1u, RegA), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 0u, RegB), b.x, b.y);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 0u, RegB), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 1u, RegB), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 1u, RegB), 0u, 0u);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 0u, RegC), c[0], c[1]);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 0u, RegC), c[2], c[3]);
    AmdMagic(MulAcc, 0u, MatrixIO(0u, 1u, RegC), c[4], c[5]);
    AmdMagic(MulAcc, 0u, MatrixIO(1u, 1u, RegC), c[6], c[7]);
    AmdMagic(MulAcc, 1u, OpI32I8, 0u, 0u);
    [unroll]
    for (uint r = 0u; r < 8u; ++r)
        c[r] = AmdMagic(MulAcc, 2u, MatrixIO(r & 3u, r >> 2u, 0u), 0u, 0u);
}
#endif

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
[WaveSize(32)]
[numthreads(32, 1, 1)]
void main(uint lane : SV_GroupIndex)
{
    const uint m = lane & 15u;
    uint c[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };

#if AMD_EXT_RDNA3
    const uint4 a = uint4(
        Pack4S8(TestA(m,  0u), TestA(m,  1u), TestA(m,  2u), TestA(m,  3u)),
        Pack4S8(TestA(m,  4u), TestA(m,  5u), TestA(m,  6u), TestA(m,  7u)),
        Pack4S8(TestA(m,  8u), TestA(m,  9u), TestA(m, 10u), TestA(m, 11u)),
        Pack4S8(TestA(m, 12u), TestA(m, 13u), TestA(m, 14u), TestA(m, 15u)));

    const uint4 b = uint4(
        Pack4S8(TestB( 0u, m), TestB( 1u, m), TestB( 2u, m), TestB( 3u, m)),
        Pack4S8(TestB( 4u, m), TestB( 5u, m), TestB( 6u, m), TestB( 7u, m)),
        Pack4S8(TestB( 8u, m), TestB( 9u, m), TestB(10u, m), TestB(11u, m)),
        Pack4S8(TestB(12u, m), TestB(13u, m), TestB(14u, m), TestB(15u, m)));
#else
    const uint h  = lane >> 4u;
    const uint k0 = h * 8u;

    const uint2 a = uint2(
        Pack4S8(TestA(m, k0 + 0u), TestA(m, k0 + 1u), TestA(m, k0 + 2u), TestA(m, k0 + 3u)),
        Pack4S8(TestA(m, k0 + 4u), TestA(m, k0 + 5u), TestA(m, k0 + 6u), TestA(m, k0 + 7u)));

    const uint2 b = uint2(
        Pack4S8(TestB(k0 + 0u, m), TestB(k0 + 1u, m), TestB(k0 + 2u, m), TestB(k0 + 3u, m)),
        Pack4S8(TestB(k0 + 4u, m), TestB(k0 + 5u, m), TestB(k0 + 6u, m), TestB(k0 + 7u, m)));
#endif

    MatMulAccI8(a, b, c);

    [unroll]
    for (uint r = 0u; r < 8u; ++r)
        uOut[lane * 8u + r] = asint(c[r]);
}
