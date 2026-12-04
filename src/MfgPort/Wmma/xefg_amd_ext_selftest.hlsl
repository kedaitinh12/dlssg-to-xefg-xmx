// SPDX-License-Identifier: MIT
//
// Standalone AMD D3D12 Driver Extension (AmdExtD3DShaderIntrinsics) 16x16x16 INT8->INT32
// Wave32 WMMA register-layout self-test shader.
//
// Shared between runtime startup verification (wmma_route.cpp::Install) and the Phase 0
// verification harness. Computes C = A * B for fixed signed int8 16x16 matrices A and B
// whose 256 int32 outputs are pairwise distinct (256/256 unique, both positive and negative
// signed inputs, zero zeros) and stores each lane's 8 accumulator registers at uOut[lane*8 + r].
//
// Caller MUST call IAmdExtD3DShaderIntrinsics::Enable() BEFORE CreateComputePipelineState.
//
// Compile with DXC (-T cs_6_6 -O3):
//   dxc.exe -T cs_6_6 -E main -O3 xefg_amd_ext_selftest.hlsl -Fo xefg_amd_ext_selftest.dxil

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
    const uint h = lane >> 4u;
    const uint k0 = h * 8u;

    const uint2 a = uint2(
        Pack4S8(TestA(m, k0 + 0u), TestA(m, k0 + 1u), TestA(m, k0 + 2u), TestA(m, k0 + 3u)),
        Pack4S8(TestA(m, k0 + 4u), TestA(m, k0 + 5u), TestA(m, k0 + 6u), TestA(m, k0 + 7u)));

    const uint2 b = uint2(
        Pack4S8(TestB(k0 + 0u, m), TestB(k0 + 1u, m), TestB(k0 + 2u, m), TestB(k0 + 3u, m)),
        Pack4S8(TestB(k0 + 4u, m), TestB(k0 + 5u, m), TestB(k0 + 6u, m), TestB(k0 + 7u, m)));

    uint c[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    MatMulAccI8(a, b, c);

    [unroll]
    for (uint r = 0u; r < 8u; ++r)
        uOut[lane * 8u + r] = asint(c[r]);
}
