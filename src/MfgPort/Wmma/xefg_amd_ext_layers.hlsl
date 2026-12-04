// SPDX-License-Identifier: MIT
//
// Full 17-layer AMD D3D12 Driver Extension (AmdExtD3DShaderIntrinsics, Wave32 INT8 16x16x16 WMMA)
// compute shader template for all XeFG ported layers on AMD RDNA 4 (default) and RDNA 3 (-DAMD_EXT_RDNA3=1):
//   - Family 0: PoolConv (8 layers: aa016078, 198d6bf8, dcd8becf, efbe3788, 50f0c205, a3c3caa1, 9481d452, 06e97933)
//   - Family 1: UpSkip Decoder (3 layers: 3ed03daf, 748b0baf, cb391582)
//   - Family 2: Flow (6 layers: fc1b8a04, 3459485, 3452733, 55e5d6b9, 34517926, 3453044)
//
// v17r29 design:
//   - Cooperative 1x LDS staging (winU32 + wsmU32, matching SM 6.10 LinAlg) eliminates redundant texture
//     and weight fetches across 3x3 taps and waves while preserving bit-exact XeFG math.
//   - Keeps [WaveSize(32)] as required by AMD AGS WMMA intrinsics and wave-private epiU32.
//   - Supports both RDNA 4 (AMD_EXT_RDNA3=0: 8 K-bytes/lane, C row = h*8 + r) and
//     RDNA 3 (AMD_EXT_RDNA3=1: 16 K-bytes/lane, C row = r*2 + h).
//   - Runs on standard AMD Adrenalin drivers with -T cs_6_6 (no Agility SDK 1.621 required).
//
// Compiled per layer via tools/GenerateXeFgNativeWmma17.ps1 into:
//   RDNA 4: <Output>\amd_ext\<program>.dxil
//   RDNA 3: <Output>\amd_ext_rdna3\<program>.dxil

#ifndef LAYER_FAMILY
#define LAYER_FAMILY 0 // 0 = PoolConv, 1 = UpSkip Decoder, 2 = Flow
#endif

#ifndef LAYER_IN
#define LAYER_IN 1
#endif

#ifndef LAYER_OUT
#define LAYER_OUT 1
#endif

#ifndef LAYER_BIAS
#define LAYER_BIAS 0
#endif

#ifndef LAYER_POOL
#define LAYER_POOL 0
#endif

#ifndef LAYER_RELU
#define LAYER_RELU 0
#endif

#ifndef LAYER_TILE_H
#define LAYER_TILE_H 16
#endif

#ifndef LAYER_ZSPLIT
#define LAYER_ZSPLIT 1
#endif

#ifndef LAYER_ACC_BITS
#define LAYER_ACC_BITS 16
#endif

#ifndef LAYER_NT
#define LAYER_NT 4
#endif

#ifndef AMD_EXT_RDNA3
#define AMD_EXT_RDNA3 0
#endif

#if LAYER_FAMILY == 1
#define RS "DescriptorTable(SRV(t0), SRV(t4), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
           "RootConstants(num32BitConstants=4, b0), UAV(u0, space=2147420894)"
#elif LAYER_FAMILY == 2
#define RS "DescriptorTable(SRV(t0), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
           "RootConstants(num32BitConstants=12, b0), UAV(u0, space=2147420894)"
#else
#define RS "DescriptorTable(SRV(t0), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
           "RootConstants(num32BitConstants=4, b0), UAV(u0, space=2147420894)"
#endif

static const uint NUM_THREADS = 128u;
static const uint NUM_WAVES   = 4u; // Wave32 required by AMD AGS WMMA
#if LAYER_FAMILY == 0 && LAYER_POOL != 0
static const uint PY          = 2u;
#else
static const uint PY          = 1u;
#endif
static const int  WIN_W       = 18;
static const int  CONV_H      = LAYER_TILE_H * int(PY);
static const int  WIN_H       = CONV_H + 2;
static const int  WIN         = WIN_W * WIN_H;
static const uint ROWS_PER_W  = uint(LAYER_TILE_H) / NUM_WAVES;

Texture2DArray<uint4>   tInput   : register(t0);
StructuredBuffer<uint4> tWeights : register(t1);
StructuredBuffer<uint4> tScale   : register(t2);
StructuredBuffer<uint4> tBias    : register(t3);
#if LAYER_FAMILY == 1
Texture2DArray<uint4>   tSkip    : register(t4);
#endif
#if LAYER_FAMILY == 2 && LAYER_OUT == 8
RWTexture2DArray<uint2> uOutput  : register(u0);
#else
RWTexture2DArray<uint4> uOutput  : register(u0);
#endif

cbuffer RootConstants : register(b0)
{
#if LAYER_FAMILY == 2
    uint4 cWords[3];
#else
    uint4 cWords[1];
#endif
};

// AMD Shader Intrinsics magic UAV (intercepted by amdxc64.dll when IAmdExtD3DShaderIntrinsics::Enable() is active)
RWByteAddressBuffer AmdExtD3DShaderIntrinsicsUAV : register(u0, space2147420894);

// Cooperative 1x LDS staging for inputs and weights + wave-private epilogue staging
groupshared uint winU32[WIN * 4];
#if LAYER_FAMILY == 2
static const uint N_TILES = uint(LAYER_NT / 2);
groupshared uint wsmU32[N_TILES * 9u * 64u];
#else
static const int ZPER = LAYER_OUT / LAYER_ZSPLIT;
groupshared uint wsmU32[9u * 64u];
#endif
groupshared uint epiU32[NUM_WAVES * 256u];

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
// C += A * B, 16x16x16 signed int8 -> int32 (Wave32 RDNA 4 layout: 8 K-bytes per lane):
//   A: row (lane % 16), K = (lane / 16) * 8 .. +7 in a.x, a.y
//   B: col (lane % 16), K = (lane / 16) * 8 .. +7 in b.x, b.y
//   C: col (lane % 16), rows (lane / 16) * 8 + r in c[r]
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

int SByte(uint w, uint k)
{
    uint shift = k * 8u;
    int b = int((w >> shift) & 0xFFu);
    return (b >= 128) ? (b - 256) : b;
}

int Div16Signed(int v)
{
    return (v >= 0) ? (v >> 4) : -((-v) >> 4);
}

uint4 FetchInputDim(int x, int y, int slice, uint inW, uint inH, uint inD)
{
    if (x < 0 || y < 0 || slice < 0 || uint(x) >= inW || uint(y) >= inH || uint(slice) >= inD)
        return uint4(0u, 0u, 0u, 0u);
    return tInput.Load(int4(x, y, slice, 0));
}

#if LAYER_FAMILY != 2
uint RequantFloat(int acc, float s, float b, int lo)
{
    int q = int(mad(float(acc), s, b));
    return uint(clamp(q, lo, 127)) & 0xFFu;
}

#if LAYER_FAMILY == 1
uint4 FetchSkipDim(int x, int y, int slice, uint skipW, uint skipH, uint skipD)
{
    if (x < 0 || y < 0 || slice < 0 || uint(x) >= skipW || uint(y) >= skipH || uint(slice) >= skipD)
        return uint4(0u, 0u, 0u, 0u);
    return tSkip.Load(int4(x, y, slice, 0));
}

uint UpSkipBilinearWord(uint aw, uint bw, uint cw, uint dw, uint sw)
{
    uint packed = 0u;
    [unroll]
    for (uint k = 0u; k < 4u; ++k)
    {
        int dot = 9 * SByte(aw, k) + 3 * (SByte(bw, k) + SByte(cw, k)) + SByte(dw, k);
        int v = clamp(SByte(sw, k) + Div16Signed(dot), 0, 127);
        packed |= (uint(v) & 0xFFu) << (k * 8u);
    }
    return packed;
}
#endif
#else
uint RequantFlow(int a, int ib, int neg, int lim, uint posMul, uint s1, uint s2, uint roundPos, uint roundNeg)
{
    int clamped = clamp(a + ib, -lim, lim - 1);
    bool isPos  = clamped >= 0;
    uint mul    = isPos ? posMul   : uint(neg);
    uint rnd    = isPos ? roundPos : roundNeg;
    int  sh     = int(isPos ? s1   : s2);
    int  val    = int(uint(clamped) * mul + rnd) >> sh;
    return uint(clamp(val, -128, 127)) & 0xFFu;
}
#endif

[RootSignature(RS)]
[WaveSize(32)]
[numthreads(128, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint waveIdx = tid >> 5u;
    const uint lane    = tid & 31u;
    const uint m       = lane & 15u;
    const uint h       = lane >> 4u;

    uint inW, inH, inD;
    tInput.GetDimensions(inW, inH, inD);

    uint outW, outH, outD;
    uOutput.GetDimensions(outW, outH, outD);

#if LAYER_FAMILY != 2
    // ---- Family 0 (PoolConv) & Family 1 (UpSkip Decoder) ----
    const uint tileW = (LAYER_FAMILY == 0 && LAYER_POOL != 0) ? 8u : 16u;
    const int X0     = int(groupID.x * tileW);
    const int Y0     = int(groupID.y) * LAYER_TILE_H;
    const int cx0    = (LAYER_FAMILY == 0 && LAYER_POOL != 0) ? (2 * X0) : X0;
    const int cy0    = (LAYER_FAMILY == 0 && LAYER_POOL != 0) ? (2 * Y0) : Y0;
    const int limitW = int(outW);
    const int limitH = int(outH);
    const int lo     = (LAYER_FAMILY == 1 || LAYER_RELU != 0) ? 0 : -128;
    const int zBegin = int(groupID.z) * ZPER;
#if LAYER_FAMILY == 1
    uint skipW, skipH, skipD;
    tSkip.GetDimensions(skipW, skipH, skipD);
    const int Wd     = int(cWords[0].x);
    const int Hd     = int(cWords[0].y);
#endif

    for (int z = zBegin; z < zBegin + ZPER; ++z)
    {
        uint acc[ROWS_PER_W][PY][8];
        [unroll]
        for (uint r = 0u; r < ROWS_PER_W; ++r)
        {
            [unroll]
            for (uint py = 0u; py < PY; ++py)
            {
                [unroll]
                for (uint j = 0u; j < 8u; ++j)
                    acc[r][py][j] = 0u;
            }
        }

        for (int slice = 0; slice < LAYER_IN; ++slice)
        {
            // Cooperatively stage input window into winU32 (1x fetch per pixel)
            for (uint e = tid; e < uint(WIN); e += NUM_THREADS)
            {
                const int x = cx0 - 1 + (int(e) % WIN_W);
                const int y = cy0 - 1 + (int(e) / WIN_W);
#if LAYER_FAMILY == 1
                uint4 res = uint4(0u, 0u, 0u, 0u);
                if (x >= 0 && y >= 0 && x < Wd && y < Hd)
                {
                    int xn = x >> 1;
                    int yn = y >> 1;
                    int xf = ((x & 1) != 0) ? (xn + 1) : (xn - 1);
                    int yf = ((y & 1) != 0) ? (yn + 1) : (yn - 1);
                    uint4 a = FetchInputDim(xn, yn, slice, inW, inH, inD);
                    uint4 b = FetchInputDim(xf, yn, slice, inW, inH, inD);
                    uint4 c = FetchInputDim(xn, yf, slice, inW, inH, inD);
                    uint4 d = FetchInputDim(xf, yf, slice, inW, inH, inD);
                    uint4 s = FetchSkipDim(x, y, slice, skipW, skipH, skipD);
                    res = uint4(
                        UpSkipBilinearWord(a.x, b.x, c.x, d.x, s.x),
                        UpSkipBilinearWord(a.y, b.y, c.y, d.y, s.y),
                        UpSkipBilinearWord(a.z, b.z, c.z, d.z, s.z),
                        UpSkipBilinearWord(a.w, b.w, c.w, d.w, s.w));
                }
#else
                uint4 res = FetchInputDim(x, y, slice, inW, inH, inD);
#if LAYER_BIAS != 0
                res += uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
#endif
#endif
                winU32[e * 4u + 0u] = res.x;
                winU32[e * 4u + 1u] = res.y;
                winU32[e * 4u + 2u] = res.z;
                winU32[e * 4u + 3u] = res.w;
            }

            // Cooperatively stage Intel weights into ColMajor 16x16 per tap in wsmU32 (1x load per slice)
            const int block = z * LAYER_IN + slice;
            for (uint wIdx = tid; wIdx < 144u; wIdx += NUM_THREADS)
            {
                uint4 wv = tWeights[block * 144 + int(wIdx)];
                uint tap = wIdx >> 4u;
                uint rem = wIdx & 15u;
                uint w   = rem >> 2u;
                uint n0  = (rem & 3u) * 4u;
                uint dst = tap * 64u;
                wsmU32[dst + (n0 + 0u) * 4u + w] = wv.x;
                wsmU32[dst + (n0 + 1u) * 4u + w] = wv.y;
                wsmU32[dst + (n0 + 2u) * 4u + w] = wv.z;
                wsmU32[dst + (n0 + 3u) * 4u + w] = wv.w;
            }
            GroupMemoryBarrierWithGroupSync();

            [unroll]
            for (uint tap = 0u; tap < 9u; ++tap)
            {
                const uint dy = tap / 3u;
                const uint dx = tap % 3u;
#if AMD_EXT_RDNA3
                const uint bBase = tap * 64u + m * 4u;
                const uint4 bVal = uint4(wsmU32[bBase + 0u], wsmU32[bBase + 1u], wsmU32[bBase + 2u], wsmU32[bBase + 3u]);
#else
                const uint bBase = tap * 64u + m * 4u + h * 2u;
                const uint2 bVal = uint2(wsmU32[bBase + 0u], wsmU32[bBase + 1u]);
#endif
                [unroll]
                for (uint r = 0u; r < ROWS_PER_W; ++r)
                {
                    const uint outRow = waveIdx + r * NUM_WAVES;
                    [unroll]
                    for (uint py = 0u; py < PY; ++py)
                    {
                        const uint rowY = (PY > 1u) ? (2u * outRow + py) : outRow;
#if AMD_EXT_RDNA3
                        const uint aBase = ((rowY + dy) * uint(WIN_W) + dx + m) * 4u;
                        const uint4 aVal = uint4(winU32[aBase + 0u], winU32[aBase + 1u], winU32[aBase + 2u], winU32[aBase + 3u]);
#else
                        const uint aBase = ((rowY + dy) * uint(WIN_W) + dx + m) * 4u + h * 2u;
                        const uint2 aVal = uint2(winU32[aBase + 0u], winU32[aBase + 1u]);
#endif
                        MatMulAccI8(aVal, bVal, acc[r][py]);
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // Load scale & bias for this z-slice
        float sc[16];
        float bi[16];
        [unroll]
        for (uint g = 0u; g < 4u; ++g)
        {
            uint4 sv = tScale[z * 4 + int(g)];
            uint4 bv = tBias[z * 4 + int(g)];
            sc[g * 4u + 0u] = asfloat(sv.x); sc[g * 4u + 1u] = asfloat(sv.y);
            sc[g * 4u + 2u] = asfloat(sv.z); sc[g * 4u + 3u] = asfloat(sv.w);
            bi[g * 4u + 0u] = asfloat(bv.x); bi[g * 4u + 1u] = asfloat(bv.y);
            bi[g * 4u + 2u] = asfloat(bv.z); bi[g * 4u + 3u] = asfloat(bv.w);
        }

        // Wave-private epilogue via epiU32 (wave-local GroupMemoryBarrier, no cross-wave sync)
        [unroll]
        for (uint r = 0u; r < ROWS_PER_W; ++r)
        {
            const uint epiBase = waveIdx * 256u;
#if LAYER_FAMILY == 0 && LAYER_POOL != 0
#if AMD_EXT_RDNA3
            // RDNA 3: C rows are interleaved (2*rr + h). Pool along Y in VGPRs, then pool along X in epiU32.
            [unroll]
            for (uint rr = 0u; rr < 8u; ++rr)
            {
                const int yMax = max(asint(acc[r][0][rr]), asint(acc[r][1][rr]));
                epiU32[epiBase + (rr * 2u + h) * 16u + m] = asuint(yMax);
            }
            GroupMemoryBarrier();

            if (lane < 8u)
            {
                const int Y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int X = X0 + int(lane);
                if (X < limitW && Y < limitH)
                {
                    const uint b0 = epiBase + (2u * lane + 0u) * 16u;
                    const uint b1 = epiBase + (2u * lane + 1u) * 16u;
                    uint words[4];
                    [unroll]
                    for (uint g = 0u; g < 4u; ++g)
                    {
                        uint packed = 0u;
                        [unroll]
                        for (uint c = 0u; c < 4u; ++c)
                        {
                            uint ch = g * 4u + c;
                            int aVal = max(asint(epiU32[b0 + ch]), asint(epiU32[b1 + ch]));
                            packed |= RequantFloat(aVal, sc[ch], bi[ch], lo) << (c * 8u);
                        }
                        words[g] = packed;
                    }
                    uOutput[uint3(uint(X), uint(Y), uint(z))] = uint4(words[0], words[1], words[2], words[3]);
                }
            }
            GroupMemoryBarrier();
#else
            // RDNA 4: adjacent X pixels (2*k, 2*k+1) live in the same lane's c[2*k], c[2*k+1] -> 2x2 max-pool in VGPRs.
            [unroll]
            for (uint k = 0u; k < 4u; ++k)
            {
                const int m0 = max(asint(acc[r][0][2u * k]), asint(acc[r][0][2u * k + 1u]));
                const int m1 = max(asint(acc[r][1][2u * k]), asint(acc[r][1][2u * k + 1u]));
                epiU32[epiBase + (h * 4u + k) * 16u + m] = asuint(max(m0, m1));
            }
            GroupMemoryBarrier();

            if (lane < 8u)
            {
                const int Y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int X = X0 + int(lane);
                if (X < limitW && Y < limitH)
                {
                    const uint base = epiBase + lane * 16u;
                    uint words[4];
                    [unroll]
                    for (uint g = 0u; g < 4u; ++g)
                    {
                        uint packed = 0u;
                        [unroll]
                        for (uint c = 0u; c < 4u; ++c)
                        {
                            uint ch = g * 4u + c;
                            int aVal = asint(epiU32[base + ch]);
                            packed |= RequantFloat(aVal, sc[ch], bi[ch], lo) << (c * 8u);
                        }
                        words[g] = packed;
                    }
                    uOutput[uint3(uint(X), uint(Y), uint(z))] = uint4(words[0], words[1], words[2], words[3]);
                }
            }
            GroupMemoryBarrier();
#endif
#else
            [unroll]
            for (uint rr = 0u; rr < 8u; ++rr)
            {
#if AMD_EXT_RDNA3
                const uint cRow = rr * 2u + h;
#else
                const uint cRow = h * 8u + rr;
#endif
                epiU32[epiBase + cRow * 16u + m] = acc[r][0][rr];
            }
            GroupMemoryBarrier();

            if (lane < 16u)
            {
                const int Y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int X = X0 + int(lane);
                if (X < limitW && Y < limitH)
                {
                    const uint base = epiBase + lane * 16u;
                    uint words[4];
                    [unroll]
                    for (uint g = 0u; g < 4u; ++g)
                    {
                        uint packed = 0u;
                        [unroll]
                        for (uint c = 0u; c < 4u; ++c)
                        {
                            uint ch = g * 4u + c;
                            int aVal = asint(epiU32[base + ch]);
                            packed |= RequantFloat(aVal, sc[ch], bi[ch], lo) << (c * 8u);
                        }
                        words[g] = packed;
                    }
                    uOutput[uint3(uint(X), uint(Y), uint(z))] = uint4(words[0], words[1], words[2], words[3]);
                }
            }
            GroupMemoryBarrier();
#endif
        }
    }

#else
    // ---- Family 2: Flow (IN=14/4, OUT=8/16, TILE_H=8, NT=4 -> 2 N=16 tiles) ----
    const int  Wd     = int(cWords[0].z);
    const int  Hd     = int(cWords[0].w);
    const int  Wout   = int(cWords[1].x);
    const int  Hout   = int(cWords[1].y);
    const uint posMul = cWords[2].y;
    const uint shifts = cWords[2].z;
    const uint sh1    = shifts & 31u;
    const uint sh2    = (shifts >> 8u) & 31u;
    const int  lim    = 1 << LAYER_ACC_BITS;
    const int  limitW = min(int(outW), Wout);
    const int  limitH = min(int(outH), Hout);
    const int  X0     = int(groupID.x) * 16;
    const int  Y0     = int(groupID.y) * LAYER_TILE_H;
    const int  n0     = int(groupID.z) * LAYER_NT;

    uint acc[ROWS_PER_W][N_TILES][8];
    [unroll]
    for (uint r = 0u; r < ROWS_PER_W; ++r)
    {
        [unroll]
        for (uint t = 0u; t < N_TILES; ++t)
        {
            [unroll]
            for (uint j = 0u; j < 8u; ++j)
                acc[r][t][j] = 0u;
        }
    }

    for (int step = 0; step < LAYER_IN; ++step)
    {
        // Cooperatively stage input window into winU32 (1x fetch per pixel)
        for (uint e = tid; e < uint(WIN); e += NUM_THREADS)
        {
            int x  = X0 - 1 + (int(e) % WIN_W);
            int ys = Y0 + (int(e) / WIN_W);
            uint4 v = uint4(0u, 0u, 0u, 0u);
            if (x >= 0 && x < Wd && ys >= 1 && ys <= Hd)
            {
#if LAYER_OUT == 8
                uint4 a = FetchInputDim(x, ys, 2 * step,     inW, inH, inD);
                uint4 b = FetchInputDim(x, ys, 2 * step + 1, inW, inH, inD);
                v = uint4(a.x, a.y, b.x, b.y);
#else
                v = FetchInputDim(x, ys, step, inW, inH, inD);
#endif
            }
            winU32[e * 4u + 0u] = v.x;
            winU32[e * 4u + 1u] = v.y;
            winU32[e * 4u + 2u] = v.z;
            winU32[e * 4u + 3u] = v.w;
        }

        // Cooperatively stage weights for both N=16 tiles into ColMajor wsmU32 (1x load per step)
        for (uint wIdx = tid; wIdx < uint(LAYER_NT * 72); wIdx += NUM_THREADS)
        {
            int nt    = int(wIdx) / 72;
            int group = (int(wIdx) % 72) / 36;
            int k     = int(wIdx) % 36;
            int ch    = (n0 + nt) * 8;
            int z     = ch / LAYER_OUT;
            int c     = ch % LAYER_OUT;
            int idx   = ((z * LAYER_IN + step) * (LAYER_OUT / 4) + (c / 4) + group) * 36 + k;
            uint4 wv  = tWeights[idx];

            uint nTile = uint(nt >> 1);
            uint baseN = uint((nt & 1) * 8 + group * 4);
            uint tap   = uint(k / 4);
            uint w     = uint(k & 3);
            uint dst   = nTile * 576u + tap * 64u;
            wsmU32[dst + (baseN + 0u) * 4u + w] = wv.x;
            wsmU32[dst + (baseN + 1u) * 4u + w] = wv.y;
            wsmU32[dst + (baseN + 2u) * 4u + w] = wv.z;
            wsmU32[dst + (baseN + 3u) * 4u + w] = wv.w;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint tap = 0u; tap < 9u; ++tap)
        {
            const uint dy = tap / 3u;
            const uint dx = tap % 3u;
#if AMD_EXT_RDNA3
            const uint b0Base = 0u * 576u + tap * 64u + m * 4u;
            const uint b1Base = 1u * 576u + tap * 64u + m * 4u;
            const uint4 b0 = uint4(wsmU32[b0Base + 0u], wsmU32[b0Base + 1u], wsmU32[b0Base + 2u], wsmU32[b0Base + 3u]);
            const uint4 b1 = uint4(wsmU32[b1Base + 0u], wsmU32[b1Base + 1u], wsmU32[b1Base + 2u], wsmU32[b1Base + 3u]);
#else
            const uint b0Base = 0u * 576u + tap * 64u + m * 4u + h * 2u;
            const uint b1Base = 1u * 576u + tap * 64u + m * 4u + h * 2u;
            const uint2 b0 = uint2(wsmU32[b0Base + 0u], wsmU32[b0Base + 1u]);
            const uint2 b1 = uint2(wsmU32[b1Base + 0u], wsmU32[b1Base + 1u]);
#endif
            [unroll]
            for (uint r = 0u; r < ROWS_PER_W; ++r)
            {
                const uint rowY = waveIdx + r * NUM_WAVES;
#if AMD_EXT_RDNA3
                const uint aBase = ((rowY + dy) * uint(WIN_W) + dx + m) * 4u;
                const uint4 aVal = uint4(winU32[aBase + 0u], winU32[aBase + 1u], winU32[aBase + 2u], winU32[aBase + 3u]);
#else
                const uint aBase = ((rowY + dy) * uint(WIN_W) + dx + m) * 4u + h * 2u;
                const uint2 aVal = uint2(winU32[aBase + 0u], winU32[aBase + 1u]);
#endif
                MatMulAccI8(aVal, b0, acc[r][0]);
                MatMulAccI8(aVal, b1, acc[r][1]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    const uint roundPos = 1u << ((sh1 + 31u) & 31u);
    const uint roundNeg = 1u << ((sh2 + 31u) & 31u);

    [unroll]
    for (uint t = 0u; t < N_TILES; ++t)
    {
        int ib[16];
        int ng[16];
        [unroll]
        for (uint g = 0u; g < 4u; ++g)
        {
            int ch4 = (n0 * 8 + int(t) * 16) + int(g) * 4;
            uint4 bv = tScale[ch4 >> 2];
            uint4 nv = tBias[ch4 >> 2];
            ib[g * 4u + 0u] = int(bv.x); ib[g * 4u + 1u] = int(bv.y);
            ib[g * 4u + 2u] = int(bv.z); ib[g * 4u + 3u] = int(bv.w);
            ng[g * 4u + 0u] = int(nv.x); ng[g * 4u + 1u] = int(nv.y);
            ng[g * 4u + 2u] = int(nv.z); ng[g * 4u + 3u] = int(nv.w);
        }

        [unroll]
        for (uint r = 0u; r < ROWS_PER_W; ++r)
        {
            const uint epiBase = waveIdx * 256u;
            [unroll]
            for (uint rr = 0u; rr < 8u; ++rr)
            {
#if AMD_EXT_RDNA3
                const uint cRow = rr * 2u + h;
#else
                const uint cRow = h * 8u + rr;
#endif
                epiU32[epiBase + cRow * 16u + m] = acc[r][t][rr];
            }
            GroupMemoryBarrier();

            if (lane < 16u)
            {
                const int y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int x = X0 + int(lane);
                if (x < limitW && y < limitH)
                {
                    const uint base = epiBase + lane * 16u;
                    uint words[4];
                    [unroll]
                    for (uint g = 0u; g < 4u; ++g)
                    {
                        uint packed = 0u;
                        [unroll]
                        for (uint c = 0u; c < 4u; ++c)
                        {
                            uint ch = g * 4u + c;
                            int aVal = asint(epiU32[base + ch]);
                            packed |= RequantFlow(aVal, ib[ch], ng[ch], lim, posMul, sh1, sh2, roundPos, roundNeg) << (c * 8u);
                        }
                        words[g] = packed;
                    }
#if LAYER_OUT == 8
                    uOutput[uint3(uint(x), uint(y + 1), uint(n0) + t * 2u + 0u)] = uint2(words[0], words[1]);
                    uOutput[uint3(uint(x), uint(y + 1), uint(n0) + t * 2u + 1u)] = uint2(words[2], words[3]);
#else
                    uOutput[uint3(uint(x), uint(y + 1), uint(n0 / 2) + t)] = uint4(words[0], words[1], words[2], words[3]);
#endif
                }
            }
            GroupMemoryBarrier();
        }
    }
#endif
}
