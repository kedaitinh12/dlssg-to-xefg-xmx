// SPDX-License-Identifier: MIT
//
// Full 17-layer AMD D3D12 Driver Extension (AmdExtD3DShaderIntrinsics, Wave32 INT8 16x16x16 WMMA)
// compute shader template for all XeFG ported layers on AMD RDNA 4 (default) and RDNA 3 (-DAMD_EXT_RDNA3=1):
//   - Family 0: PoolConv (8 layers: aa016078, 198d6bf8, dcd8becf, efbe3788, 50f0c205, a3c3caa1, 9481d452, 06e97933)
//   - Family 1: UpSkip Decoder (3 layers: 3ed03daf, 748b0baf, cb391582)
//   - Family 2: Flow (6 layers: fc1b8a04, 3459485, 3452733, 55e5d6b9, 34517926, 3453044)
//
// v17r34 optimizations (distilled from dlssg-to-xefg-master + vulkan/coopmat):
//   1. Transposed GEMM C (16 oc x 16 px) = W (16 oc x 16 ic) x X (16 ic x 16 px):
//      each lane owns 1 pixel x 8 output channels -> ZERO-LDS epilogue & ZERO-LDS 2x2 max-pool
//      via WaveReadLaneAt(lane ^ 16u) / WaveReadLaneAt(lane ^ 1u) + Channels8() on RDNA 3.
//      Flow OUT=8 writes uint2 directly from all 32 lanes with ZERO wave shuffle!
//   2. Adaptive workgroup sizing matching vulkan/coopmat: 256 threads (8 Wave32) for TILE_H=16
//      (halving VGPR pressure & doubling LDS load throughput), 128 threads (4 Wave32) for TILE_H<16.
//   3. Register double-buffering across 3x3 taps (prefetches tap+1 operands from LDS before WMMA).
//   4. Branchless int4 Bytes() vectorization in UpSkip bilinear staging + half-width scale/bias loads.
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
#ifndef AMD_EXT_PREFETCH
#define AMD_EXT_PREFETCH 1
#endif

#if LAYER_FAMILY == 1
#define RS "DescriptorTable(SRV(t0), SRV(t4), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
           "RootConstants(num32BitConstants=4, b0), UAV(u0, space=2147420894), RootConstants(num32BitConstants=2, b1)"
#elif LAYER_FAMILY == 2
#define RS "DescriptorTable(SRV(t0), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
           "RootConstants(num32BitConstants=12, b0), UAV(u0, space=2147420894), RootConstants(num32BitConstants=2, b1)"
#else
// PoolConv (family 0): XeFG's stock root signature for these layers is the same as family 1's,
// table 0 = [SRV(t0), SRV(t4), UAV(u0)]. libxess_fg fills that 3-descriptor table, and this RS
// replaces the stock one (rs_override), so u0 must stay at offset 2 even though t4 is unused here.
#define RS "DescriptorTable(SRV(t0), SRV(t4), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
           "RootConstants(num32BitConstants=4, b0), UAV(u0, space=2147420894), RootConstants(num32BitConstants=2, b1)"
#endif

#if LAYER_TILE_H >= 16
#define WG_THREADS 256
static const uint NUM_THREADS = 256u;
static const uint NUM_WAVES   = 8u; // 8 Wave32 waves, matching vulkan/coopmat local_x=256
#else
#define WG_THREADS 128
static const uint NUM_THREADS = 128u;
static const uint NUM_WAVES   = 4u; // 4 Wave32 waves, matching vulkan/coopmat local_x=128
#endif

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

// v17r58w: Stock dispatch bounds (x * intelW, y * intelH) bound at root parameter 4 so
// ceil-rounded partial tiles never write beyond the stock grid on padded textures.
cbuffer StockBounds : register(b1)
{
    uint stockW;
    uint stockH;
};

// AMD Shader Intrinsics magic UAV (intercepted by amdxc64.dll when IAmdExtD3DShaderIntrinsics::Enable() is active)
RWByteAddressBuffer AmdExtD3DShaderIntrinsicsUAV : register(u0, space2147420894);

// Cooperative 1x LDS staging for inputs and weights ONLY (zero LDS for epilogue!)
groupshared uint winU32[WIN * 4];
#if LAYER_FAMILY == 2
static const uint N_TILES = uint(LAYER_NT / 2);
groupshared uint wsmU32[N_TILES * 9u * 64u];
#else
static const int ZPER = LAYER_OUT / LAYER_ZSPLIT;
groupshared uint wsmU32[9u * 64u];
#if LAYER_FAMILY == 1
#if (LAYER_TILE_H & 1) != 0
#error "UpSkip half-res LDS staging requires even LAYER_TILE_H"
#endif
static const int HALF_W = 10;                       // [(X0>>1)-1 .. (X0>>1)+8] for X0 = 16*gx
static const int HALF_H = (LAYER_TILE_H >> 1) + 2;  // [(Y0>>1)-1 .. (Y0>>1)+(TILE_H>>1)]
static const int HALF_N = HALF_W * HALF_H;          // 100 texels (1600 B) @ TILE_H=16, 60 texels (960 B) @ TILE_H=8
groupshared uint4 halfU32[HALF_N];
#endif
#endif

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
// C (16 oc x 16 px) += W (16 oc x 16 ic) * X (16 ic x 16 px), Wave32 RDNA 3 layout:
//   W: output channel (lane % 16), K = 0..15 in a.xyzw
//   X: pixel (lane % 16),          K = 0..15 in b.xyzw
//   C: pixel (lane % 16),          output channels r * 2 + (lane / 16) in c[r]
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

// Convert RDNA 3 interleaved accumulator rows (2*r + h) into contiguous 8-channel halves (h*8 .. +7)
// per pixel via 4 WaveReadLaneAt(lane ^ 16u) shuffles — zero LDS!
void Channels8(int c[8], uint lane, out int s[8])
{
    const uint h    = lane >> 4u;
    const uint peer = lane ^ 16u;
    [unroll]
    for (uint j = 0u; j < 4u; ++j)
    {
        const int own   = (h != 0u) ? c[4u + j] : c[j];
        const int other = WaveReadLaneAt((h != 0u) ? c[j] : c[4u + j], peer);
        s[2u * j]      = (h == 0u) ? own : other;
        s[2u * j + 1u] = (h != 0u) ? own : other;
    }
}
#else
// C (16 oc x 16 px) += W (16 oc x 16 ic) * X (16 ic x 16 px), Wave32 RDNA 4 layout:
//   W: output channel (lane % 16), K = (lane / 16) * 8 .. +7 in a.xy
//   X: pixel (lane % 16),          K = (lane / 16) * 8 .. +7 in b.xy
//   C: pixel (lane % 16),          output channels (lane / 16) * 8 + r in c[r]
void MatMulAccI8(uint2 a, uint2 b, inout uint c[8])
{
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

int4 Unpack4S8(uint v)
{
    return int4(int(v << 24u) >> 24, int(v << 16u) >> 24, int(v << 8u) >> 24, int(v) >> 24);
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

uint2 Pack8Float(int s[8], float sc[8], float bi[8], int lo)
{
    const uint w0 =
        (RequantFloat(s[0], sc[0], bi[0], lo)) |
        (RequantFloat(s[1], sc[1], bi[1], lo) << 8u) |
        (RequantFloat(s[2], sc[2], bi[2], lo) << 16u) |
        (RequantFloat(s[3], sc[3], bi[3], lo) << 24u);
    const uint w1 =
        (RequantFloat(s[4], sc[4], bi[4], lo)) |
        (RequantFloat(s[5], sc[5], bi[5], lo) << 8u) |
        (RequantFloat(s[6], sc[6], bi[6], lo) << 16u) |
        (RequantFloat(s[7], sc[7], bi[7], lo) << 24u);
    return uint2(w0, w1);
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
    const int4 dot = 9 * Unpack4S8(aw) + 3 * (Unpack4S8(bw) + Unpack4S8(cw)) + Unpack4S8(dw);
    const uint4 u  = uint4(clamp(Unpack4S8(sw) + (dot / 16), 0, 127));
    return u.x | (u.y << 8u) | (u.z << 16u) | (u.w << 24u);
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

uint2 Pack8Flow(int s[8], int ib[8], int ng[8], int lim, uint posMul, uint s1, uint s2, uint roundPos, uint roundNeg)
{
    const uint w0 =
        (RequantFlow(s[0], ib[0], ng[0], lim, posMul, s1, s2, roundPos, roundNeg)) |
        (RequantFlow(s[1], ib[1], ng[1], lim, posMul, s1, s2, roundPos, roundNeg) << 8u) |
        (RequantFlow(s[2], ib[2], ng[2], lim, posMul, s1, s2, roundPos, roundNeg) << 16u) |
        (RequantFlow(s[3], ib[3], ng[3], lim, posMul, s1, s2, roundPos, roundNeg) << 24u);
    const uint w1 =
        (RequantFlow(s[4], ib[4], ng[4], lim, posMul, s1, s2, roundPos, roundNeg)) |
        (RequantFlow(s[5], ib[5], ng[5], lim, posMul, s1, s2, roundPos, roundNeg) << 8u) |
        (RequantFlow(s[6], ib[6], ng[6], lim, posMul, s1, s2, roundPos, roundNeg) << 16u) |
        (RequantFlow(s[7], ib[7], ng[7], lim, posMul, s1, s2, roundPos, roundNeg) << 24u);
    return uint2(w0, w1);
}
#endif

#if AMD_EXT_RDNA3
#define OP_TYPE uint4
#define LOAD_W(base_) uint4(wsmU32[(base_) + 0u], wsmU32[(base_) + 1u], wsmU32[(base_) + 2u], wsmU32[(base_) + 3u])
#define LOAD_X(base_) uint4(winU32[(base_) + 0u], winU32[(base_) + 1u], winU32[(base_) + 2u], winU32[(base_) + 3u])
#define K_OFF 0u
#else
#define OP_TYPE uint2
#define LOAD_W(base_) uint2(wsmU32[(base_) + 0u], wsmU32[(base_) + 1u])
#define LOAD_X(base_) uint2(winU32[(base_) + 0u], winU32[(base_) + 1u])
#define K_OFF (h * 2u)
#endif

[RootSignature(RS)]
[WaveSize(32)]
[numthreads(WG_THREADS, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint waveIdx = tid >> 5u;
    const uint lane    = tid & 31u;
    const uint m       = lane & 15u; // output channel (for W) / pixel x (for X & C)
    const uint h       = lane >> 4u; // 0 = channels 0..7, 1 = channels 8..15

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
    const int limitW = (stockW != 0u) ? min(int(outW), int(stockW)) : int(outW);
    const int limitH = (stockH != 0u) ? min(int(outH), int(stockH)) : int(outH);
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
#if LAYER_FAMILY == 1
            // v17r35: Overlap half-res tInput (100/60 texels vs 1296/720), tSkip, and tWeights before Barrier 1
            const int hx0 = (cx0 >> 1) - 1;
            const int hy0 = (cy0 >> 1) - 1;
            if (tid < uint(HALF_N))
            {
                const int hx = hx0 + (int(tid) % HALF_W);
                const int hy = hy0 + (int(tid) / HALF_W);
                halfU32[tid] = FetchInputDim(hx, hy, slice, inW, inH, inD);
            }

            uint4 s0 = uint4(0u, 0u, 0u, 0u);
            uint4 s1 = uint4(0u, 0u, 0u, 0u);
            const uint e0 = tid;
            const int  x0 = cx0 - 1 + (int(e0) % WIN_W);
            const int  y0 = cy0 - 1 + (int(e0) / WIN_W);
            const bool v0 = (e0 < uint(WIN)) && (x0 >= 0 && y0 >= 0 && x0 < Wd && y0 < Hd);
            if (v0)
                s0 = FetchSkipDim(x0, y0, slice, skipW, skipH, skipD);

            const uint e1 = tid + NUM_THREADS;
            const int  x1 = cx0 - 1 + (int(e1) % WIN_W);
            const int  y1 = cy0 - 1 + (int(e1) / WIN_W);
            const bool v1 = (e1 < uint(WIN)) && (x1 >= 0 && y1 >= 0 && x1 < Wd && y1 < Hd);
            if (v1)
                s1 = FetchSkipDim(x1, y1, slice, skipW, skipH, skipD);

            // Cooperatively stage Intel weights into [tap][oc][kWord] in wsmU32 (1x load per slice)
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

            // Bilinear upsample + skip add from halfU32 LDS into winU32 (zero global loads)
            if (e0 < uint(WIN))
            {
                uint4 res = uint4(0u, 0u, 0u, 0u);
                if (v0)
                {
                    const int  xn  = x0 >> 1;
                    const int  yn  = y0 >> 1;
                    const int  xf  = ((x0 & 1) != 0) ? (xn + 1) : (xn - 1);
                    const int  yf  = ((y0 & 1) != 0) ? (yn + 1) : (yn - 1);
                    const uint lxn = uint(xn - hx0);
                    const uint lxf = uint(xf - hx0);
                    const uint lyn = uint(yn - hy0);
                    const uint lyf = uint(yf - hy0);
                    const uint4 a  = halfU32[lyn * uint(HALF_W) + lxn];
                    const uint4 b  = halfU32[lyn * uint(HALF_W) + lxf];
                    const uint4 c  = halfU32[lyf * uint(HALF_W) + lxn];
                    const uint4 d  = halfU32[lyf * uint(HALF_W) + lxf];
                    res = uint4(
                        UpSkipBilinearWord(a.x, b.x, c.x, d.x, s0.x),
                        UpSkipBilinearWord(a.y, b.y, c.y, d.y, s0.y),
                        UpSkipBilinearWord(a.z, b.z, c.z, d.z, s0.z),
                        UpSkipBilinearWord(a.w, b.w, c.w, d.w, s0.w));
                }
                winU32[e0 * 4u + 0u] = res.x;
                winU32[e0 * 4u + 1u] = res.y;
                winU32[e0 * 4u + 2u] = res.z;
                winU32[e0 * 4u + 3u] = res.w;
            }
            if (e1 < uint(WIN))
            {
                uint4 res = uint4(0u, 0u, 0u, 0u);
                if (v1)
                {
                    const int  xn  = x1 >> 1;
                    const int  yn  = y1 >> 1;
                    const int  xf  = ((x1 & 1) != 0) ? (xn + 1) : (xn - 1);
                    const int  yf  = ((y1 & 1) != 0) ? (yn + 1) : (yn - 1);
                    const uint lxn = uint(xn - hx0);
                    const uint lxf = uint(xf - hx0);
                    const uint lyn = uint(yn - hy0);
                    const uint lyf = uint(yf - hy0);
                    const uint4 a  = halfU32[lyn * uint(HALF_W) + lxn];
                    const uint4 b  = halfU32[lyn * uint(HALF_W) + lxf];
                    const uint4 c  = halfU32[lyf * uint(HALF_W) + lxn];
                    const uint4 d  = halfU32[lyf * uint(HALF_W) + lxf];
                    res = uint4(
                        UpSkipBilinearWord(a.x, b.x, c.x, d.x, s1.x),
                        UpSkipBilinearWord(a.y, b.y, c.y, d.y, s1.y),
                        UpSkipBilinearWord(a.z, b.z, c.z, d.z, s1.z),
                        UpSkipBilinearWord(a.w, b.w, c.w, d.w, s1.w));
                }
                winU32[e1 * 4u + 0u] = res.x;
                winU32[e1 * 4u + 1u] = res.y;
                winU32[e1 * 4u + 2u] = res.z;
                winU32[e1 * 4u + 3u] = res.w;
            }
            GroupMemoryBarrierWithGroupSync();
#else
            // Cooperatively stage input window into winU32 (1x fetch per pixel)
            for (uint e = tid; e < uint(WIN); e += NUM_THREADS)
            {
                const int x = cx0 - 1 + (int(e) % WIN_W);
                const int y = cy0 - 1 + (int(e) / WIN_W);
                uint4 res = FetchInputDim(x, y, slice, inW, inH, inD);
#if LAYER_BIAS != 0
                res += uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u);
#endif
                winU32[e * 4u + 0u] = res.x;
                winU32[e * 4u + 1u] = res.y;
                winU32[e * 4u + 2u] = res.z;
                winU32[e * 4u + 3u] = res.w;
            }

            // Cooperatively stage Intel weights into [tap][oc][kWord] in wsmU32 (1x load per slice)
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
#endif

#if AMD_EXT_PREFETCH == 0
            // PF0 (opt-in A/B): direct 3x3 tap loads without register double-buffering (lower VGPR pressure).
            [unroll]
            for (uint tap = 0u; tap < 9u; ++tap)
            {
                const uint dy = tap / 3u;
                const uint dx = tap % 3u;
                const OP_TYPE wTap = LOAD_W(tap * 64u + m * 4u + K_OFF);
                OP_TYPE xTap[ROWS_PER_W][PY];
                [unroll]
                for (uint r = 0u; r < ROWS_PER_W; ++r)
                {
                    const uint outRow = waveIdx + r * NUM_WAVES;
                    [unroll]
                    for (uint py = 0u; py < PY; ++py)
                    {
                        const uint rowY = (PY > 1u) ? (2u * outRow + py) : outRow;
                        xTap[r][py] = LOAD_X(((rowY + dy) * uint(WIN_W) + dx + m) * 4u + K_OFF);
                    }
                }
                [unroll]
                for (uint r = 0u; r < ROWS_PER_W; ++r)
                {
                    [unroll]
                    for (uint py = 0u; py < PY; ++py)
                        MatMulAccI8(wTap, xTap[r][py], acc[r][py]);
                }
            }
#else
            // Register double-buffered 3x3 tap loop: C (oc x px) += W (oc x ic) * X (ic x px)
            OP_TYPE wBuf[2];
            OP_TYPE xBuf[2][ROWS_PER_W][PY];
            wBuf[0] = LOAD_W(m * 4u + K_OFF);
            [unroll]
            for (uint r = 0u; r < ROWS_PER_W; ++r)
            {
                const uint outRow = waveIdx + r * NUM_WAVES;
                [unroll]
                for (uint py = 0u; py < PY; ++py)
                {
                    const uint rowY = (PY > 1u) ? (2u * outRow + py) : outRow;
                    xBuf[0][r][py] = LOAD_X((rowY * uint(WIN_W) + m) * 4u + K_OFF);
                }
            }

            [unroll]
            for (uint tap = 0u; tap < 9u; ++tap)
            {
                const uint cur = tap & 1u;
                const uint nxt = cur ^ 1u;
                if (tap + 1u < 9u)
                {
                    const uint nt  = tap + 1u;
                    const uint ndy = nt / 3u;
                    const uint ndx = nt % 3u;
                    wBuf[nxt] = LOAD_W(nt * 64u + m * 4u + K_OFF);
                    [unroll]
                    for (uint r = 0u; r < ROWS_PER_W; ++r)
                    {
                        const uint outRow = waveIdx + r * NUM_WAVES;
                        [unroll]
                        for (uint py = 0u; py < PY; ++py)
                        {
                            const uint rowY = (PY > 1u) ? (2u * outRow + py) : outRow;
                            xBuf[nxt][r][py] = LOAD_X(((rowY + ndy) * uint(WIN_W) + ndx + m) * 4u + K_OFF);
                        }
                    }
                }
                [unroll]
                for (uint r = 0u; r < ROWS_PER_W; ++r)
                {
                    [unroll]
                    for (uint py = 0u; py < PY; ++py)
                        MatMulAccI8(wBuf[cur], xBuf[cur][r][py], acc[r][py]);
                }
            }
#endif
            GroupMemoryBarrierWithGroupSync();
        }

        // Load only this wave-half's 8 scale & bias values (h=0 -> ch 0..7, h=1 -> ch 8..15)
        float sc[8];
        float bi[8];
        {
            const uint4 sv0 = tScale[z * 4 + int(h * 2u + 0u)];
            const uint4 sv1 = tScale[z * 4 + int(h * 2u + 1u)];
            const uint4 bv0 = tBias[z * 4 + int(h * 2u + 0u)];
            const uint4 bv1 = tBias[z * 4 + int(h * 2u + 1u)];
            sc[0] = asfloat(sv0.x); sc[1] = asfloat(sv0.y); sc[2] = asfloat(sv0.z); sc[3] = asfloat(sv0.w);
            sc[4] = asfloat(sv1.x); sc[5] = asfloat(sv1.y); sc[6] = asfloat(sv1.z); sc[7] = asfloat(sv1.w);
            bi[0] = asfloat(bv0.x); bi[1] = asfloat(bv0.y); bi[2] = asfloat(bv0.z); bi[3] = asfloat(bv0.w);
            bi[4] = asfloat(bv1.x); bi[5] = asfloat(bv1.y); bi[6] = asfloat(bv1.z); bi[7] = asfloat(bv1.w);
        }

        // ZERO-LDS, barrier-free epilogue (including 2x2 max-pool in VGPRs via lane ^ 1u!)
        [unroll]
        for (uint r = 0u; r < ROWS_PER_W; ++r)
        {
            int raw[8];
#if LAYER_FAMILY == 0 && LAYER_POOL != 0
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
            {
                const int yMax = max(asint(acc[r][0][i]), asint(acc[r][1][i]));
                raw[i] = max(yMax, WaveReadLaneAt(yMax, lane ^ 1u));
            }
#else
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                raw[i] = asint(acc[r][0][i]);
#endif
            int sums[8];
#if AMD_EXT_RDNA3
            Channels8(raw, lane, sums);
#else
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                sums[i] = raw[i];
#endif
            const uint2 halfW = Pack8Float(sums, sc, bi, lo);
            const uint2 peerW = WaveReadLaneAt(halfW, lane ^ 16u);
#if LAYER_FAMILY == 0 && LAYER_POOL != 0
            if (h == 0u && (m & 1u) == 0u)
            {
                const int Y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int X = X0 + int(m >> 1u);
                if (X < limitW && Y < limitH)
                    uOutput[uint3(uint(X), uint(Y), uint(z))] = uint4(halfW.x, halfW.y, peerW.x, peerW.y);
            }
#else
            if (h == 0u)
            {
                const int Y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int X = X0 + int(m);
                if (X < limitW && Y < limitH)
                    uOutput[uint3(uint(X), uint(Y), uint(z))] = uint4(halfW.x, halfW.y, peerW.x, peerW.y);
            }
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
    const int  baseLimitW = min(int(outW), Wout);
    const int  baseLimitH = min(int(outH), Hout);
    const int  limitW = (stockW != 0u) ? min(baseLimitW, int(stockW)) : baseLimitW;
    const int  limitH = (stockH != 0u) ? min(baseLimitH, int(stockH)) : baseLimitH;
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

        // Cooperatively stage weights for both N=16 tiles into [nTile][tap][oc][kWord] in wsmU32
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

#if AMD_EXT_PREFETCH == 0
        // PF0 (opt-in A/B): direct 3x3 tap loads without register double-buffering (lower VGPR pressure).
        [unroll]
        for (uint tap = 0u; tap < 9u; ++tap)
        {
            const uint dy = tap / 3u;
            const uint dx = tap % 3u;
            const OP_TYPE w0Tap = LOAD_W(0u * 576u + tap * 64u + m * 4u + K_OFF);
            const OP_TYPE w1Tap = LOAD_W(1u * 576u + tap * 64u + m * 4u + K_OFF);
            OP_TYPE xTap[ROWS_PER_W];
            [unroll]
            for (uint r = 0u; r < ROWS_PER_W; ++r)
            {
                const uint rowY = waveIdx + r * NUM_WAVES;
                xTap[r] = LOAD_X(((rowY + dy) * uint(WIN_W) + dx + m) * 4u + K_OFF);
            }
            [unroll]
            for (uint r = 0u; r < ROWS_PER_W; ++r)
            {
                MatMulAccI8(w0Tap, xTap[r], acc[r][0]);
                MatMulAccI8(w1Tap, xTap[r], acc[r][1]);
            }
        }
#else
        // Register double-buffered 3x3 tap loop: C (oc x px) += W (oc x ic) * X (ic x px)
        OP_TYPE w0Buf[2], w1Buf[2];
        OP_TYPE xBuf[2][ROWS_PER_W];
        w0Buf[0] = LOAD_W(0u * 576u + m * 4u + K_OFF);
        w1Buf[0] = LOAD_W(1u * 576u + m * 4u + K_OFF);
        [unroll]
        for (uint r = 0u; r < ROWS_PER_W; ++r)
        {
            const uint rowY = waveIdx + r * NUM_WAVES;
            xBuf[0][r] = LOAD_X((rowY * uint(WIN_W) + m) * 4u + K_OFF);
        }

        [unroll]
        for (uint tap = 0u; tap < 9u; ++tap)
        {
            const uint cur = tap & 1u;
            const uint nxt = cur ^ 1u;
            if (tap + 1u < 9u)
            {
                const uint nt  = tap + 1u;
                const uint ndy = nt / 3u;
                const uint ndx = nt % 3u;
                w0Buf[nxt] = LOAD_W(0u * 576u + nt * 64u + m * 4u + K_OFF);
                w1Buf[nxt] = LOAD_W(1u * 576u + nt * 64u + m * 4u + K_OFF);
                [unroll]
                for (uint r = 0u; r < ROWS_PER_W; ++r)
                {
                    const uint rowY = waveIdx + r * NUM_WAVES;
                    xBuf[nxt][r] = LOAD_X(((rowY + ndy) * uint(WIN_W) + ndx + m) * 4u + K_OFF);
                }
            }
            [unroll]
            for (uint r = 0u; r < ROWS_PER_W; ++r)
            {
                MatMulAccI8(w0Buf[cur], xBuf[cur][r], acc[r][0]);
                MatMulAccI8(w1Buf[cur], xBuf[cur][r], acc[r][1]);
            }
        }
#endif
        GroupMemoryBarrierWithGroupSync();
    }

    const uint roundPos = 1u << ((sh1 + 31u) & 31u);
    const uint roundNeg = 1u << ((sh2 + 31u) & 31u);

    // ZERO-LDS, barrier-free Flow epilogue (OUT=8 writes uint2 directly from all 32 lanes with zero wave shuffle!)
    [unroll]
    for (uint t = 0u; t < N_TILES; ++t)
    {
        int ib[8];
        int ng[8];
        {
            const int ch4 = (n0 * 8 + int(t) * 16) + int(h * 8u);
            const uint4 bv0 = tScale[(ch4 >> 2) + 0];
            const uint4 bv1 = tScale[(ch4 >> 2) + 1];
            const uint4 nv0 = tBias[(ch4 >> 2) + 0];
            const uint4 nv1 = tBias[(ch4 >> 2) + 1];
            ib[0] = int(bv0.x); ib[1] = int(bv0.y); ib[2] = int(bv0.z); ib[3] = int(bv0.w);
            ib[4] = int(bv1.x); ib[5] = int(bv1.y); ib[6] = int(bv1.z); ib[7] = int(bv1.w);
            ng[0] = int(nv0.x); ng[1] = int(nv0.y); ng[2] = int(nv0.z); ng[3] = int(nv0.w);
            ng[4] = int(nv1.x); ng[5] = int(nv1.y); ng[6] = int(nv1.z); ng[7] = int(nv1.w);
        }

        [unroll]
        for (uint r = 0u; r < ROWS_PER_W; ++r)
        {
            int raw[8];
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                raw[i] = asint(acc[r][t][i]);
            int sums[8];
#if AMD_EXT_RDNA3
            Channels8(raw, lane, sums);
#else
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                sums[i] = raw[i];
#endif
            const uint2 halfW = Pack8Flow(sums, ib, ng, lim, posMul, sh1, sh2, roundPos, roundNeg);
            const int y = Y0 + int(waveIdx + r * NUM_WAVES);
            const int x = X0 + int(m);
#if LAYER_OUT == 8
            if (x < limitW && y < limitH)
                uOutput[uint3(uint(x), uint(y + 1), uint(n0) + t * 2u + h)] = halfW;
#else
            const uint2 peerW = WaveReadLaneAt(halfW, lane ^ 16u);
            if (h == 0u && x < limitW && y < limitH)
                uOutput[uint3(uint(x), uint(y + 1), uint(n0 / 2) + t)] = uint4(halfW.x, halfW.y, peerW.x, peerW.y);
#endif
        }
    }
#endif
}
