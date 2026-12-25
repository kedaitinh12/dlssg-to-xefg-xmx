// SPDX-License-Identifier: MIT
//
// Phase 0 full-pipeline AMD D3D12 Driver Extension (AmdExtD3DShaderIntrinsics, Wave32 INT8 16x16x16 WMMA)
// compute shader for XeFG layers 3452733 (Flow, Family 2, IN=14, OUT=8, TILE_H=8) and 3ed03daf
// (UpSkip Decoder, Family 1, IN=1, OUT=1, TILE_H=16) on AMD RDNA 4 (default) and RDNA 3 (-DAMD_EXT_RDNA3=1).
//
// v17r34 optimizations (parity with xefg_amd_ext_layers.hlsl):
//   - Transposed GEMM C (oc x px) = W (oc x ic) x X (ic x px) -> ZERO-LDS epilogue via WaveReadLaneAt
//     (and Channels8() on RDNA 3); Flow OUT=8 writes uint2 directly from all 32 lanes with zero shuffle.
//   - 256 threads (8 Wave32) for TILE_H=16 (3ed03daf), 128 threads (4 Wave32) for TILE_H=8 (3452733).
//   - Register double-buffering across 3x3 taps + branchless int4 UpSkip bilinear staging.
//
// Compile with DXC (-T cs_6_6 -O3):
//   RDNA 4: dxc.exe -T cs_6_6 -E main -O3 -DLAYER_FAMILY=2 -DLAYER_IN=14 -DLAYER_OUT=8 -DLAYER_TILE_H=8 \
//           -DLAYER_ACC_BITS=19 -DLAYER_NT=4 xefg_amd_ext_phase0.hlsl -Fo 3452733_amd_ext.dxil
//   RDNA 3: add -DAMD_EXT_RDNA3=1 (and -DAMD_EXT_RDNA3_EMU=1 to cross-verify on RDNA 4)

#ifndef LAYER_FAMILY
#define LAYER_FAMILY 2 // 1 = UpSkip (3ed03daf), 2 = Flow (3452733)
#endif

#ifndef LAYER_IN
#define LAYER_IN 14
#endif

#ifndef LAYER_OUT
#define LAYER_OUT 8
#endif

#ifndef LAYER_TILE_H
#define LAYER_TILE_H 8
#endif

#ifndef LAYER_ZSPLIT
#define LAYER_ZSPLIT 1
#endif

#ifndef LAYER_ACC_BITS
#define LAYER_ACC_BITS 19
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
#else
#define RS "DescriptorTable(SRV(t0), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
           "RootConstants(num32BitConstants=12, b0), UAV(u0, space=2147420894)"
#endif

#if LAYER_TILE_H >= 16
#define WG_THREADS 256
static const uint NUM_THREADS = 256u;
static const uint NUM_WAVES   = 8u;
#else
#define WG_THREADS 128
static const uint NUM_THREADS = 128u;
static const uint NUM_WAVES   = 4u;
#endif
static const int  WIN_W       = 18;
static const int  WIN_H       = LAYER_TILE_H + 2;
static const int  WIN         = WIN_W * WIN_H;
static const uint ROWS_PER_W  = uint(LAYER_TILE_H) / NUM_WAVES; // 3452733: 2; 3ed03daf: 2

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
    const uint m       = lane & 15u;
    const uint h       = lane >> 4u;

    uint inW, inH, inD;
    tInput.GetDimensions(inW, inH, inD);

    uint outW, outH, outD;
    uOutput.GetDimensions(outW, outH, outD);

#if LAYER_FAMILY == 1
    // ---- Family 1: Decoder / UpSkip (3ed03daf) ----
    uint skipW, skipH, skipD;
    tSkip.GetDimensions(skipW, skipH, skipD);

    const int X0     = int(groupID.x) * 16;
    const int Y0     = int(groupID.y) * LAYER_TILE_H;
    const int limitW = int(outW);
    const int limitH = int(outH);
    const int lo     = 0;
    const int Wd     = int(cWords[0].x);
    const int Hd     = int(cWords[0].y);
    const int zBegin = int(groupID.z) * ZPER;

    for (int z = zBegin; z < zBegin + ZPER; ++z)
    {
        uint acc[ROWS_PER_W][8];
        [unroll]
        for (uint r = 0u; r < ROWS_PER_W; ++r)
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                acc[r][i] = 0u;

        for (int slice = 0; slice < LAYER_IN; ++slice)
        {
            // v17r35: Overlap half-res tInput (100 texels vs 1296), tSkip, and tWeights before Barrier 1
            const int hx0 = (X0 >> 1) - 1;
            const int hy0 = (Y0 >> 1) - 1;
            if (tid < uint(HALF_N))
            {
                const int hx = hx0 + (int(tid) % HALF_W);
                const int hy = hy0 + (int(tid) / HALF_W);
                halfU32[tid] = FetchInputDim(hx, hy, slice, inW, inH, inD);
            }

            uint4 s0 = uint4(0u, 0u, 0u, 0u);
            uint4 s1 = uint4(0u, 0u, 0u, 0u);
            const uint e0 = tid;
            const int  x0 = X0 - 1 + (int(e0) % WIN_W);
            const int  y0 = Y0 - 1 + (int(e0) / WIN_W);
            const bool v0 = (e0 < uint(WIN)) && (x0 >= 0 && y0 >= 0 && x0 < Wd && y0 < Hd);
            if (v0)
                s0 = FetchSkipDim(x0, y0, slice, skipW, skipH, skipD);

            const uint e1 = tid + NUM_THREADS;
            const int  x1 = X0 - 1 + (int(e1) % WIN_W);
            const int  y1 = Y0 - 1 + (int(e1) / WIN_W);
            const bool v1 = (e1 < uint(WIN)) && (x1 >= 0 && y1 >= 0 && x1 < Wd && y1 < Hd);
            if (v1)
                s1 = FetchSkipDim(x1, y1, slice, skipW, skipH, skipD);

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

            OP_TYPE wBuf[2];
            OP_TYPE xBuf[2][ROWS_PER_W];
            wBuf[0] = LOAD_W(m * 4u + K_OFF);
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
                    wBuf[nxt] = LOAD_W(nt * 64u + m * 4u + K_OFF);
                    [unroll]
                    for (uint r = 0u; r < ROWS_PER_W; ++r)
                    {
                        const uint rowY = waveIdx + r * NUM_WAVES;
                        xBuf[nxt][r] = LOAD_X(((rowY + ndy) * uint(WIN_W) + ndx + m) * 4u + K_OFF);
                    }
                }
                [unroll]
                for (uint r = 0u; r < ROWS_PER_W; ++r)
                    MatMulAccI8(wBuf[cur], xBuf[cur][r], acc[r]);
            }
            GroupMemoryBarrierWithGroupSync();
        }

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

        [unroll]
        for (uint r = 0u; r < ROWS_PER_W; ++r)
        {
            int raw[8];
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                raw[i] = asint(acc[r][i]);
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
            if (h == 0u)
            {
                const int Y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int X = X0 + int(m);
                if (X < limitW && Y < limitH)
                    uOutput[uint3(uint(X), uint(Y), uint(z))] = uint4(halfW.x, halfW.y, peerW.x, peerW.y);
            }
        }
    }

#else
    // ---- Family 2: Flow (3452733, IN=14, OUT=8, TILE_H=8, NT=4 -> 2 N=16 tiles) ----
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
        [unroll]
        for (uint t = 0u; t < N_TILES; ++t)
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                acc[r][t][i] = 0u;

    for (int step = 0; step < LAYER_IN; ++step)
    {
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
        GroupMemoryBarrierWithGroupSync();
    }

    const uint roundPos = 1u << ((sh1 + 31u) & 31u);
    const uint roundNeg = 1u << ((sh2 + 31u) & 31u);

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
