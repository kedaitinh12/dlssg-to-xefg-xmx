// SPDX-License-Identifier: MIT
//
// Full 17-layer SM 6.10 LinAlg Wave Matrix (16x16x16 INT8->INT32) compute shader template
// for all XeFG ported layers on AMD RDNA 4 (Agility SDK 1.621+, Wave64 default / Wave32 optional):
//   - Family 0: PoolConv (8 layers: aa016078, 198d6bf8, dcd8becf, efbe3788, 50f0c205, a3c3caa1, 9481d452, 06e97933)
//   - Family 1: UpSkip Decoder (3 layers: 3ed03daf, 748b0baf, cb391582)
//   - Family 2: Flow (6 layers: fc1b8a04, 3459485, 3452733, 55e5d6b9, 34517926, 3453044)
//
// Default WAVE_SIZE=64 (verified fastest on RX 9070 XT DEV_7550: 6.37 ms Flow / 0.42 ms UpSkip;
// needs RX 9060 XT re-check). Embeds Intel's exact root signature so Install() can pre-create
// and validate all 17 PSOs before committing to SM 6.10 LinAlg.
//
// Compiled per layer via tools/GenerateXeFgNativeWmma17.ps1 with DXC 1.10.2611 (-T cs_6_10 -O3)
// into <Output>\linalg\<program>.dxil.

#include <dx/linalg.h>

using namespace dx::linalg;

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

#ifndef WAVE_SIZE
#define WAVE_SIZE 64
#endif

#if (WAVE_SIZE != 32) && (WAVE_SIZE != 64)
#error "WAVE_SIZE must be 32 or 64"
#endif

#if LAYER_FAMILY == 1
#define RS "DescriptorTable(SRV(t0), SRV(t4), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
           "RootConstants(num32BitConstants=4, b0)"
#elif LAYER_FAMILY == 2
#define RS "DescriptorTable(SRV(t0), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
           "RootConstants(num32BitConstants=12, b0)"
#else
// PoolConv (family 0): same stock table 0 as family 1, [SRV(t0), SRV(t4), UAV(u0)] (see xefg_amd_ext_layers.hlsl).
#define RS "DescriptorTable(SRV(t0), SRV(t4), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
           "RootConstants(num32BitConstants=4, b0)"
#endif

#if LAYER_TILE_H >= 16
#define WG_THREADS 256
static const uint NUM_THREADS = 256u;
#else
#define WG_THREADS 128
static const uint NUM_THREADS = 128u;
#endif
static const uint NUM_WAVES   = NUM_THREADS / uint(WAVE_SIZE);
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

using MatrixA   = Matrix<ComponentType::I8,  16, 16, MatrixUse::A,           MatrixScope::Wave>;
using MatrixB   = Matrix<ComponentType::I8,  16, 16, MatrixUse::B,           MatrixScope::Wave>;
using MatrixAcc = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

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

groupshared uint winU32[WIN * 4];
#if LAYER_FAMILY == 2
static const uint N_TILES = uint(LAYER_NT / 2);
groupshared uint wsmU32[N_TILES * 9u * 64u];
#else
static const int ZPER = LAYER_OUT / LAYER_ZSPLIT;
groupshared uint wsmU32[9u * 64u];
#endif
groupshared uint epiU32[NUM_WAVES * PY * 256u];
#if LAYER_FAMILY == 1
#if (LAYER_TILE_H & 1) != 0
#error "UpSkip half-res LDS staging requires even LAYER_TILE_H"
#endif
static const int HALF_W = 10;                       // [(X0>>1)-1 .. (X0>>1)+8] for X0 = 16*gx
static const int HALF_H = (LAYER_TILE_H >> 1) + 2;  // [(Y0>>1)-1 .. (Y0>>1)+(TILE_H>>1)]
static const int HALF_N = HALF_W * HALF_H;          // 100 texels (1600 B) @ TILE_H=16, 60 texels (960 B) @ TILE_H=8
groupshared uint4 halfU32[HALF_N];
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
#endif

[RootSignature(RS)]
[WaveSize(WAVE_SIZE)]
[numthreads(WG_THREADS, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint waveIdx = tid / uint(WAVE_SIZE);
    const uint lane    = tid % uint(WAVE_SIZE);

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
        MatrixAcc acc[ROWS_PER_W][PY];
        [unroll]
        for (uint r = 0u; r < ROWS_PER_W; ++r)
        {
            [unroll]
            for (uint py = 0u; py < PY; ++py)
                acc[r][py] = MatrixAcc::Splat(0);
        }

        for (int slice = 0; slice < LAYER_IN; ++slice)
        {
#if LAYER_FAMILY == 1
            // v17r36: Overlap half-res tInput (100/60 texels vs 1296/720), tSkip, and tWeights before Barrier 1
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

            // Cooperatively stage Intel weights into ColMajor 16x16 per tap in wsmU32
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
                    const uint4 a  = halfU32[uint(yn - hy0) * uint(HALF_W) + uint(xn - hx0)];
                    const uint4 b  = halfU32[uint(yn - hy0) * uint(HALF_W) + uint(xf - hx0)];
                    const uint4 c  = halfU32[uint(yf - hy0) * uint(HALF_W) + uint(xn - hx0)];
                    const uint4 d  = halfU32[uint(yf - hy0) * uint(HALF_W) + uint(xf - hx0)];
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
                    const uint4 a  = halfU32[uint(yn - hy0) * uint(HALF_W) + uint(xn - hx0)];
                    const uint4 b  = halfU32[uint(yn - hy0) * uint(HALF_W) + uint(xf - hx0)];
                    const uint4 c  = halfU32[uint(yf - hy0) * uint(HALF_W) + uint(xn - hx0)];
                    const uint4 d  = halfU32[uint(yf - hy0) * uint(HALF_W) + uint(xf - hx0)];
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
            // Cooperatively stage input window into winU32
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

            // Cooperatively stage Intel weights into ColMajor 16x16 per tap in wsmU32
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

            MatrixB bBuf[2];
            bBuf[0] = MatrixB::Load(wsmU32, 0u, 16u, MatrixLayout::ColMajor);
            [unroll]
            for (uint tap = 0u; tap < 9u; ++tap)
            {
                const uint cur = tap & 1u;
                const uint nxt = cur ^ 1u;
                const uint dy  = tap / 3u;
                const uint dx  = tap % 3u;
                if (tap + 1u < 9u)
                    bBuf[nxt] = MatrixB::Load(wsmU32, ((tap + 1u) * 64u) * 4u, 16u, MatrixLayout::ColMajor);

                [unroll]
                for (uint r = 0u; r < ROWS_PER_W; ++r)
                {
                    const uint outRow = waveIdx + r * NUM_WAVES;
                    [unroll]
                    for (uint py = 0u; py < PY; ++py)
                    {
                        const uint rowY = (PY > 1u) ? (2u * outRow + py) : outRow;
                        const uint aOffBytes = ((rowY + dy) * uint(WIN_W) + dx) * 16u;
                        MatrixA aMat = MatrixA::Load(winU32, aOffBytes, 16u, MatrixLayout::RowMajor);
                        acc[r][py].MultiplyAccumulate(aMat, bBuf[cur]);
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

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

        [unroll]
        for (uint r = 0u; r < ROWS_PER_W; ++r)
        {
            const uint epiWaveBase = waveIdx * PY * 256u;
            [unroll]
            for (uint py = 0u; py < PY; ++py)
                acc[r][py].Store(epiU32, epiWaveBase + py * 256u, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrierWithGroupSync();

#if LAYER_FAMILY == 0 && LAYER_POOL != 0
            if (lane < 8u)
            {
                const int Y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int X = X0 + int(lane);
                if (X < limitW && Y < limitH)
                {
                    const uint b00 = epiWaveBase + (2u * lane + 0u) * 16u;
                    const uint b01 = epiWaveBase + (2u * lane + 1u) * 16u;
                    const uint b10 = epiWaveBase + 256u + (2u * lane + 0u) * 16u;
                    const uint b11 = epiWaveBase + 256u + (2u * lane + 1u) * 16u;
                    uint words[4];
                    [unroll]
                    for (uint g = 0u; g < 4u; ++g)
                    {
                        uint packed = 0u;
                        [unroll]
                        for (uint c = 0u; c < 4u; ++c)
                        {
                            uint ch = g * 4u + c;
                            int m0 = max(asint(epiU32[b00 + ch]), asint(epiU32[b01 + ch]));
                            int m1 = max(asint(epiU32[b10 + ch]), asint(epiU32[b11 + ch]));
                            packed |= RequantFloat(max(m0, m1), sc[ch], bi[ch], lo) << (c * 8u);
                        }
                        words[g] = packed;
                    }
                    uOutput[uint3(uint(X), uint(Y), uint(z))] = uint4(words[0], words[1], words[2], words[3]);
                }
            }
#else
            if (lane < 16u)
            {
                const int Y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int X = X0 + int(lane);
                if (X < limitW && Y < limitH)
                {
                    const uint base = epiWaveBase + lane * 16u;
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
#endif
            GroupMemoryBarrierWithGroupSync();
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

    MatrixAcc acc[ROWS_PER_W][N_TILES];
    [unroll]
    for (uint r = 0u; r < ROWS_PER_W; ++r)
    {
        [unroll]
        for (uint t = 0u; t < N_TILES; ++t)
            acc[r][t] = MatrixAcc::Splat(0);
    }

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

        MatrixB b0Buf[2], b1Buf[2];
        b0Buf[0] = MatrixB::Load(wsmU32, (0u * 576u) * 4u, 16u, MatrixLayout::ColMajor);
        b1Buf[0] = MatrixB::Load(wsmU32, (1u * 576u) * 4u, 16u, MatrixLayout::ColMajor);
        [unroll]
        for (uint tap = 0u; tap < 9u; ++tap)
        {
            const uint cur = tap & 1u;
            const uint nxt = cur ^ 1u;
            const uint dy  = tap / 3u;
            const uint dx  = tap % 3u;
            if (tap + 1u < 9u)
            {
                const uint nt = tap + 1u;
                b0Buf[nxt] = MatrixB::Load(wsmU32, (0u * 576u + nt * 64u) * 4u, 16u, MatrixLayout::ColMajor);
                b1Buf[nxt] = MatrixB::Load(wsmU32, (1u * 576u + nt * 64u) * 4u, 16u, MatrixLayout::ColMajor);
            }

            [unroll]
            for (uint r = 0u; r < ROWS_PER_W; ++r)
            {
                const uint rowY = waveIdx + r * NUM_WAVES;
                const uint aOffBytes = ((rowY + dy) * uint(WIN_W) + dx) * 16u;
                MatrixA aMat = MatrixA::Load(winU32, aOffBytes, 16u, MatrixLayout::RowMajor);
                acc[r][0].MultiplyAccumulate(aMat, b0Buf[cur]);
                acc[r][1].MultiplyAccumulate(aMat, b1Buf[cur]);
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
            acc[r][t].Store(epiU32, waveIdx * 256u, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrierWithGroupSync();

            if (lane < 16u)
            {
                const int y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int x = X0 + int(lane);
                if (x < limitW && y < limitH)
                {
                    const uint base = waveIdx * 256u + lane * 16u;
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
            GroupMemoryBarrierWithGroupSync();
        }
    }
#endif
}
