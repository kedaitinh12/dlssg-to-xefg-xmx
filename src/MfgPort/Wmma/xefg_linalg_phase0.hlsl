// SPDX-License-Identifier: MIT
//
// Phase 0 full-pipeline SM 6.10 LinAlg Wave Matrix (16x16x16 INT8->INT32) compute shader
// for XeFG layers 3452733 (Flow, Family 2, IN=14, OUT=8, TILE_H=8) and 3ed03daf (Decoder/UpSkip,
// Family 1, IN=1, OUT=1, TILE_H=16) on AMD RDNA 4 (RX 9000 series, Agility SDK 1.621+).
//
// Variants:
//   - Default (LINALG_FAST_PIPE=0): Safe Phase 0 baseline (single-buffered shared LDS + full barriers,
//     WAVE_SIZE=32 or 64, bit-exact reference).
//   - Opt-in (LINALG_FAST_PIPE=1, WAVE_SIZE=32): Wave-private LDS + wave-local GroupMemoryBarrier()
//     (zero cross-wave sync in the K-loop) + macro-based register double-buffering (aBuf[2]/bBuf[2])
//     avoiding the DXC 1.10 out-array parameter drop bug.
//
// Compile with DXC 1.10.2611:
//   dxc.exe -T cs_6_10 -E main -O3 -I <dxc>/inc/hlsl -DLAYER_FAMILY=2 -DLAYER_IN=14 -DLAYER_OUT=8 \
//           -DLAYER_TILE_H=8 -DLAYER_ACC_BITS=19 -DLAYER_NT=4 -DWAVE_SIZE=32 xefg_linalg_phase0.hlsl -Fo 3452733_w32.dxil

#include <dx/linalg.h>

using namespace dx::linalg;

#ifndef LAYER_FAMILY
#define LAYER_FAMILY 2 // 1 = UpSkip (3ed03daf), 2 = Flow (3452733)
#endif

#ifndef LAYER_IN
#define LAYER_IN 14
#endif

#ifndef LAYER_OUT
#define LAYER_OUT 8
#endif

#ifndef LAYER_RELU
#define LAYER_RELU 0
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

#ifndef WAVE_SIZE
#define WAVE_SIZE 32 // 32 (baseline) or 64 (RDNA 4 A/B variant; Feature 80 supports wave 32..64)
#endif

#ifndef LINALG_FAST_PIPE
#define LINALG_FAST_PIPE 0 // 1 = opt-in wave-private LDS + GroupMemoryBarrier + macro register prefetch
#endif

#if (WAVE_SIZE != 32) && (WAVE_SIZE != 64)
#error "WAVE_SIZE must be 32 or 64"
#endif

#if LINALG_FAST_PIPE && (WAVE_SIZE != 32)
#error "LINALG_FAST_PIPE=1 requires WAVE_SIZE=32"
#endif

static const uint NUM_THREADS = 128u;
static const uint NUM_WAVES   = NUM_THREADS / uint(WAVE_SIZE); // 4 for Wave32, 2 for Wave64
static const int  WIN_W       = 18;
static const int  WIN_H       = LAYER_TILE_H + 2;
static const int  WIN         = WIN_W * WIN_H;
static const uint ROWS_PER_W  = uint(LAYER_TILE_H) / NUM_WAVES; // 3452733: 2 (W32) / 4 (W64); 3ed03daf: 4 (W32) / 8 (W64)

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

#if LAYER_FAMILY == 2
static const uint N_TILES = uint(LAYER_NT / 2); // 2 N=16 tiles for NT=4 (32 output channels)
#else
static const int ZPER = LAYER_OUT / LAYER_ZSPLIT;
#endif

#if LINALG_FAST_PIPE
// Wave-private LDS for K-loop (zero cross-wave sync needed):
//   A: ROWS_PER_W * 18 pixels * 4 uints = ROWS_PER_W * 72 uints
//   B: (Family 2: N_TILES * 64 uints; Family 1: 64 uints)
static const uint PIPE_A_WORDS    = ROWS_PER_W * 72u;
#if LAYER_FAMILY == 2
static const uint PIPE_B_WORDS    = N_TILES * 64u;
#else
static const uint PIPE_B_WORDS    = 64u;
#endif
static const uint PIPE_WAVE_WORDS = PIPE_A_WORDS + PIPE_B_WORDS;
groupshared uint pipeLDS[NUM_WAVES * PIPE_WAVE_WORDS];
#else
// Single-buffered LDS (single_both)
groupshared uint winU32[WIN * 4];
#if LAYER_FAMILY == 2
groupshared uint wsmU32[N_TILES * 9u * 64u];
#else
groupshared uint wsmU32[9u * 64u];
#endif
#endif

// Per-wave 16x16 int32 epilogue staging (1 KB per wave)
groupshared uint epiU32[NUM_WAVES * 256u];

uint PickComp(uint4 v, uint c)
{
    return (c == 0u) ? v.x : ((c == 1u) ? v.y : ((c == 2u) ? v.z : v.w));
}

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

uint RequantFloat(int acc, float s, float b, int lo)
{
    int q = int(mad(float(acc), s, b));
    return uint(clamp(q, lo, 127)) & 0xFFu;
}

#if LINALG_FAST_PIPE
// Macros (not functions with out array parameters) to avoid DXC 1.10 dropping prefetched loads.
#define LOAD_UPSKIP_A(dst, slice_, dy_) \
    [unroll] for (uint r_ = 0u; r_ < ROWS_PER_W; ++r_) \
    { \
        const int y_ = Y0 - 1 + int(waveIdx + r_ * NUM_WAVES + (dy_)); \
        [unroll] for (uint k_ = 0u; k_ < 2u; ++k_) \
        { \
            const uint i_ = min(k_ * 32u + lane, 35u); \
            const int x_ = X0 - 1 + int(i_ >> 1u); \
            const uint ph_ = i_ & 1u; \
            uint2 halfVal_ = uint2(0u, 0u); \
            if (x_ >= 0 && y_ >= 0 && x_ < Wd && y_ < Hd) \
            { \
                const int xn_ = x_ >> 1; \
                const int yn_ = y_ >> 1; \
                const int xf_ = ((x_ & 1) != 0) ? (xn_ + 1) : (xn_ - 1); \
                const int yf_ = ((y_ & 1) != 0) ? (yn_ + 1) : (yn_ - 1); \
                const uint4 a_ = FetchInputDim(xn_, yn_, (slice_), inW, inH, inD); \
                const uint4 b_ = FetchInputDim(xf_, yn_, (slice_), inW, inH, inD); \
                const uint4 c_ = FetchInputDim(xn_, yf_, (slice_), inW, inH, inD); \
                const uint4 d_ = FetchInputDim(xf_, yf_, (slice_), inW, inH, inD); \
                const uint4 s_ = FetchSkipDim(x_, y_, (slice_), skipW, skipH, skipD); \
                if (ph_ == 0u) \
                    halfVal_ = uint2(UpSkipBilinearWord(a_.x, b_.x, c_.x, d_.x, s_.x), \
                                     UpSkipBilinearWord(a_.y, b_.y, c_.y, d_.y, s_.y)); \
                else \
                    halfVal_ = uint2(UpSkipBilinearWord(a_.z, b_.z, c_.z, d_.z, s_.z), \
                                     UpSkipBilinearWord(a_.w, b_.w, c_.w, d_.w, s_.w)); \
            } \
            dst[r_][k_] = halfVal_; \
        } \
    }

#define LOAD_UPSKIP_B(dst, block_, tap_) \
    { \
        const uint grp_ = m >> 2u; \
        const uint cmp_ = m & 3u; \
        const uint wIdx0_ = (tap_) * 16u + (h * 2u + 0u) * 4u + grp_; \
        const uint wIdx1_ = (tap_) * 16u + (h * 2u + 1u) * 4u + grp_; \
        const uint4 wv0_ = tWeights[(block_) * 144 + int(wIdx0_)]; \
        const uint4 wv1_ = tWeights[(block_) * 144 + int(wIdx1_)]; \
        dst = uint2(PickComp(wv0_, cmp_), PickComp(wv1_, cmp_)); \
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

#if LINALG_FAST_PIPE
// Macros (not functions with out array parameters) to avoid DXC 1.10 dropping prefetched loads.
#if LAYER_OUT == 8
#define LOAD_FLOW_A(dst, step_, dy_) \
    [unroll] for (uint r_ = 0u; r_ < ROWS_PER_W; ++r_) \
    { \
        const int ys_ = Y0 + int(waveIdx + r_ * NUM_WAVES + (dy_)); \
        [unroll] for (uint k_ = 0u; k_ < 2u; ++k_) \
        { \
            const uint i_ = min(k_ * 32u + lane, 35u); \
            const int x_ = X0 - 1 + int(i_ >> 1u); \
            const uint ph_ = i_ & 1u; \
            dst[r_][k_] = (x_ >= 0 && x_ < Wd && ys_ >= 1 && ys_ <= Hd) \
                ? FetchInputDim(x_, ys_, 2 * (step_) + int(ph_), inW, inH, inD).xy \
                : uint2(0u, 0u); \
        } \
    }
#else
#define LOAD_FLOW_A(dst, step_, dy_) \
    [unroll] for (uint r_ = 0u; r_ < ROWS_PER_W; ++r_) \
    { \
        const int ys_ = Y0 + int(waveIdx + r_ * NUM_WAVES + (dy_)); \
        [unroll] for (uint k_ = 0u; k_ < 2u; ++k_) \
        { \
            const uint i_ = min(k_ * 32u + lane, 35u); \
            const int x_ = X0 - 1 + int(i_ >> 1u); \
            const uint ph_ = i_ & 1u; \
            uint2 halfVal_ = uint2(0u, 0u); \
            if (x_ >= 0 && x_ < Wd && ys_ >= 1 && ys_ <= Hd) \
            { \
                const uint4 fv_ = FetchInputDim(x_, ys_, (step_), inW, inH, inD); \
                halfVal_ = (ph_ != 0u) ? fv_.zw : fv_.xy; \
            } \
            dst[r_][k_] = halfVal_; \
        } \
    }
#endif

#define LOAD_FLOW_B(dst, step_, tap_) \
    [unroll] for (uint t_ = 0u; t_ < N_TILES; ++t_) \
    { \
        const int nt_    = int(t_ * 2u + (m >> 3u)); \
        const int grp_   = int((m >> 2u) & 1u); \
        const uint cmp_  = m & 3u; \
        const int ch_    = (n0 + nt_) * 8; \
        const int z_     = ch_ / LAYER_OUT; \
        const int c_     = ch_ % LAYER_OUT; \
        const int base_  = ((z_ * LAYER_IN + (step_)) * (LAYER_OUT / 4) + (c_ / 4) + grp_) * 36; \
        const int k0_    = int((tap_) * 4u + h * 2u); \
        const uint4 wv0_ = tWeights[base_ + k0_]; \
        const uint4 wv1_ = tWeights[base_ + k0_ + 1]; \
        dst[t_] = uint2(PickComp(wv0_, cmp_), PickComp(wv1_, cmp_)); \
    }
#endif
#endif

[WaveSize(WAVE_SIZE)]
[numthreads(128, 1, 1)]
void main(uint3 groupID : SV_GroupID, uint tid : SV_GroupIndex)
{
    const uint waveIdx = tid / uint(WAVE_SIZE);
    const uint lane    = tid % uint(WAVE_SIZE);
#if LINALG_FAST_PIPE
    const uint m       = lane & 15u;
    const uint h       = lane >> 4u;
    const uint aBase   = waveIdx * PIPE_WAVE_WORDS;
    const uint bBase   = aBase + PIPE_A_WORDS;
#endif

    uint inW, inH, inD;
    tInput.GetDimensions(inW, inH, inD);

    uint outW, outH, outD;
    uOutput.GetDimensions(outW, outH, outD);

#if LAYER_FAMILY == 1
    // ---- Family 1: Decoder / UpSkip (3ed03daf, IN=1, OUT=1, TILE_H=16) ----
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
        MatrixAcc acc[ROWS_PER_W];
        [unroll]
        for (uint r = 0u; r < ROWS_PER_W; ++r)
            acc[r] = MatrixAcc::Splat(0);

        for (int slice = 0; slice < LAYER_IN; ++slice)
        {
            const int block = z * LAYER_IN + slice;
#if LINALG_FAST_PIPE
            uint2 aBuf[2][ROWS_PER_W][2];
            uint2 bBuf[2];
            LOAD_UPSKIP_A(aBuf[0], slice, 0u);
            LOAD_UPSKIP_B(bBuf[0], block, 0u);

            [unroll]
            for (uint dy = 0u; dy < 3u; ++dy)
            {
                if (dy + 1u < 3u)
                {
                    LOAD_UPSKIP_A(aBuf[(dy + 1u) & 1u], slice, dy + 1u);
                }

                GroupMemoryBarrier();
                [unroll]
                for (uint r = 0u; r < ROWS_PER_W; ++r)
                {
                    [unroll]
                    for (uint k = 0u; k < 2u; ++k)
                    {
                        const uint i = k * 32u + lane;
                        if (k == 0u || i < 36u)
                        {
                            const uint at = aBase + r * 72u + (i >> 1u) * 4u + (i & 1u) * 2u;
                            pipeLDS[at]      = aBuf[dy & 1u][r][k].x;
                            pipeLDS[at + 1u] = aBuf[dy & 1u][r][k].y;
                        }
                    }
                }

                [unroll]
                for (uint dx = 0u; dx < 3u; ++dx)
                {
                    const uint tap = dy * 3u + dx;
                    if (tap + 1u < 9u)
                    {
                        LOAD_UPSKIP_B(bBuf[(tap + 1u) & 1u], block, tap + 1u);
                    }

                    GroupMemoryBarrier();
                    {
                        const uint at = bBase + m * 4u + h * 2u;
                        pipeLDS[at]      = bBuf[tap & 1u].x;
                        pipeLDS[at + 1u] = bBuf[tap & 1u].y;
                    }
                    GroupMemoryBarrier();

                    MatrixB bMat = MatrixB::Load(pipeLDS, bBase * 4u, 16u, MatrixLayout::ColMajor);
                    [unroll]
                    for (uint r = 0u; r < ROWS_PER_W; ++r)
                    {
                        MatrixA aMat = MatrixA::Load(pipeLDS, (aBase + r * 72u + dx * 4u) * 4u, 16u, MatrixLayout::RowMajor);
                        acc[r].MultiplyAccumulate(aMat, bMat);
                    }
                }
            }
#else
            // Cooperatively stage input window (18x18x16 int8) into winU32
            for (uint e = tid; e < uint(WIN); e += NUM_THREADS)
            {
                int x = X0 - 1 + (int(e) % WIN_W);
                int y = Y0 - 1 + (int(e) / WIN_W);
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
                winU32[e * 4u + 0u] = res.x;
                winU32[e * 4u + 1u] = res.y;
                winU32[e * 4u + 2u] = res.z;
                winU32[e * 4u + 3u] = res.w;
            }

            // Cooperatively stage Intel weights into ColMajor 16x16 per tap in wsmU32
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
                // DXC 1.10.2611 dx::linalg: StartOffset and Stride for groupshared uint are in matrix component elements
                // (int8 bytes for I8 matrices -> * 4u and stride 16u; int32 words for I32 matrices -> stride 16u).
                MatrixB bMat = MatrixB::Load(wsmU32, (tap * 64u) * 4u, 16u, MatrixLayout::ColMajor);

                [unroll]
                for (uint r = 0u; r < ROWS_PER_W; ++r)
                {
                    const uint rowY = waveIdx + r * NUM_WAVES;
                    const uint aOffBytes = ((rowY + dy) * uint(WIN_W) + dx) * 16u;
                    MatrixA aMat = MatrixA::Load(winU32, aOffBytes, 16u, MatrixLayout::RowMajor);
                    acc[r].MultiplyAccumulate(aMat, bMat);
                }
            }
            GroupMemoryBarrierWithGroupSync();
#endif
        }

        // Load all 16 output channels' scale & bias for this z-slice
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

        // Epilogue via LDS (per-wave slice)
        [unroll]
        for (uint r = 0u; r < ROWS_PER_W; ++r)
        {
            acc[r].Store(epiU32, waveIdx * 256u, 16u, MatrixLayout::RowMajor);
#if LINALG_FAST_PIPE
            GroupMemoryBarrier();
#else
            GroupMemoryBarrierWithGroupSync();
#endif

            if (lane < 16u)
            {
                const int Y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int X = X0 + int(lane);
                if (X < limitW && Y < limitH)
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
                            packed |= RequantFloat(aVal, sc[ch], bi[ch], lo) << (c * 8u);
                        }
                        words[g] = packed;
                    }
                    uOutput[uint3(uint(X), uint(Y), uint(z))] = uint4(words[0], words[1], words[2], words[3]);
                }
            }
#if LINALG_FAST_PIPE
            GroupMemoryBarrier();
#else
            GroupMemoryBarrierWithGroupSync();
#endif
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
#if LINALG_FAST_PIPE
        uint2 aBuf[2][ROWS_PER_W][2];
        uint2 bBuf[2][N_TILES];
        LOAD_FLOW_A(aBuf[0], step, 0u);
        LOAD_FLOW_B(bBuf[0], step, 0u);

        [unroll]
        for (uint dy = 0u; dy < 3u; ++dy)
        {
            if (dy + 1u < 3u)
            {
                LOAD_FLOW_A(aBuf[(dy + 1u) & 1u], step, dy + 1u);
            }

            GroupMemoryBarrier();
            [unroll]
            for (uint r = 0u; r < ROWS_PER_W; ++r)
            {
                [unroll]
                for (uint k = 0u; k < 2u; ++k)
                {
                    const uint i = k * 32u + lane;
                    if (k == 0u || i < 36u)
                    {
                        const uint at = aBase + r * 72u + (i >> 1u) * 4u + (i & 1u) * 2u;
                        pipeLDS[at]      = aBuf[dy & 1u][r][k].x;
                        pipeLDS[at + 1u] = aBuf[dy & 1u][r][k].y;
                    }
                }
            }

            [unroll]
            for (uint dx = 0u; dx < 3u; ++dx)
            {
                const uint tap = dy * 3u + dx;
                if (tap + 1u < 9u)
                {
                    LOAD_FLOW_B(bBuf[(tap + 1u) & 1u], step, tap + 1u);
                }

                GroupMemoryBarrier();
                [unroll]
                for (uint t = 0u; t < N_TILES; ++t)
                {
                    const uint at = bBase + t * 64u + m * 4u + h * 2u;
                    pipeLDS[at]      = bBuf[tap & 1u][t].x;
                    pipeLDS[at + 1u] = bBuf[tap & 1u][t].y;
                }
                GroupMemoryBarrier();

                MatrixB b0 = MatrixB::Load(pipeLDS, (bBase + 0u * 64u) * 4u, 16u, MatrixLayout::ColMajor);
                MatrixB b1 = MatrixB::Load(pipeLDS, (bBase + 1u * 64u) * 4u, 16u, MatrixLayout::ColMajor);
                [unroll]
                for (uint r = 0u; r < ROWS_PER_W; ++r)
                {
                    MatrixA aMat = MatrixA::Load(pipeLDS, (aBase + r * 72u + dx * 4u) * 4u, 16u, MatrixLayout::RowMajor);
                    acc[r][0].MultiplyAccumulate(aMat, b0);
                    acc[r][1].MultiplyAccumulate(aMat, b1);
                }
            }
        }
#else
        // Cooperatively stage input window (18x10x16 int8) into winU32 (single_both)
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

        // Cooperatively stage Intel Flow weights into ColMajor 16x16 per (nTile, tap) in wsmU32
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
            // Offsets and strides in int8 elements (bytes) for I8 MatA/MatB
            MatrixB b0 = MatrixB::Load(wsmU32, (0u * 576u + tap * 64u) * 4u, 16u, MatrixLayout::ColMajor);
            MatrixB b1 = MatrixB::Load(wsmU32, (1u * 576u + tap * 64u) * 4u, 16u, MatrixLayout::ColMajor);

            [unroll]
            for (uint r = 0u; r < ROWS_PER_W; ++r)
            {
                const uint rowY = waveIdx + r * NUM_WAVES;
                const uint aOffBytes = ((rowY + dy) * uint(WIN_W) + dx) * 16u;
                MatrixA aMat = MatrixA::Load(winU32, aOffBytes, 16u, MatrixLayout::RowMajor);
                acc[r][0].MultiplyAccumulate(aMat, b0);
                acc[r][1].MultiplyAccumulate(aMat, b1);
            }
        }
        GroupMemoryBarrierWithGroupSync();
#endif
    }

    const uint roundPos = 1u << ((sh1 + 31u) & 31u);
    const uint roundNeg = 1u << ((sh2 + 31u) & 31u);

    // Epilogue via LDS: store one 16x16 N-tile per wave at a time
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
#if LINALG_FAST_PIPE
            GroupMemoryBarrier();
#else
            GroupMemoryBarrierWithGroupSync();
#endif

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
#if LINALG_FAST_PIPE
            GroupMemoryBarrier();
#else
            GroupMemoryBarrierWithGroupSync();
#endif
        }
    }
#endif
}
