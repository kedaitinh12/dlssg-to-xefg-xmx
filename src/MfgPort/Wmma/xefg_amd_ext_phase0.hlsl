// SPDX-License-Identifier: MIT
//
// Phase 0 full-pipeline AMD D3D12 Driver Extension (AmdExtD3DShaderIntrinsics, Wave32 INT8 16x16x16 WMMA)
// compute shader for XeFG layers 3452733 (Flow, Family 2, IN=14, OUT=8, TILE_H=8) and 3ed03daf
// (UpSkip Decoder, Family 1, IN=1, OUT=1, TILE_H=16) on AMD RDNA 4 (RX 9000 series).
//
// Key advantage over SM 6.10 LinAlg:
//   - MatMulAccI8 takes A and B operands directly from VGPRs (uint2 a, uint2 b) — ZERO LDS staging for A/B!
//   - Runs on standard AMD Adrenalin drivers with cs_6_6 (does not require Agility SDK 1.621).
//   - Appends UAV(u0, space=2147420894) to Intel's exact root signature (all Intel parameter indices unchanged).
//
// Compile with DXC (-T cs_6_6 -O3):
//   dxc.exe -T cs_6_6 -E main -O3 -DLAYER_FAMILY=2 -DLAYER_IN=14 -DLAYER_OUT=8 -DLAYER_TILE_H=8 \
//           -DLAYER_ACC_BITS=19 -DLAYER_NT=4 xefg_amd_ext_phase0.hlsl -Fo 3452733_amd_ext.dxil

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

#if LAYER_FAMILY == 1
#define RS "DescriptorTable(SRV(t0), SRV(t4), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
           "RootConstants(num32BitConstants=4, b0), UAV(u0, space=2147420894)"
#else
#define RS "DescriptorTable(SRV(t0), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
           "RootConstants(num32BitConstants=12, b0), UAV(u0, space=2147420894)"
#endif

static const uint NUM_THREADS = 128u;
static const uint NUM_WAVES   = 4u; // Wave32
static const uint ROWS_PER_W  = uint(LAYER_TILE_H) / NUM_WAVES; // 3452733: 2; 3ed03daf: 4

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

// Only epilogue staging uses LDS (1 KB per wave = 4 KB total — zero LDS for A or B!)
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

// C += A * B, 16x16x16 signed int8 -> int32 (Wave32):
//   A: row (lane % 16), K = (lane / 16) * 8 .. +7 in a.x, a.y
//   B: col (lane % 16), K = (lane / 16) * 8 .. +7 in b.x, b.y
//   C: col (lane % 16), rows (lane / 16) * 8 + r in c[r]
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

uint SelectLane(uint4 v, uint idx)
{
    return (idx == 0u) ? v.x : ((idx == 1u) ? v.y : ((idx == 2u) ? v.z : v.w));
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
    const uint m       = lane & 15u; // pixel x (for A) / output channel n (for B & C)
    const uint h       = lane >> 4u; // 0 = K[0..7] / C rows[0..7], 1 = K[8..15] / C rows[8..15]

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
    const int ZPER   = LAYER_OUT / LAYER_ZSPLIT;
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
            const int block = z * LAYER_IN + slice;
            [unroll]
            for (uint tap = 0u; tap < 9u; ++tap)
            {
                const int dy = int(tap / 3u) - 1;
                const int dx = int(tap % 3u) - 1;

                // Load B directly into VGPRs: col m, K = h*8..h*8+7
                const uint wBase = uint(block * 144) + tap * 16u + (h * 2u) * 4u + (m >> 2u);
                const uint4 wv0 = tWeights[wBase];
                const uint4 wv1 = tWeights[wBase + 4u];
                const uint2 bVal = uint2(SelectLane(wv0, m & 3u), SelectLane(wv1, m & 3u));

                [unroll]
                for (uint r = 0u; r < ROWS_PER_W; ++r)
                {
                    const int x = X0 + int(m) + dx;
                    const int y = Y0 + int(waveIdx + r * NUM_WAVES) + dy;
                    uint2 aVal = uint2(0u, 0u);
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
                        if (h == 0u)
                        {
                            aVal = uint2(
                                UpSkipBilinearWord(a.x, b.x, c.x, d.x, s.x),
                                UpSkipBilinearWord(a.y, b.y, c.y, d.y, s.y));
                        }
                        else
                        {
                            aVal = uint2(
                                UpSkipBilinearWord(a.z, b.z, c.z, d.z, s.z),
                                UpSkipBilinearWord(a.w, b.w, c.w, d.w, s.w));
                        }
                    }
                    MatMulAccI8(aVal, bVal, acc[r]);
                }
            }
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
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                epiU32[waveIdx * 256u + (h * 8u + i) * 16u + m] = acc[r][i];
            GroupMemoryBarrier();

            if (h == 0u)
            {
                const int Y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int X = X0 + int(m);
                if (X < limitW && Y < limitH)
                {
                    const uint base = waveIdx * 256u + m * 16u;
                    uint words[4];
                    [unroll]
                    for (uint g = 0u; g < 4u; ++g)
                    {
                        uint packed = 0u;
                        [unroll]
                        for (uint c = 0u; c < 4u; ++c)
                        {
                            uint ch = g * 4u + c;
                            packed |= RequantFloat(asint(epiU32[base + ch]), sc[ch], bi[ch], lo) << (c * 8u);
                        }
                        words[g] = packed;
                    }
                    uOutput[uint3(uint(X), uint(Y), uint(z))] = uint4(words[0], words[1], words[2], words[3]);
                }
            }
            GroupMemoryBarrier();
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

    static const uint N_TILES = uint(LAYER_NT / 2);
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
        [unroll]
        for (uint tap = 0u; tap < 9u; ++tap)
        {
            const int dy = int(tap / 3u);
            const int dx = int(tap % 3u) - 1;

            // Load both N=16 B tiles directly into VGPRs (zero LDS!)
            uint2 bVal[N_TILES];
            [unroll]
            for (uint t = 0u; t < N_TILES; ++t)
            {
                const int oc = n0 * 8 + int(t) * 16 + int(m);
                const int z  = oc / LAYER_OUT;
                const int c  = oc % LAYER_OUT;
                const int w0 = ((z * LAYER_IN + step) * (LAYER_OUT / 4) + (c / 4)) * 36 + int(tap) * 4 + int(h) * 2;
                const uint4 wv0 = tWeights[w0];
                const uint4 wv1 = tWeights[w0 + 1];
                bVal[t] = uint2(SelectLane(wv0, uint(c & 3)), SelectLane(wv1, uint(c & 3)));
            }

            [unroll]
            for (uint r = 0u; r < ROWS_PER_W; ++r)
            {
                const int x  = X0 + int(m) + dx;
                const int ys = Y0 + int(waveIdx + r * NUM_WAVES) + dy;
                uint2 aVal = uint2(0u, 0u);
                if (x >= 0 && x < Wd && ys >= 1 && ys <= Hd)
                {
#if LAYER_OUT == 8
                    uint4 v = FetchInputDim(x, ys, 2 * step + int(h), inW, inH, inD);
                    aVal = v.xy;
#else
                    uint4 v = FetchInputDim(x, ys, step, inW, inH, inD);
                    aVal = (h == 0u) ? v.xy : v.zw;
#endif
                }
                MatMulAccI8(aVal, bVal[0], acc[r][0]);
                MatMulAccI8(aVal, bVal[1], acc[r][1]);
            }
        }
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
            [unroll]
            for (uint i = 0u; i < 8u; ++i)
                epiU32[waveIdx * 256u + (h * 8u + i) * 16u + m] = acc[r][t][i];
            GroupMemoryBarrier();

            if (h == 0u)
            {
                const int y = Y0 + int(waveIdx + r * NUM_WAVES);
                const int x = X0 + int(m);
                if (x < limitW && y < limitH)
                {
                    const uint base = waveIdx * 256u + m * 16u;
                    uint words[4];
                    [unroll]
                    for (uint g = 0u; g < 4u; ++g)
                    {
                        uint packed = 0u;
                        [unroll]
                        for (uint c = 0u; c < 4u; ++c)
                        {
                            uint ch = g * 4u + c;
                            packed |= RequantFlow(asint(epiU32[base + ch]), ib[ch], ng[ch], lim, posMul, sh1, sh2, roundPos, roundNeg) << (c * 8u);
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
