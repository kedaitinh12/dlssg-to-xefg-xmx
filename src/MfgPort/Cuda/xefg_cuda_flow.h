#pragma once
// Ported from MFG-Unlocker source/native/xess/cuda/xefg_cuda_layers.cu, MIT licensed, see NOTICE.md.
// A flow net's 3x3 convolutions a layer at a time, on XeFG's own textures: those of stride 1 are kernels of
// xefg_cuda_layers.cu, the first one of each net, of stride 2, of xefg_cuda_chain.cu.
#include "xefg_cuda_device.h"

namespace
{
// Two channel bytes of this thread -> 16-bit half; the t^1 partner holds the other half
// of the same 4-channel word. Returns the full word for row g (even t) or g+8 (odd t).
DEVI uint32_t JoinHalves(uint32_t lowRow, uint32_t highRow, int t)
{
    const uint32_t send = (t & 1) ? lowRow : highRow;
    const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 1);
    return (t & 1) ? __byte_perm(recv, highRow, 0x5410u) : __byte_perm(lowRow, recv, 0x5410u);
}

// Register-sliced conv3x3 accumulation for Flow (NT = 4). Position p of a row or column is texel STRIDE*p of the window:
// Reduces live B-fragment registers from 36 (uint32_t b[9][4]) down to 8 (b0[4], b1[4]) per thread.
template <int STRIDE, int ROWS, int NT>
DEVI void ConvSliceFlow(const uint32_t* wcur, const uint4* block, int (&acc)[ROWS][NT][4], int warp, int g, int t)
{
    constexpr int WIN_W = STRIDE*15 + 3;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(block);
#pragma unroll
    for (int p = 0; p < 4; ++p)
    {
        uint32_t b0[NT], b1[NT];
#pragma unroll
        for (int n = 0; n < NT; ++n)
        {
            b0[n] = words[((n*2 + (g >> 2))*36 + (2*p)*4 + t)*4 + (g & 3)];
            b1[n] = words[((n*2 + (g >> 2))*36 + (2*p + 1)*4 + t)*4 + (g & 3)];
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
        {
            const int rowBase = STRIDE*(warp + r*4)*WIN_W;
            const int o0 = rowBase + ((2*p)/3)*WIN_W + (2*p)%3;
            const int o1 = rowBase + ((2*p + 1)/3)*WIN_W + (2*p + 1)%3;
            const uint32_t a0 = wcur[(o0 + STRIDE*g)*4 + t], a1 = wcur[(o0 + STRIDE*(g + 8))*4 + t];
            const uint32_t a2 = wcur[(o1 + STRIDE*g)*4 + t], a3 = wcur[(o1 + STRIDE*(g + 8))*4 + t];
#pragma unroll
            for (int n = 0; n < NT; ++n) Mma32(acc[r][n], a0, a1, a2, a3, b0[n], b1[n]);
        }
    }
    uint32_t b8[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n)
        b8[n] = words[((n*2 + (g >> 2))*36 + 8*4 + t)*4 + (g & 3)];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
    {
        const int rowBase = STRIDE*(warp + r*4)*WIN_W;
        const int o8 = rowBase + 2*WIN_W + 2;
        const uint32_t a0 = wcur[(o8 + STRIDE*g)*4 + t], a1 = wcur[(o8 + STRIDE*(g + 8))*4 + t];
#pragma unroll
        for (int n = 0; n < NT; ++n) Mma16(acc[r][n], a0, a1, b8[n]);
    }
}

// ---- flow-stage family (3459485 3452733 fc1b8a04 55e5d6b9 34517926 3453044) -------------------------
// Tensors have a 1-row top border (storage row = y + 1). Step i = 16 input channels:
// NOUT 8 -> slices 2i, 2i+1, components 0,1 each; NOUT 16 -> slice i.
// t1[(z*NIT + i)*36*(NOUT/4) + (c/4)*36 + tap*4 + w].(c%4); acc + int32 bias (t2), integer epilogue
// with the negative multiplier (t3). Constants: 2,3 = input W,H; 4,5 = output Wout,Hout; 9 posMul; 10 shifts.
// STRIDE 2 is the first layer of a flow net, half the size of its input: position p's middle tap is input texel 2p less
// constant 6 (x) and 7 (y). With p.skip set it stores nothing and counts there what differs from the texels it finds:
// { texels compared, texels that differ }.
template <int NIT, int NOUT, int ACC_BITS, int TILE_H, int NT, int STRIDE = 1>
DEVI void Flow(const XefgCudaParams& p)
{
    constexpr int WIN_W = STRIDE*15 + 3, WIN_H = STRIDE*(TILE_H - 1) + 3, WIN = WIN_W*WIN_H, ROWS = TILE_H/4;
    static_assert(NOUT == 8 || NT % 2 == 0, "a 16-channel output group spans two n tiles of one block");
    __shared__ uint4 win[2*WIN];
    // Step i's weights for this CTA's NT n tiles: [n tile][channel group of 4 (2)][36 = tap*4 + word].
    __shared__ uint4 wsm[2][NT*72];
    const int Wd = int(p.constants[2]), Hd = int(p.constants[3]), Wout = int(p.constants[4]), Hout = int(p.constants[5]);
    const uint32_t posMul = p.constants[9], shifts = p.constants[10];
    const int X0 = blockIdx.x*16, Y0 = blockIdx.y*TILE_H, n0 = blockIdx.z*NT;
    const int fromX = STRIDE == 1 ? 0 : int(p.constants[6]), fromY = STRIDE == 1 ? 0 : int(p.constants[7]);
    auto fill = [&](int i, uint4* dst) {
        for (int e = threadIdx.x; e < WIN; e += 128)
        {
            const int x = STRIDE*X0 - 1 - fromX + e%WIN_W, ys = STRIDE*Y0 - fromY + e/WIN_W;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (x >= 0 && x < Wd && ys >= 1 && ys <= Hd)
            {
                if (NOUT == 8)
                {
                    const uint4 a = Fetch2D(p.input, x, ys, 2*i), b = Fetch2D(p.input, x, ys, 2*i + 1);
                    v = make_uint4(a.x, a.y, b.x, b.y);
                }
                else v = Fetch2D(p.input, x, ys, i);
            }
            dst[e] = v;
        }
    };
    auto stage = [&](int i, uint4* dst) {
        for (int e = threadIdx.x; e < NT*72; e += 128)
        {
            const int nt = e/72, group = (e%72)/36, k = e%36;
            const int ch = (n0 + nt)*8, z = ch/NOUT, c = ch%NOUT;
            dst[e] = Fetch1D(p.weights, ((z*NIT + i)*(NOUT/4) + c/4 + group)*36 + k);
        }
    };
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int acc[ROWS][NT][4];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][n][i] = 0;
    fill(0, win);
    stage(0, wsm[0]);
    for (int i = 0; i < NIT; ++i)
    {
        __syncthreads();   // step i's window and weights are complete; nobody still reads the other buffers
        if (i + 1 < NIT) { fill(i + 1, win + ((i + 1) & 1)*WIN); stage(i + 1, wsm[(i + 1) & 1]); }
        const uint32_t* wcur = reinterpret_cast<const uint32_t*>(win + (i & 1)*WIN);
        ConvSliceFlow<STRIDE, ROWS, NT>(wcur, wsm[i & 1], acc, warp, g, t);
    }
    const int lim = 1 << ACC_BITS;
    const uint32_t s1 = shifts & 31u, s2 = (shifts >> 8) & 31u;
    const int limitW = min(int(p.limitW), Wout), limitH = min(int(p.limitH), Hout);
    // words[r][n]: this lane's word of n tile n (word (t>>1) of the tile's 8 channels) for its position.
    uint32_t words[ROWS][NT];
    const uint32_t roundPos = 1u << ((s1 + 31u) & 31u);
    const uint32_t roundNeg = 1u << ((s2 + 31u) & 31u);
#pragma unroll
    for (int n = 0; n < NT; ++n)
    {
        const int ch = (n0 + n)*8 + 2*t;
        const uint4 bv = Fetch1D(p.scale, ch >> 2), nv = Fetch1D(p.bias, ch >> 2);
        const int ib0 = int(Component(bv, ch & 3)), ib1 = int(Component(bv, (ch & 3) + 1));
        const int ng0 = int(Component(nv, ch & 3)), ng1 = int(Component(nv, (ch & 3) + 1));
        auto requant = [&](int a, int ib, int neg) -> uint32_t {
            a = min(max(a + ib, -lim), lim - 1);
            const bool isPos = (a >= 0);
            const uint32_t mul = isPos ? posMul : uint32_t(neg);
            const uint32_t rnd = isPos ? roundPos : roundNeg;
            const uint32_t sh  = isPos ? s1 : s2;
            const int val = int(uint32_t(a)*mul + rnd) >> sh;
            return uint32_t(min(max(val, -128), 127)) & 0xffu;
        };
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
        {
            const uint32_t lowRow = requant(acc[r][n][0], ib0, ng0) | requant(acc[r][n][1], ib1, ng1) << 8;
            const uint32_t highRow = requant(acc[r][n][2], ib0, ng0) | requant(acc[r][n][3], ib1, ng1) << 8;
            words[r][n] = JoinHalves(lowRow, highRow, t);
        }
    }
    uint32_t seen = 0, wrong = 0;
    // Lanes t, t+2 share a position: t < 2 holds the tile's word 0, t + 2 its word 1.
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
    {
        const int y = Y0 + warp + r*4, x = X0 + ((t & 1) ? g + 8 : g);
        const bool write = t < 2 && x < limitW && y < limitH;
        if (NOUT == 8)
        {
            // One n tile = one output group: (w0, w1, w0, w0); an R32G32 tensor keeps (w0, w1).
#pragma unroll
            for (int n = 0; n < NT; ++n)
            {
                const uint32_t w1 = __shfl_down_sync(0xffffffffu, words[r][n], 2);
                if (STRIDE == 1 || !p.skip)
                {
                    if (write) StoreTexel(p.output, x, y + 1, n0 + n, words[r][n], w1, words[r][n], words[r][n]);
                }
                else if (write)
                {
                    const uint4 was = LoadTexel2(p.output, x, y + 1, n0 + n);
                    ++seen;
                    wrong += was.x != words[r][n] || was.y != w1;
                }
            }
        }
        else
        {
            // Two n tiles = one output group of 16 channels: words 0, 1 (tile n) and 2, 3 (tile n + 1).
#pragma unroll
            for (int n = 0; n < NT; n += 2)
            {
                const uint32_t pa = __shfl_down_sync(0xffffffffu, words[r][n], 2), pb = __shfl_down_sync(0xffffffffu, words[r][n + 1], 2);
                if (STRIDE == 1 || !p.skip)
                {
                    if (write) StoreTexel(p.output, x, y + 1, (n0 + n)/2, words[r][n], pa, words[r][n + 1], pb);
                }
                else if (write)
                {
                    const uint4 was = LoadTexel(p.output, x, y + 1, (n0 + n)/2);
                    ++seen;
                    wrong += was.x != words[r][n] || was.y != pa || was.z != words[r][n + 1] || was.w != pb;
                }
            }
        }
    }
    if (STRIDE != 1 && p.skip)
    {
        uint32_t* const answer = reinterpret_cast<uint32_t*>(p.skip);
        if (seen) atomicAdd(answer, seen);
        if (wrong) atomicAdd(answer + 1, wrong);
    }
}
}
