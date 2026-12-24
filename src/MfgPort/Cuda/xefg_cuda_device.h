#pragma once
// Ported from MFG-Unlocker source/native/xess/cuda/xefg_cuda_layers.cu, MIT licensed, see NOTICE.md.
// What the tensor-core kernels of xefg_cuda_layers.cu (a layer at a time) and xefg_cuda_chain.cu (the U-Net as one
// chain) share: typed access to XeFG's own descriptors, the int8 matrix multiplies and the U-Net's requantization.
//
// With XEFG_CUDA_EMU the kernels compile for the CPU instead (tests/cuda_chain/cuda_emu.h): the same source, with the
// instructions a CPU doesn't have computed from their documented meaning.
#ifdef XEFG_CUDA_EMU
#include "cuda_emu.h"
#define XEFG_CUDA_KERNEL static
#else
#define XEFG_CUDA_KERNEL extern "C" __global__
#endif
#include "xefg_cuda_params.h"

#define DEVI __device__ __forceinline__

namespace
{
DEVI uint4 Fetch2D(uint64_t texture, int x, int y, int layer)
{
#ifdef XEFG_CUDA_EMU
    return cuda_emu::Fetch2D(texture, x, y, layer);
#else
    uint32_t a, b, c, d;
    asm("tex.a2d.v4.u32.s32 {%0,%1,%2,%3}, [%4, {%5, %6, %7, %7}];"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(texture), "r"(layer), "r"(x), "r"(y));
    return make_uint4(a, b, c, d);
#endif
}
DEVI uint4 Fetch1D(uint64_t texture, int element)
{
#ifdef XEFG_CUDA_EMU
    return cuda_emu::Fetch1D(texture, element);
#else
    uint32_t a, b, c, d;
    asm("tex.1d.v4.u32.s32 {%0,%1,%2,%3}, [%4, {%5}];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(texture), "r"(element));
    return make_uint4(a, b, c, d);
#endif
}
DEVI uint32_t Component(const uint4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
// Texel (x, y) of layer `layer` as a typed store, like the Intel program's uint4 UAV store: the view's
// format decides what is written (an R32G32_UINT tensor keeps x, y; XeFG stores 8-channel flow tensors so).
DEVI void StoreTexel(uint64_t surface, int x, int y, int layer, uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
#ifdef XEFG_CUDA_EMU
    cuda_emu::StoreTexel(surface, x, y, layer, a, b, c, d);
#else
    asm volatile("sust.p.a2d.v4.b32.zero [%0, {%1, %2, %3, %3}], {%4, %5, %6, %7};"
        :: "l"(surface), "r"(layer), "r"(x), "r"(y), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
#endif
}
// The same texel read back: a surface load counts x in bytes, and one outside the view is 0
DEVI uint4 LoadTexel(uint64_t surface, int x, int y, int layer)
{
#ifdef XEFG_CUDA_EMU
    return cuda_emu::LoadTexel(surface, x, y, layer);
#else
    uint32_t a, b, c, d;
    asm volatile("suld.b.a2d.v4.b32.zero {%0,%1,%2,%3}, [%4, {%5, %6, %7, %7}];"
        : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(surface), "r"(layer), "r"(x*16), "r"(y));
    return make_uint4(a, b, c, d);
#endif
}

// Of a view of two components
DEVI uint4 LoadTexel2(uint64_t surface, int x, int y, int layer)
{
#ifdef XEFG_CUDA_EMU
    return cuda_emu::LoadTexel(surface, x, y, layer);
#else
    uint32_t a, b;
    asm volatile("suld.b.a2d.v2.b32.zero {%0,%1}, [%2, {%3, %4, %5, %5}];"
        : "=r"(a), "=r"(b) : "l"(surface), "r"(layer), "r"(x*8), "r"(y));
    return make_uint4(a, b, 0, 0);
#endif
}

#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800) || defined(XEFG_CUDA_MMA_M8N8K16)
// Turing (sm_75) has only the m8n8k16 int8 shape. Its fragments are exact parts of the sm_80 shapes': A/C rows
// g and g + 8 (a0, a2 / a1, a3; c0 c1 / c2 c3) are the two m8 halves, k 0..15 and 16..31 (a0 a1 + b0 /
// a2 a3 + b1) the two k16 halves, so the same registers feed it and the s32 sums are the same.
// XEFG_CUDA_MMA_M8N8K16 forces this path on any architecture (tests/xess_cuda checks it on sm_89).
DEVI void Mma8(int& c0, int& c1, uint32_t a, uint32_t b)
{
#ifdef XEFG_CUDA_EMU
    cuda_emu::Mma8(c0, c1, a, b);
#else
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
#endif
}
DEVI void Mma32(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    Mma8(c[0], c[1], a0, b0);
    Mma8(c[0], c[1], a2, b1);
    Mma8(c[2], c[3], a1, b0);
    Mma8(c[2], c[3], a3, b1);
}
DEVI void Mma16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0)
{
    Mma8(c[0], c[1], a0, b0);
    Mma8(c[2], c[3], a1, b0);
}
#else
DEVI void Mma32(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
#ifdef XEFG_CUDA_EMU
    cuda_emu::Mma32(c, a0, a1, a2, a3, b0, b1);
#else
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// Blackwell (sm_120): m16n8k16 wastes half of tensor-core throughput compared to native m16n8k32;
// run tap 8 as m16n8k32 with zero-padded upper k16 operands (byte-identical output, learned from dlssg-0.4.2 C133).
DEVI void Mma16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0)
{
    const uint32_t zero = 0u;
    Mma32(c, a0, a1, zero, zero, b0, zero);
}
#else
DEVI void Mma16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0)
{
#ifdef XEFG_CUDA_EMU
    cuda_emu::Mma16(c, a0, a1, b0);
#else
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
#endif
}
#endif
#endif

// The signed bytes of a times those of b, summed
DEVI int Dot4(uint32_t a, uint32_t b)
{
#ifdef XEFG_CUDA_EMU
    return cuda_emu::Dot4(a, b);
#else
    int dot = 0;
    asm("dp4a.s32.s32 %0, %1, %2, 0;" : "=r"(dot) : "r"(a), "r"(b));
    return dot;
#endif
}

// trunc(fma(float(acc), scale, bias)), clamp lo..127 (NVIDIA fuses Intel's fmul + fadd).
DEVI uint32_t Requant(int acc, float s, float b, int lo)
{
    const int q = __float2int_rz(__fmaf_rn(__int2float_rn(acc), s, b));
    return uint32_t(min(max(q, lo), 127)) & 0xffu;
}
}
