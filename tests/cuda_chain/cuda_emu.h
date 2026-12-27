// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// The parts of CUDA the kernels of src/MfgPort/Cuda use, for the CPU: xefg_cuda_layers.cu and xefg_cuda_chain.cu compile
// against this header with XEFG_CUDA_EMU defined and run as they are written. A block's threads are fibers which run
// until they meet at something that needs the others (a warp's matrix multiply or shuffle, a block's __syncthreads).
// What an instruction computes is taken from NVIDIA's PTX documentation, registers and all, so a fragment in the wrong
// register gives a wrong picture here as it would on a card. Speed says nothing here.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>
#include <ucontext.h>
#if defined(__SANITIZE_ADDRESS__)
#include <pthread.h>
#include <sanitizer/common_interface_defs.h>
#endif

#define __device__
#define __global__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)

struct alignas(16) uint4 { uint32_t x, y, z, w; };
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }

namespace cuda_emu
{
struct Dim { uint32_t x = 0, y = 0, z = 0; };
[[noreturn]] inline void Stop(const char* what)
{
    std::fprintf(stderr, "cuda_emu: %s\n", what);
    std::abort();
}

struct Meeting   // of a warp's 32 lanes or a block's threads
{
    uint32_t here = 0;
    uint64_t times = 0;
    const char* at = nullptr;
    const void* in[32]{};
    void* out[32]{};
};
struct Fiber
{
    ucontext_t context;
    std::unique_ptr<char[]> stack;
    bool done = false;
    void* fake = nullptr;   // AddressSanitizer's
};
struct Machine
{
    static constexpr size_t kStack = 256 * 1024;
    std::vector<Fiber> fibers;
    std::vector<Meeting> warps;
    Meeting block;
    ucontext_t scheduler;
    void* schedulerFake = nullptr;
    const void* schedulerStack = nullptr;
    size_t schedulerStackSize = 0;
    std::function<void()> body;
    uint32_t current = 0, alive = 0;
    uint64_t progress = 0;
    uint64_t multiplies = 0;
};
inline Machine machine;
inline Dim gThread, gBlock, gBlockDim;

inline void Yield()
{
    Machine& m = machine;
    Fiber& f = m.fibers[m.current];
    const uint32_t me = m.current;
#if defined(__SANITIZE_ADDRESS__)
    __sanitizer_start_switch_fiber(&f.fake, m.schedulerStack, m.schedulerStackSize);
#endif
    swapcontext(&f.context, &m.scheduler);
#if defined(__SANITIZE_ADDRESS__)
    __sanitizer_finish_switch_fiber(f.fake, &m.schedulerStack, &m.schedulerStackSize);
#endif
    gThread.x = me;
}
inline void Entry()
{
    Machine& m = machine;
#if defined(__SANITIZE_ADDRESS__)
    __sanitizer_finish_switch_fiber(nullptr, &m.schedulerStack, &m.schedulerStackSize);
#endif
    m.body();
    Fiber& f = m.fibers[m.current];
    f.done = true;
    --m.alive;
    ++m.progress;
#if defined(__SANITIZE_ADDRESS__)
    __sanitizer_start_switch_fiber(nullptr, m.schedulerStack, m.schedulerStackSize);
#endif
    swapcontext(&f.context, &m.scheduler);
}

// A launch of kernel, grid blocks of threads threads
inline void Run(uint32_t threads, Dim grid, const std::function<void()>& kernel)
{
    Machine& m = machine;
    if (threads % 32) Stop("a block of part of a warp");
    m.body = kernel;
    if (m.fibers.size() < threads) m.fibers.resize(threads);
    m.warps.resize(threads / 32);
    gBlockDim = {threads, 1, 1};
    for (uint32_t z = 0; z < grid.z; ++z)
        for (uint32_t y = 0; y < grid.y; ++y)
            for (uint32_t x = 0; x < grid.x; ++x)
            {
                gBlock = {x, y, z};
                for (auto& w : m.warps) w = {};
                m.block = {};
                m.alive = threads;
                for (uint32_t i = 0; i < threads; ++i)
                {
                    Fiber& f = m.fibers[i];
                    if (!f.stack) f.stack = std::make_unique<char[]>(Machine::kStack);
                    f.done = false;
                    f.fake = nullptr;
                    getcontext(&f.context);
                    f.context.uc_stack.ss_sp = f.stack.get();
                    f.context.uc_stack.ss_size = Machine::kStack;
                    f.context.uc_link = nullptr;
                    makecontext(&f.context, &Entry, 0);
                }
                while (m.alive)
                {
                    const uint64_t before = m.progress;
                    for (uint32_t i = 0; i < threads; ++i)
                    {
                        Fiber& f = m.fibers[i];
                        if (f.done) continue;
                        m.current = i;
                        gThread = {i, 0, 0};
#if defined(__SANITIZE_ADDRESS__)
                        __sanitizer_start_switch_fiber(&m.schedulerFake, f.stack.get(), Machine::kStack);
#endif
                        swapcontext(&m.scheduler, &f.context);
#if defined(__SANITIZE_ADDRESS__)
                        __sanitizer_finish_switch_fiber(m.schedulerFake, nullptr, nullptr);
#endif
                    }
                    if (m.progress == before) Stop("threads wait for ones that have ended or are elsewhere");
                }
            }
}

// The lanes of the caller's warp meet; the last one computes for all
template <class In, class Out, class F>
void Warp(const char* at, const In& in, Out& out, const F& compute)
{
    Machine& m = machine;
    Meeting& w = m.warps[m.current / 32];
    const uint32_t lane = m.current % 32;
    if (w.here && std::strcmp(w.at, at)) Stop("a warp's lanes are at different instructions");
    w.at = at;
    w.in[lane] = &in;
    w.out[lane] = &out;
    ++m.progress;
    const uint64_t time = w.times;
    if (++w.here == 32)
    {
        const In* ins[32];
        Out* outs[32];
        for (int i = 0; i < 32; ++i) { ins[i] = static_cast<const In*>(w.in[i]); outs[i] = static_cast<Out*>(w.out[i]); }
        compute(ins, outs);
        w.here = 0;
        ++w.times;
    }
    else
        while (w.times == time) Yield();
}
inline void Barrier()
{
    Machine& m = machine;
    ++m.progress;
    const uint64_t time = m.block.times;
    if (++m.block.here == gBlockDim.x)
    {
        m.block.here = 0;
        ++m.block.times;
    }
    else
        while (m.block.times == time) Yield();
}

// mma.sync's s8 x s8 -> s32: groupID g = lane / 4, threadID_in_group t = lane % 4. A's rows g and g + 8 are the
// registers a0, a2 and a1, a3 (k 4t .. 4t + 3, and 16 further for a2, a3), B's column g the registers b0 (k 4t ..) and
// b1 (16 further), C's columns 2t and 2t + 1 of row g the registers c0, c1, of row g + 8 c2, c3
struct MmaIn { uint32_t a[4], b[2]; int c[4]; };
struct MmaOut { int c[4]; };
template <int ROWS, int DEPTH>
void Multiply(const char* at, const MmaIn& in, MmaOut& out)
{
    Warp(at, in, out, [](const MmaIn* const* ins, MmaOut* const* outs)
    {
        ++machine.multiplies;
        int a[16][32]{}, b[32][8]{};
        for (int lane = 0; lane < 32; ++lane)
        {
            const int g = lane / 4, t = lane % 4;
            for (int i = 0; i < 4; ++i)
            {
                const auto byte = [i](uint32_t v) { return int(int8_t(v >> (8 * i))); };
                a[g][4 * t + i] = byte(ins[lane]->a[0]);
                b[4 * t + i][g] = byte(ins[lane]->b[0]);
                if (ROWS == 16) a[g + 8][4 * t + i] = byte(ins[lane]->a[1]);
                if (DEPTH == 32)
                {
                    a[g][16 + 4 * t + i] = byte(ins[lane]->a[2]);
                    a[g + 8][16 + 4 * t + i] = byte(ins[lane]->a[3]);
                    b[16 + 4 * t + i][g] = byte(ins[lane]->b[1]);
                }
            }
        }
        for (int lane = 0; lane < 32; ++lane)
            for (int i = 0; i < ROWS / 4; ++i)
            {
                const int row = lane / 4 + (i >= 2 ? 8 : 0), column = lane % 4 * 2 + (i & 1);
                uint32_t sum = uint32_t(ins[lane]->c[i]);
                for (int k = 0; k < DEPTH; ++k) sum += uint32_t(a[row][k] * b[k][column]);
                outs[lane]->c[i] = int(sum);
            }
    });
}
inline void Mma32(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    const MmaIn in{{a0, a1, a2, a3}, {b0, b1}, {c[0], c[1], c[2], c[3]}};
    MmaOut out{};
    Multiply<16, 32>("m16n8k32", in, out);
    std::memcpy(c, out.c, sizeof(c));
}
inline void Mma16(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0)
{
    const MmaIn in{{a0, a1, 0, 0}, {b0, 0}, {c[0], c[1], c[2], c[3]}};
    MmaOut out{};
    Multiply<16, 16>("m16n8k16", in, out);
    std::memcpy(c, out.c, sizeof(c));
}
inline void Mma8(int& c0, int& c1, uint32_t a, uint32_t b)
{
    const MmaIn in{{a, 0, 0, 0}, {b, 0}, {c0, c1, 0, 0}};
    MmaOut out{};
    Multiply<8, 16>("m8n8k16", in, out);
    c0 = out.c[0];
    c1 = out.c[1];
}
inline int Dot4(uint32_t a, uint32_t b)
{
    int sum = 0;
    for (int i = 0; i < 4; ++i) sum += int(int8_t(a >> (8 * i))) * int(int8_t(b >> (8 * i)));
    return sum;
}

// What a descriptor names: a texture array of four dwords a texel, or a buffer of them (w elements)
struct Texture
{
    int w = 0, h = 0, layers = 0;
    std::vector<uint32_t> data;
    Texture() = default;
    Texture(int width, int height, int count) : w(width), h(height), layers(count), data(size_t(width) * height * count * 4) {}
    uint32_t* At(int x, int y, int layer)
    {
        if (x < 0 || y < 0 || layer < 0 || x >= w || y >= h || layer >= layers) return nullptr;
        return data.data() + ((size_t(layer) * h + y) * w + x) * 4;
    }
    uint64_t Handle() { return reinterpret_cast<uint64_t>(this); }
};
inline uint4 Fetch2D(uint64_t texture, int x, int y, int layer)
{
    const uint32_t* t = reinterpret_cast<Texture*>(texture)->At(x, y, layer);
    return t ? uint4{t[0], t[1], t[2], t[3]} : uint4{};
}
inline uint4 Fetch1D(uint64_t texture, int element) { return Fetch2D(texture, element, 0, 0); }
inline uint4 LoadTexel(uint64_t surface, int x, int y, int layer) { return Fetch2D(surface, x, y, layer); }
inline void StoreTexel(uint64_t surface, int x, int y, int layer, uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    if (uint32_t* t = reinterpret_cast<Texture*>(surface)->At(x, y, layer)) { t[0] = a; t[1] = b; t[2] = c; t[3] = d; }
}

template <class T> T Shuffle(const char* at, T v, uint32_t from)
{
    struct In { T v; uint32_t from; };
    const In in{v, from};
    T out{};
    Warp(at, in, out, [](const In* const* ins, T* const* outs)
    {
        T got[32];
        for (int i = 0; i < 32; ++i) got[i] = ins[ins[i]->from]->v;
        for (int i = 0; i < 32; ++i) *outs[i] = got[i];
    });
    return out;
}
}

#define threadIdx cuda_emu::gThread
#define blockIdx cuda_emu::gBlock
#define blockDim cuda_emu::gBlockDim

inline void __syncthreads() { cuda_emu::Barrier(); }
template <class T> T __shfl_xor_sync(uint32_t, T v, uint32_t mask) { return cuda_emu::Shuffle("shfl.xor", v, (threadIdx.x % 32) ^ mask); }
template <class T> T __shfl_sync(uint32_t, T v, int from) { return cuda_emu::Shuffle("shfl.idx", v, uint32_t(from) & 31); }
template <class T> T __shfl_down_sync(uint32_t, T v, uint32_t by)
{
    const uint32_t lane = threadIdx.x % 32;
    return cuda_emu::Shuffle("shfl.down", v, lane + by < 32 ? lane + by : lane);
}
inline uint32_t __ballot_sync(uint32_t, bool vote)
{
    uint32_t out = 0;
    cuda_emu::Warp("vote.ballot", vote, out, [](const bool* const* ins, uint32_t* const* outs)
    {
        uint32_t mask = 0;
        for (int i = 0; i < 32; ++i) mask |= uint32_t(*ins[i]) << i;
        for (int i = 0; i < 32; ++i) *outs[i] = mask;
    });
    return out;
}
inline int __popc(uint32_t v) { return __builtin_popcount(v); }
inline uint32_t atomicAdd(uint32_t* at, uint32_t v) { const uint32_t was = *at; *at = was + v; return was; }
inline uint32_t atomicMin(uint32_t* at, uint32_t v) { const uint32_t was = *at; if (v < was) *at = v; return was; }
inline uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t s)
{
    const uint64_t bytes = uint64_t(y) << 32 | x;
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) out |= uint32_t(bytes >> (8 * ((s >> (4 * i)) & 7)) & 0xFF) << (8 * i);
    return out;
}
inline float __int2float_rn(int v) { return float(v); }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline int __float2int_rz(float v)
{
    return v != v ? 0 : v >= 2147483648.0f ? 2147483647 : v <= -2147483648.0f ? int(0x80000000) : int(v);
}
inline float __uint_as_float(uint32_t v) { float f; std::memcpy(&f, &v, 4); return f; }
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
