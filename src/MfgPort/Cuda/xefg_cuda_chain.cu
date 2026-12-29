// SPDX-License-Identifier: GPL-3.0-or-later
// XeFG's fusion U-Net (model 16) as one chain of tensor-core kernels in buffers of its own. The conv, up, repack and
// self-test kernels are those of src/shaders/PortCuda.cu of dlssg-to-xefg by FakeMichau (GPL-3.0, commit ba2f839c),
// fitted to this route: built with nvcc, the weights and the U-Net's two ends taken from XeFG's own descriptors (as
// xefg_cuda_layers.cu does), and the requantization fused, so the picture is byte for byte that of xefg_cuda_layers.cu.
//
// What makes it faster than a kernel a layer: a lane loads its fragment of the weights (A, rows = output channels) and
// of the activations (B, columns = pixels) straight from memory, the sums (C) are requantized where they are, and each
// lane stores finished bytes. No textures between the layers, no shared memory, no waiting inside a kernel.
//
// Tensors ("PM", pixel major): [rows][WP][C] bytes with a halo of one pixel left and top, so pixel (x, y) is at
// ((y + 1) * WP + x + 1) * C. A conv position's taps of one kernel row are then 3 * C contiguous bytes, which the
// K loop walks KB bytes a step (KB = 32, or 16 on sm_75): 3 * ceil(3 * C / KB) steps, the tail of a row against
// zero weights. Channels are stored permuted (CudaChainPlan.h StoragePos) so that the bytes one lane ends up holding
// are neighbours: a lane has output channels g, g + 8, 16 + g, 24 + g of a 32-channel block for two pixels.
//
// Weights: [block of 32 output channels][K step][tile][lane] fragments in register order (chain_repack_w below), a
// contiguous stream per block. Params: a (scale, bias) pair of floats per output channel, in storage order.
//
// A warp makes units of XT B tiles (8 conv columns each; POOL: of two conv rows, 2x2 max of the sums) x ND blocks of
// output channels, units one after another. Grid: x = units / (warps of a block * units a warp makes), y = blocks / ND.
#include "xefg_cuda_device.h"
#include "xefg_cuda_flow.h"

namespace
{
// Addresses stay pointers from the kernel's parameters to the access: the compiler then knows they are global memory,
// where an address made from an integer gets the slower generic load
typedef const unsigned char* RPtr;
typedef unsigned char* WPtr;
DEVI uint32_t Ld32(RPtr p) { return *(const uint32_t*)p; }
DEVI uint64_t Ld64(RPtr p) { return *(const uint64_t*)p; }
DEVI uint4 Ld128(RPtr p) { return *(const uint4*)p; }
DEVI void St16(WPtr p, uint32_t v) { *(unsigned short*)p = (unsigned short)v; }
DEVI void St32(WPtr p, uint32_t v) { *(uint32_t*)p = v; }
DEVI void St128(WPtr p, uint4 v) { *(uint4*)p = v; }
DEVI uint32_t Lane() { return threadIdx.x & 31; }
DEVI uint32_t Warp() { return threadIdx.x >> 5; }
DEVI uint32_t WarpsPerBlock() { return blockDim.x >> 5; }
DEVI uint32_t Thread() { return blockIdx.x * blockDim.x + threadIdx.x; }

// The architecture these are built for, which the self-test answers: 75, 86, 89 or 120
constexpr uint32_t kSm = __CUDA_ARCH__ / 10;

#if __CUDA_ARCH__ >= 800 && !defined(XEFG_CUDA_MMA_M8N8K16)
// m16n8k32: A 16 x 32 (4 registers a lane), B 32 x 8 (2), C 16 x 8 (4)
constexpr int KB = 32, OCT = 16, AFRAG_BYTES = 16;
struct AFrag { uint4 v; };
struct BFrag { uint64_t v; };
struct CFrag { int c[4]; };
DEVI AFrag LoadA(RPtr tile, uint32_t lane) { AFrag a; a.v = Ld128(tile + lane * 16); return a; }
DEVI BFrag LoadB(RPtr p) { BFrag b; b.v = Ld64(p); return b; }
DEVI void Mma(CFrag& c, const AFrag& a, const BFrag& b)
{
    Mma32(c.c, a.v.x, a.v.y, a.v.z, a.v.w, uint32_t(b.v), uint32_t(b.v >> 32));
}
// The sum of output byte k (of the 4, or 2 for 16-channel outputs, a lane stores per pixel) at pixel column i of its
// two, from the tiles of one block
DEVI int Sum(const CFrag* tiles, int k, int i) { return tiles[k >> 1].c[(k & 1) * 2 + i]; }
#else
// m8n8k16: A 8 x 16 (1 register a lane), B 16 x 8 (1), C 8 x 8 (2)
constexpr int KB = 16, OCT = 8, AFRAG_BYTES = 4;
struct AFrag { uint32_t v; };
struct BFrag { uint32_t v; };
struct CFrag { int c[2]; };
DEVI AFrag LoadA(RPtr tile, uint32_t lane) { AFrag a; a.v = Ld32(tile + lane * 4); return a; }
DEVI BFrag LoadB(RPtr p) { BFrag b; b.v = Ld32(p); return b; }
DEVI void Mma(CFrag& c, const AFrag& a, const BFrag& b) { Mma8(c.c[0], c.c[1], a.v, b.v); }
DEVI int Sum(const CFrag* tiles, int k, int i) { return tiles[k].c[i]; }
#endif

DEVI uint32_t RequantParam(int sum, uint64_t param, int lo)
{
    return Requant(sum, __uint_as_float(uint32_t(param)), __uint_as_float(uint32_t(param >> 32)), lo);
}

// CIN, COUT: channels; POOL: 2x2 max of the sums. ND: blocks of output channels a unit makes (COUT 16: its one half
// block); XT: B tiles of a unit.
// size: outW | outH << 32 (pixels stored). pitch: inWP | outWP << 32. units: unitsX | unitsY << 32.
// numbers: the lower bound (as int) | units a warp makes one after another << 32
template <int CIN, int COUT, int POOL, int ND, int XT>
DEVI void Conv(RPtr in, RPtr wt, RPtr par, WPtr out, uint64_t size, uint64_t pitch, uint64_t units, uint64_t numbers)
{
    constexpr int OCB = COUT == 16 ? 16 : 32;          // output channels of a block
    constexpr int TPB = OCB / OCT;                     // A tiles of a block
    constexpr int OB = OCB / 8;                        // bytes a lane stores per pixel and block
    constexpr int NT = ND * TPB;                       // A tiles of a unit
    constexpr int ROWS = POOL ? 2 : 1;
    constexpr int NB = XT * ROWS;                      // B tiles of a unit
    constexpr uint32_t SPR = (3 * CIN + KB - 1) / KB;  // K steps of a kernel row
    constexpr uint32_t KS = 3 * SPR;
    constexpr uint32_t STEP_BYTES = TPB * 32 * AFRAG_BYTES;   // a block's weights of one K step
    constexpr uint32_t BLOCKS = COUT / OCB;

    const uint32_t lane = Lane(), g = lane >> 2, t = lane & 3;
    const uint32_t outW = uint32_t(size), outH = uint32_t(size >> 32), inWP = uint32_t(pitch), outWP = uint32_t(pitch >> 32);
    const uint32_t unitsX = uint32_t(units), unitsY = uint32_t(units >> 32), perWarp = uint32_t(numbers >> 32);
    const int lo = int(uint32_t(numbers));
    const uint32_t block0 = blockIdx.y * ND;

    // The unit's blocks; where ND doesn't divide them, the last group makes its last block again and doesn't store it
    uint32_t block[ND];
#pragma unroll
    for (int d = 0; d < ND; d++)
        block[d] = block0 + d < BLOCKS ? block0 + d : BLOCKS - 1;

    // The lane's requantization: storage channels OB * g .. + OB - 1 of each block
    uint64_t param[ND][4];
#pragma unroll
    for (int d = 0; d < ND; d++)
#pragma unroll
        for (int k = 0; k < OB; k++)
            param[d][k] = Ld64(par + (block[d] * OCB + OB * g + k) * 8);

    for (uint32_t p = 0; p < perWarp; p++)
    {
        const uint32_t unit = (blockIdx.x * WarpsPerBlock() + Warp()) * perWarp + p;
        // The same for all of a warp's lanes: the multiplies below run with every lane or none
        if (unit >= unitsX * unitsY)
            break;
        const uint32_t ux = unit % unitsX, uy = unit / unitsX;
        // Conv column of the lane's pixel column in B tile 0, and the unit's first conv row
        const uint32_t x0 = ux * 8 * XT + g, y0 = uy * ROWS;

        CFrag acc[NB][NT];
#pragma unroll
        for (int b = 0; b < NB; b++)
#pragma unroll
            for (int n = 0; n < NT; n++)
#pragma unroll
                for (int i = 0; i < int(sizeof(CFrag) / 4); i++)
                    acc[b][n].c[i] = 0;

        // B tile b = r * XT + x: conv row y0 + r, columns x0 + 8 * x; its K bytes of kernel row 0 start at the
        // halo'd input pixel (column, row), a lane's at KB / 4 * t in each step
        RPtr pb[NB];
#pragma unroll
        for (int b = 0; b < NB; b++)
            pb[b] = in + (uint64_t(y0 + b / XT) * inWP + (x0 + 8 * (b % XT))) * CIN + (KB / 4) * t;
        // A tile n = block d * TPB + tile of the block: a contiguous stream of K steps per block
        RPtr pa[NT];
#pragma unroll
        for (int n = 0; n < NT; n++)
            pa[n] = wt + uint64_t(block[n / TPB]) * KS * STEP_BYTES + (n % TPB) * 32 * AFRAG_BYTES;
        const uint64_t rowJump = uint64_t(inWP) * CIN - uint64_t(SPR) * KB;

        // One step ahead: the next step's loads go out before this step's multiplies, between two sets of
        // registers in turn (copying a set to the other costs a move per register and step)
        uint32_t inRow = 0;
        const auto loadNext = [&](AFrag* an, BFrag* bn)
            {
                const uint64_t advance = ++inRow == SPR ? KB + rowJump : KB;
                inRow = inRow == SPR ? 0 : inRow;
#pragma unroll
                for (int n = 0; n < NT; n++)
                {
                    pa[n] += STEP_BYTES;
                    an[n] = LoadA(pa[n], lane);
                }
#pragma unroll
                for (int b = 0; b < NB; b++)
                {
                    pb[b] += advance;
                    bn[b] = LoadB(pb[b]);
                }
            };
        const auto multiply = [&](const AFrag* a, const BFrag* bf)
            {
#pragma unroll
                for (int b = 0; b < NB; b++)
#pragma unroll
                    for (int n = 0; n < NT; n++)
                        Mma(acc[b][n], a[n], bf[b]);
            };
        AFrag a0[NT], a1[NT];
        BFrag b0[NB], b1[NB];
#pragma unroll
        for (int n = 0; n < NT; n++)
            a0[n] = LoadA(pa[n], lane);
#pragma unroll
        for (int b = 0; b < NB; b++)
            b0[b] = LoadB(pb[b]);
        for (uint32_t s = 0; s + 2 < KS; s += 2)
        {
            loadNext(a1, b1);
            multiply(a0, b0);
            loadNext(a0, b0);
            multiply(a1, b1);
        }
        if (KS % 2 == 0)
        {
            loadNext(a1, b1);
            multiply(a0, b0);
            multiply(a1, b1);
        }
        else
            multiply(a0, b0);

        // The lane's pixel columns 2t and 2t + 1 of each B tile (POOL: their one pooled pixel)
#pragma unroll
        for (int x = 0; x < XT; x++)
#pragma unroll
            for (int i = 0; i < (POOL ? 1 : 2); i++)
            {
                const uint32_t px = POOL ? ux * 4 * XT + 4 * x + t : ux * 8 * XT + 8 * x + 2 * t + i;
                const bool inside = px < outW && uy < outH;
#pragma unroll
                for (int d = 0; d < ND; d++)
                {
                    uint32_t bytes = 0;
#pragma unroll
                    for (int k = 0; k < OB; k++)
                    {
                        int sum = Sum(&acc[x][d * TPB], k, i);
                        if (POOL)
                            sum = max(max(sum, Sum(&acc[x][d * TPB], k, 1)),
                                max(Sum(&acc[NB - XT + x][d * TPB], k, 0), Sum(&acc[NB - XT + x][d * TPB], k, 1)));
                        bytes |= RequantParam(sum, param[d][k], lo) << (8 * k);
                    }
                    const WPtr at = out + (uint64_t(uy + 1) * outWP + px + 1) * COUT + block[d] * OCB + OB * g;
                    if (inside && block0 + d < BLOCKS)
                    {
                        if (OB == 4)
                            St32(at, bytes);
                        else
                            St16(at, bytes);
                    }
                }
            }
    }
}

// Where the channel stored at a position of a C-channel tensor's pixel belongs (CudaChainPlan.h StoragePos)
DEVI uint32_t ChannelAt(uint32_t c, uint32_t pos)
{
    if (c == 16)
        return (pos >> 1) + 8 * (pos & 1);
    const uint32_t r = pos % 32;
    return pos - r + (r >> 2) + 8 * (r & 3);
}
DEVI uint32_t StoragePos(uint32_t c, uint32_t ch)
{
    if (c == 16)
        return 2 * (ch % 8) + ch / 8;
    const uint32_t r = ch % 32;
    return ch - r + 4 * (r % 8) + r / 8;
}

// The U-Net's up layers' input: out(X, Y) = clamp(skip + (9 near + far + 3 (near-x far-y + far-x near-y)) / 16, 0, 127)
// per signed byte, C division, near = X / 2, far = near - 1 for even X, + 1 for odd; low-res pixels outside are 0. low
// and out are PM tensors of c channels in storage order. So is the skip tensor, but the last up layer's is the input
// texture of the U-Net itself (FROM_TEXTURE, c 16), channels in order.
//
// A thread makes the same dword of the four output pixels over one low-res pixel, which share its neighbourhood, two
// bytes at a time: the even and the odd bytes of a dword in the 16-bit halves of a register, every byte + 128 so
// that nothing is negative and no half carries into the other. Grid: x over a low-res row's dwords, y its rows.
// size: outW | outH << 32; pitch: lowWP | outWP << 32; geometry: c | skipWP << 32
DEVI uint32_t EvenBytes(uint32_t v) { return v & 0x00FF00FFu; }
DEVI uint32_t OddBytes(uint32_t v) { return (v >> 8) & 0x00FF00FFu; }

// The four outputs' sums + 2048 of one half: 9 near + far + 3 (the two between), h the 3x3 low-res neighbourhood
DEVI void UpSums(const uint32_t h[3][3], uint32_t sums[4])
{
    const uint32_t near9 = (h[1][1] << 3) + h[1][1];
    const uint32_t top = near9 + (h[0][1] << 1) + h[0][1], bottom = near9 + (h[2][1] << 1) + h[2][1];
    const uint32_t left = (h[1][0] << 1) + h[1][0], right = (h[1][2] << 1) + h[1][2];
    sums[0] = top + left + h[0][0];
    sums[1] = top + right + h[0][2];
    sums[2] = bottom + left + h[2][0];
    sums[3] = bottom + right + h[2][2];
}

// Two output bytes from their sums + 2048 (12 bits a half) and the skip's two bytes + 128
DEVI uint32_t UpBytes(uint32_t sum, uint32_t skip)
{
    // / 16 towards zero: 15 more for a negative sum, which is one whose bit 11 is clear under the 2048. The quotient
    // keeps 128 of it
    const uint32_t negative = (~sum >> 11) & 0x00010001u;
    const uint32_t quotient = ((sum + (negative << 4) - negative) >> 4) & 0x00FF00FFu;
    // Both are 128 too high: 256 + the value, whose bit 8 says it isn't negative
    const uint32_t biased = quotient + skip;
    const uint32_t positive = (biased >> 8) & 0x00010001u, value = biased & 0x00FF00FFu, over = (value >> 7) & 0x00010001u;
    return (value | ((over << 7) - over)) & 0x007F007Fu & ((positive << 8) - positive);
}

template <bool FROM_TEXTURE>
DEVI void Up(RPtr low, RPtr skip, uint64_t skipTexture, WPtr out, uint64_t size, uint64_t pitch, uint64_t geometry)
{
    const uint32_t outW = uint32_t(size), outH = uint32_t(size >> 32), lowWP = uint32_t(pitch), outWP = uint32_t(pitch >> 32);
    const uint32_t c = uint32_t(geometry), skipWP = uint32_t(geometry >> 32);
    const uint32_t words = c / 4;
    const uint32_t index = Thread();
    // Low-res pixel (n, m), which is at (n + 1, m + 1) with the halo; the halo is 0 like pixels outside
    const uint32_t w = index % words, n = index / words, m = blockIdx.y;
    if (2 * n >= outW || 2 * m >= outH)
        return;

    uint32_t even[3][3], odd[3][3];
#pragma unroll
    for (uint32_t dy = 0; dy < 3; dy++)
#pragma unroll
        for (uint32_t dx = 0; dx < 3; dx++)
        {
            const uint32_t v = Ld32(low + (uint64_t(m + dy) * lowWP + n + dx) * c + w * 4) ^ 0x80808080u;
            even[dy][dx] = EvenBytes(v);
            odd[dy][dx] = OddBytes(v);
        }
    uint32_t evenSums[4], oddSums[4];
    UpSums(even, evenSums);
    UpSums(odd, oddSums);

#pragma unroll
    for (uint32_t q = 0; q < 4; q++)
    {
        const uint32_t x = 2 * n + (q & 1), y = 2 * m + (q >> 1);
        if (x >= outW || y >= outH)
            continue;
        uint32_t sk;
        if (FROM_TEXTURE)
        {
            // Stored bytes 4w .. 4w + 3 are channels 2w, 2w + 8, 2w + 1, 2w + 9: two bytes of the texel's dword w / 2
            // and two of the dword two further
            const uint4 texel = Fetch2D(skipTexture, int(x), int(y), 0);
            const uint32_t a = Component(texel, int(w / 2)), b = Component(texel, int(w / 2 + 2));
            const uint32_t shift = (w & 1) * 16;
            sk = ((a >> shift) & 0xFF) | ((b >> shift) & 0xFF) << 8 | ((a >> (shift + 8)) & 0xFF) << 16 |
                ((b >> (shift + 8)) & 0xFF) << 24;
        }
        else
            sk = Ld32(skip + (uint64_t(y + 1) * skipWP + x + 1) * c + w * 4);
        sk ^= 0x80808080u;
        St32(out + (uint64_t(y + 1) * outWP + x + 1) * c + w * 4,
            UpBytes(evenSums[q], EvenBytes(sk)) | UpBytes(oddSums[q], OddBytes(sk)) << 8);
    }
}

// The last conv's pixel (x, y) as the texel XeFG's texture has it: channel ch is the stored byte StoragePos(16, ch)
DEVI uint4 LastTexel(RPtr in, uint32_t wp, uint32_t x, uint32_t y)
{
    const uint4 stored = Ld128(in + (uint64_t(y + 1) * wp + x + 1) * 16);
    uint32_t texel[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        // Channels 4i .. 4i + 3 are every second byte from 8i % 16 + i / 2, two of each of two neighbouring dwords
        const uint32_t a = Component(stored, (i & 1) * 2), b = Component(stored, (i & 1) * 2 + 1);
        const uint32_t shift = i >= 2 ? 8 : 0;
        texel[i] = ((a >> shift) & 0xFF) | ((a >> (16 + shift)) & 0xFF) << 8 | ((b >> shift) & 0xFF) << 16 |
            ((b >> (16 + shift)) & 0xFF) << 24;
    }
    return make_uint4(texel[0], texel[1], texel[2], texel[3]);
}

DEVI uint32_t TestWord(uint32_t lane, uint32_t i) { return (lane * 0x9E3779B9u + i * 0x85EBCA6Bu + 0x7F4A7C15u) * 0xC2B2AE35u; }
}

// ---- The conv kernels: only those this architecture's picks name (xefg_cuda_chain_picks.inc) ----
#if __CUDA_ARCH__ >= 1000
#define XEFG_CHAIN_BLACKWELL
#elif __CUDA_ARCH__ >= 800
#define XEFG_CHAIN_AMPERE
#else
#define XEFG_CHAIN_TURING
#endif
#define VARIANT(name, CIN, COUT, POOL, ND, XT) \
    XEFG_CUDA_KERNEL void name(RPtr in, RPtr wt, RPtr par, WPtr out, uint64_t size, uint64_t pitch, uint64_t units, uint64_t numbers) \
    { Conv<CIN, COUT, POOL, ND, XT>(in, wt, par, out, size, pitch, units, numbers); }
#include "xefg_cuda_chain_variants.inc"
#undef VARIANT

// ---- The first layer of the two flow nets, which the kernels a layer at a time leave out ----
XEFG_CUDA_KERNEL void __launch_bounds__(128, 2) chain_down112(const XefgCudaParams p) { Flow<7, 8, 16, 8, 4, 2>(p); }
XEFG_CUDA_KERNEL void __launch_bounds__(128, 2) chain_down32(const XefgCudaParams p) { Flow<2, 16, 17, 8, 4, 2>(p); }

// ---- The kernels around them. A thread makes 4 bytes unless said otherwise; grids are x over a row's or a buffer's
// threads in blocks of any size, y the rows where there are any ----

XEFG_CUDA_KERNEL void chain_up(RPtr low, RPtr skip, WPtr out, uint64_t size, uint64_t pitch, uint64_t geometry)
{
    Up<false>(low, skip, 0, out, size, pitch, geometry);
}
XEFG_CUDA_KERNEL void chain_up_texture(RPtr low, uint64_t skip, WPtr out, uint64_t size, uint64_t pitch, uint64_t geometry)
{
    Up<true>(low, nullptr, skip, out, size, pitch, geometry);
}

// XeFG's input texture -> the first conv's input, a PM tensor with the channels in order: every dword + 0x80808080 as
// L_aa016078 reads it, and a halo of the texels around the image as it would read them (0 outside the texture, so -128
// after the add): one pixel left and top, two right, three below, which is as far as the pooling conv's positions
// reach. A thread makes a texel. size: w | h << 32
XEFG_CUDA_KERNEL void chain_in(uint64_t input, WPtr out, uint64_t size, uint64_t wp)
{
    const uint32_t w = uint32_t(size), h = uint32_t(size >> 32), x = Thread(), y = blockIdx.y;
    if (x >= w + 3 || y >= h + 4)
        return;
    uint4 v = Fetch2D(input, int(x) - 1, int(y) - 1, 0);
    v.x += 0x80808080u; v.y += 0x80808080u; v.z += 0x80808080u; v.w += 0x80808080u;
    St128(out + (uint64_t(y) * uint32_t(wp) + x) * 16, v);
}

// The last conv's output -> XeFG's output texture, a thread a texel. size: w | h << 32, the positions XeFG's own
// Dispatch covers, which can be more than the image: a store outside the texture is discarded
XEFG_CUDA_KERNEL void chain_out(RPtr in, uint64_t output, uint64_t size, uint64_t wp)
{
    const uint32_t x = Thread(), y = blockIdx.y;
    if (x >= uint32_t(size) || y >= uint32_t(size >> 32))
        return;
    const uint4 v = LastTexel(in, uint32_t(wp), x, y);
    StoreTexel(output, int(x), int(y), 0, v.x, v.y, v.z, v.w);
}

// Both for a U-Net at a part of its size, after Valarck's (build_unet_scale_dxil.py and what PortUNetDown.hlsl and PortUNetUpscale.hlsl
// do on DirectX 12, GPL-3.0); at the whole size they are chain_in and chain_out.
// chain_in_part: every texel of the smaller image is the average of what it covers of XeFG's, at most 3 x 3 texels. out as chain_in
// makes it, but -128 all around, and skip, the last up layer's, as a conv's output lies. across and down: the smaller image's side |
// XeFG's << 32
XEFG_CUDA_KERNEL void chain_in_part(uint64_t input, WPtr out, WPtr skip, uint64_t across, uint64_t down, uint64_t wp)
{
    const uint32_t w = uint32_t(across), h = uint32_t(down), x = Thread(), y = blockIdx.y;
    if (x >= w + 3 || y >= h + 4)
        return;
    const uint64_t at = (uint64_t(y) * uint32_t(wp) + x) * 16;
    uint32_t texel[4] = {0, 0, 0, 0};
    if (x >= 1 && y >= 1 && x <= w && y <= h)
    {
        const int wholeW = int(across >> 32), wholeH = int(down >> 32);
        const float stepX = float(wholeW) / float(w), stepY = float(wholeH) / float(h);
        const float left = float(x - 1) * stepX, top = float(y - 1) * stepY;
        const int firstX = int(left), firstY = int(top);
        float sums[16], total = 0.0f;
#pragma unroll
        for (int c = 0; c < 16; c++)
            sums[c] = 0.0f;
        for (int dy = 0; dy < 3; dy++)
            for (int dx = 0; dx < 3; dx++)
            {
                const float wide = fminf(left + stepX, float(firstX + dx + 1)) - fmaxf(left, float(firstX + dx));
                const float tall = fminf(top + stepY, float(firstY + dy + 1)) - fmaxf(top, float(firstY + dy));
                if (wide <= 0.0f || tall <= 0.0f)
                    continue;
                const uint4 v = Fetch2D(input, min(firstX + dx, wholeW - 1), min(firstY + dy, wholeH - 1), 0);
#pragma unroll
                for (int c = 0; c < 16; c++)
                    sums[c] += wide * tall * float((Component(v, c / 4) >> (8 * (c & 3))) & 0xFF);
                total += wide * tall;
            }
#pragma unroll
        for (int c = 0; c < 16; c++)
            texel[c / 4] |= min(uint32_t(sums[c] / total + 0.5f), 255u) << (8 * (c & 3));
        uint32_t stored[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            // Stored bytes 4i .. 4i + 3 are channels 2i, 2i + 8, 2i + 1, 2i + 9
            const uint32_t a = texel[i / 2] >> (i & 1) * 16, b = texel[i / 2 + 2] >> (i & 1) * 16;
            stored[i] = (a & 0xFF) | (b & 0xFF) << 8 | ((a >> 8) & 0xFF) << 16 | ((b >> 8) & 0xFF) << 24;
        }
        St128(skip + at, make_uint4(stored[0], stored[1], stored[2], stored[3]));
    }
    St128(out + at, make_uint4(texel[0] + 0x80808080u, texel[1] + 0x80808080u, texel[2] + 0x80808080u, texel[3] + 0x80808080u));
}

// The smaller picture -> XeFG's output texture, bilinear, its edges held. picture: w | h << 32 of XeFG's, part: of the smaller one.
// across and down as above: the U-Net's sides, which model 16 pads, so that the two pictures lie on each other
XEFG_CUDA_KERNEL void chain_out_part(RPtr in, uint64_t output, uint64_t picture, uint64_t part, uint64_t across, uint64_t down, uint64_t wp)
{
    const uint32_t x = Thread(), y = blockIdx.y;
    if (x >= uint32_t(picture) || y >= uint32_t(picture >> 32))
        return;
    const float fx = (float(x) + 0.5f) * (float(uint32_t(across)) / float(uint32_t(across >> 32))) - 0.5f;
    const float fy = (float(y) + 0.5f) * (float(uint32_t(down)) / float(uint32_t(down >> 32))) - 0.5f;
    const int x0 = int(fx + 1.0f) - 1, y0 = int(fy + 1.0f) - 1, lastX = int(uint32_t(part)) - 1, lastY = int(uint32_t(part >> 32)) - 1;
    const float tx = fx - float(x0), ty = fy - float(y0);
    float sums[16];
#pragma unroll
    for (int c = 0; c < 16; c++)
        sums[c] = 0.5f;
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        const uint4 v = LastTexel(in, uint32_t(wp), uint32_t(min(max(x0 + (i & 1), 0), lastX)), uint32_t(min(max(y0 + (i >> 1), 0), lastY)));
        const float weight = (i & 1 ? tx : 1.0f - tx) * (i >> 1 ? ty : 1.0f - ty);
#pragma unroll
        for (int c = 0; c < 16; c++)
            sums[c] += weight * float((Component(v, c / 4) >> (8 * (c & 3))) & 0xFF);
    }
    uint32_t texel[4] = {0, 0, 0, 0};
#pragma unroll
    for (int c = 0; c < 16; c++)
        texel[c / 4] |= min(uint32_t(sums[c]), 255u) << (8 * (c & 3));
    StoreTexel(output, int(x), int(y), 0, texel[0], texel[1], texel[2], texel[3]);
}

// The same texels against the ones the layers' own programs left in XeFG's output texture. answer: { texels compared,
// texels that differ, the first of them as y << 16 | x }. image: w | h << 32; a texel past it that reads as 0 is taken
// for one outside the texture
XEFG_CUDA_KERNEL void chain_check(RPtr in, uint64_t output, WPtr answer, uint64_t size, uint64_t wp, uint64_t image)
{
    const uint32_t x = Thread(), y = blockIdx.y;
    const bool inside = x < uint32_t(size) && y < uint32_t(size >> 32);
    bool differs = false;
    if (inside)
    {
        const uint4 v = LastTexel(in, uint32_t(wp), x, y), was = LoadTexel(output, int(x), int(y), 0);
        const bool outsideTexture = (x >= uint32_t(image) || y >= uint32_t(image >> 32)) && !(was.x | was.y | was.z | was.w);
        differs = !outsideTexture && ((v.x ^ was.x) | (v.y ^ was.y) | (v.z ^ was.z) | (v.w ^ was.w)) != 0;
    }
    if (differs)
        atomicMin((uint32_t*)(answer + 8), y << 16 | x);
    const uint32_t seen = __ballot_sync(0xffffffffu, inside), wrong = __ballot_sync(0xffffffffu, differs);
    if (Lane() == 0)
    {
        if (wrong)
            atomicAdd((uint32_t*)(answer + 4), uint32_t(__popc(wrong)));
        if (seen)
            atomicAdd((uint32_t*)answer, uint32_t(__popc(seen)));
    }
}

// Before it: { 0, 0, all ones }
XEFG_CUDA_KERNEL void chain_check_start(WPtr answer)
{
    if (Lane() < 4)
        St32(answer + Lane() * 4, Lane() == 2 ? 0xffffffffu : 0);
}

// A conv's weights from XeFG's own buffer, element [oc / 16 * (cin / 16) + ic / 16][tap 9][ic % 16 / 4][oc % 16 / 4],
// component oc % 4, byte ic % 4 (xefg_cuda_layers.cu), into the fragments the conv kernels load, see the top.
// geometry: cin | cout << 32; order: 1 if the input tensor's channels are in storage order (a conv's or up's output),
// 0 if in order (the U-Net's input)
XEFG_CUDA_KERNEL void chain_repack_w(uint64_t weights, WPtr dst, uint64_t geometry, uint64_t order)
{
    const uint32_t cin = uint32_t(geometry), cout = uint32_t(geometry >> 32);
    const uint32_t ocb = cout == 16 ? 16 : 32, tpb = ocb / OCT, spr = (3 * cin + KB - 1) / KB, ks = 3 * spr;
    const uint32_t stepBytes = tpb * 32 * AFRAG_BYTES;
    const uint32_t at = Thread() * 4;
    if (at >= (cout / ocb) * ks * stepBytes)
        return;
    const uint32_t block = at / (ks * stepBytes), s = at / stepBytes % ks, tile = at % stepBytes / (32 * AFRAG_BYTES);
    const uint32_t lane = at % (32 * AFRAG_BYTES) / AFRAG_BYTES;
    uint32_t word = 0;
#pragma unroll
    for (uint32_t i = 0; i < 4; i++)
    {
        const uint32_t byte = at % AFRAG_BYTES + i;
        uint32_t row, m;
        if (KB == 32)
        {
            // Register byte -> row and K row of A, K row -> the step's memory byte (B's lanes load 8 bytes a register pair)
            const uint32_t k = 4 * (lane & 3) + (byte & 3) + (byte >= 8 ? 16 : 0);
            row = (lane >> 2) + ((byte >> 2) & 1) * 8;
            m = 8 * (k % 16 / 4) + (k & 3) + (k >= 16 ? 4 : 0);
        }
        else
        {
            row = lane >> 2;
            m = 4 * (lane & 3) + byte;
        }
        const uint32_t offset = s % spr * KB + m;
        if (offset < 3 * cin)
        {
            const uint32_t tap = s / spr * 3 + offset / cin, position = offset % cin;
            const uint32_t ic = order ? ChannelAt(cin, position) : position, oc = block * ocb + tile * OCT + row;
            const uint32_t element = (oc / 16 * (cin / 16) + ic / 16) * 144 + tap * 16 + ic % 16 / 4 * 4 + oc % 16 / 4;
            word |= ((Component(Fetch1D(weights, int(element)), int(oc & 3)) >> (8 * (ic & 3))) & 0xFF) << (8 * i);
        }
    }
    St32(dst + at, word);
}

// A conv's scales and biases from XeFG's own buffers into (scale, bias) pairs in storage order, a thread a channel
XEFG_CUDA_KERNEL void chain_repack_p(uint64_t scale, uint64_t bias, WPtr dst, uint64_t cout)
{
    const uint32_t oc = Thread();
    if (oc >= uint32_t(cout))
        return;
    const WPtr at = dst + uint64_t(StoragePos(uint32_t(cout), oc)) * 8;
    St32(at, Component(Fetch1D(scale, int(oc >> 2)), int(oc & 3)));
    St32(at + 4, Component(Fetch1D(bias, int(oc >> 2)), int(oc & 3)));
}

// The self-test, one warp each. chain_selftest_fill writes every lane's fragments, chain_selftest reads them back,
// multiplies once and stores the sums and what it was built for: with CudaChainPlan.h SelfTestPasses that checks that
// kernels run, reach buffers by their addresses and that the multiply's registers are where the kernels expect them
XEFG_CUDA_KERNEL void chain_selftest_fill(WPtr data)
{
    const uint32_t lane = Lane();
#pragma unroll
    for (uint32_t i = 0; i < 16; i++)
        St32(data + (lane * 16 + i) * 4, TestWord(lane, i));
}
XEFG_CUDA_KERNEL void chain_selftest(RPtr data, WPtr out)
{
    const uint32_t lane = Lane();
    const RPtr mine = data + lane * 64;
    AFrag a = LoadA(mine - lane * AFRAG_BYTES, lane);
    BFrag b = LoadB(mine + 16);
    CFrag c;
#pragma unroll
    for (uint32_t i = 0; i < sizeof(CFrag) / 4; i++)
        c.c[i] = int(Ld32(mine + 32 + i * 4));
    Mma(c, a, b);
#pragma unroll
    for (uint32_t i = 0; i < 4; i++)
        St32(out + (lane * 4 + i) * 4, i < sizeof(CFrag) / 4 ? uint32_t(c.c[i]) : 0);
    if (lane == 0)
    {
        St32(out + 128 * 4, 0xC0DA0000u | kSm);
        St32(out + 129 * 4, KB);
    }
}
