// The network port's 3x3 int8 convolutions as CUDA kernels on the tensor cores' integer matrix multiply (PTX mma.sync),
// launched into the game's D3D12 command list through NVAPI (NvCuda.h), and the small kernels around them. Built per
// architecture by build_cuda.py into PortCuda.h: SM 75 (Turing: m8n8k16 only) or 80 and up (m16n8k32). The same file
// compiles for the CPU with EMU defined (dev/cuda/host/emu.h), where a warp's 32 lanes run as fibers and the multiply
// is computed from the documented register layout: dev/cuda/host/emu_test.cpp checks every kernel that way.
//
// Everything stays in registers: a lane loads its fragment of the weights (A, rows = output channels) and of the
// activations (B, columns = pixels) straight from memory, the accumulators (C) are requantized where they are, and
// each lane stores finished bytes. No shared memory, no barriers.
//
// Tensors ("PM", pixel major): [rows][WP][C] bytes with a halo of one pixel left and top, so pixel (x, y) is at
// ((y + 1) * WP + x + 1) * C. A conv position's taps of one kernel row are then 3 * C contiguous bytes, which the
// K loop walks KB bytes a step (KB = 32, or 16 on SM 75): 3 * ceil(3 * C / KB) steps, the tail of a row against
// zero weights. Channels are stored permuted (PortCudaLayout.h StoragePos) so that the bytes one lane ends up holding
// are neighbours: a lane has output channels g, g + 8, 16 + g, 24 + g of a 32-channel block for two pixels.
//
// Weights: [block of 32 output channels][K step][tile][lane] fragments in register order (repack_w below), a
// contiguous stream per block. Params: 8 bytes per output channel in storage order, (bias, negative scale) ints for
// the flow nets, (scale, bias) floats for the U-Net.
//
// A warp makes units of XT B tiles (8 conv columns each; POOL: of two conv rows, 2x2 max of the sums) x ND blocks of
// output channels, PL units one after another. Grid: x = units / (warps of a block * PL), y = blocks / ND.

#ifdef EMU
#include "emu.h"
#else
#include <__clang_cuda_builtin_vars.h>
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef u32 v4u32 __attribute__((ext_vector_type(4)));
#define KERNEL extern "C" __attribute__((global)) void
#define DEVICE __attribute__((device)) static inline __attribute__((always_inline))
// Addresses stay pointers from the kernel's parameters to the access: the compiler then knows they are global
// memory, where an address made from an integer gets the slower generic load
typedef const unsigned char* RPtr;
typedef unsigned char* WPtr;
DEVICE u32 Ld8(RPtr p) { return *p; }
DEVICE u32 Ld32(RPtr p) { return *(const u32*)p; }
DEVICE u64 Ld64(RPtr p) { return *(const u64*)p; }
DEVICE v4u32 Ld128(RPtr p) { return *(const v4u32*)p; }
DEVICE void St16(WPtr p, u32 v) { *(unsigned short*)p = (unsigned short)v; }
DEVICE void St32(WPtr p, u32 v) { *(u32*)p = v; }
DEVICE u32 Lane() { return threadIdx.x & 31; }
DEVICE u32 Warp() { return threadIdx.x >> 5; }
DEVICE u32 WarpsPerBlock() { return blockDim.x >> 5; }
DEVICE u32 BlockX() { return blockIdx.x; }
DEVICE u32 BlockY() { return blockIdx.y; }
#endif

#ifndef SM
#error SM: the architecture the kernels are built for (75, 86, 89, 120)
#endif

#if SM >= 80
// m16n8k32: A 16 x 32 (4 registers a lane), B 32 x 8 (2), C 16 x 8 (4)
#define KB 32
#define OCT 16
struct AFrag { v4u32 v; };
struct BFrag { u64 v; };
struct CFrag { i32 c[4]; };
DEVICE AFrag LoadA(RPtr tile, u32 lane) { AFrag a; a.v = Ld128(tile + lane * 16); return a; }
DEVICE BFrag LoadB(RPtr p) { BFrag b; b.v = Ld64(p); return b; }
#define AFRAG_BYTES 16
DEVICE void Mma(CFrag& c, const AFrag& a, const BFrag& b)
{
#ifdef EMU
	emu::Mma16x8x32(c.c, a.v, b.v);
#else
	const u32 a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], b0 = (u32)b.v, b1 = (u32)(b.v >> 32);
	asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
		: "+r"(c.c[0]), "+r"(c.c[1]), "+r"(c.c[2]), "+r"(c.c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
// The sum of output byte k (of the 4, or 2 for 16-channel outputs, a lane stores per pixel) at pixel column i of its
// two, from the tiles of one block
#define SUM(tiles, k, i) (tiles)[(k) >> 1].c[((k) & 1) * 2 + (i)]
#else
// m8n8k16: A 8 x 16 (1 register a lane), B 16 x 8 (1), C 8 x 8 (2)
#define KB 16
#define OCT 8
struct AFrag { u32 v; };
struct BFrag { u32 v; };
struct CFrag { i32 c[2]; };
DEVICE AFrag LoadA(RPtr tile, u32 lane) { AFrag a; a.v = Ld32(tile + lane * 4); return a; }
DEVICE BFrag LoadB(RPtr p) { BFrag b; b.v = Ld32(p); return b; }
#define AFRAG_BYTES 4
DEVICE void Mma(CFrag& c, const AFrag& a, const BFrag& b)
{
#ifdef EMU
	emu::Mma8x8x16(c.c, a.v, b.v);
#else
	asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
		: "+r"(c.c[0]), "+r"(c.c[1]) : "r"(a.v), "r"(b.v));
#endif
}
#define SUM(tiles, k, i) (tiles)[k].c[i]
#endif

DEVICE i32 Min(i32 a, i32 b) { return a < b ? a : b; }
DEVICE i32 Max(i32 a, i32 b) { return a > b ? a : b; }
DEVICE float AsFloat(u32 v) { return __builtin_bit_cast(float, v); }

// XeFG's flow nets: sum + bias clamped to [-clampV, clampV - 1], positive and negative part scaled and shifted with
// rounding apiece, then [-128, 127] (src/shaders/PortConv.hlsl Requant)
DEVICE u32 RequantFlow(i32 sum, u64 param, u32 posScale, u32 shifts, i32 clampV)
{
	const i32 bias = (i32)(u32)param, negScale = (i32)(u32)(param >> 32);
	const i32 v = Max(Min((i32)((u32)sum + (u32)bias), clampV - 1), -clampV);
	const u32 shiftPos = shifts & 31, shiftNeg = (shifts >> 8) & 31;
	const u32 roundPos = 1u << ((shifts + 31) & 31), roundNeg = 1u << (((shifts >> 8) + 31) & 31);
	const i32 r = ((i32)(posScale * (u32)Max(v, 0) + roundPos) >> shiftPos) +
		((i32)((u32)Min(v, 0) * (u32)negScale + roundNeg) >> shiftNeg);
	return (u32)Max(Min(r, 127), -128) & 0xFF;
}

// XeFG's U-Net: float(sum) * scale + bias as a multiply and an add (never fused), truncated, [lo, 127]
// (src/shaders/PortUNetConv.hlsl Requant)
DEVICE u32 RequantUNet(i32 sum, u64 param, i32 lo)
{
#ifdef EMU
	volatile float product = (float)sum * AsFloat((u32)param);
	const float f = product + AsFloat((u32)(param >> 32));
#else
	// Built with -ffp-contract=off: a mul.rn and an add.rn, which ptxas doesn't fuse
	const float f = (float)sum * AsFloat((u32)param) + AsFloat((u32)(param >> 32));
#endif
	// Out of range floats are clamped the way the GPU's conversion does it
	const i32 r = f >= 2147483648.0f ? 2147483647 : f <= -2147483648.0f ? (i32)0x80000000 : f != f ? 0 : (i32)f;
	return (u32)Max(Min(r, 127), lo) & 0xFF;
}

// CIN, COUT: channels; STRIDE 1 or 2; POOL: 2x2 max of the sums; RQ 0: flow requant, 1: U-Net's.
// ND: blocks of output channels a unit makes (COUT 16: its one half block); XT: B tiles of a unit.
// Arguments: in, wt, par, out: addresses. size: outW | outH << 32 (pixels stored). pitch: inWP | outWP << 32.
// units: unitsX | unitsY << 32. q0: posScale | shifts << 32 (flow), lo (U-Net, as int). q1: clampV | PL << 32.
template <int CIN, int COUT, int STRIDE, int POOL, int RQ, int ND, int XT>
DEVICE void Conv(RPtr in, RPtr wt, RPtr par, WPtr out, u64 size, u64 pitch, u64 units, u64 q0, u64 q1)
{
	enum
	{
		OCB = COUT == 16 ? 16 : 32,           // output channels of a block
		TPB = OCB / OCT,                      // A tiles of a block
		OB = OCB / 8,                         // bytes a lane stores per pixel and block
		NT = ND * TPB,                        // A tiles of a unit
		ROWS = POOL ? 2 : 1,
		NB = XT * ROWS,                       // B tiles of a unit
		SPR = (3 * CIN + KB - 1) / KB,        // K steps of a kernel row
		KS = 3 * SPR,
		STEP_BYTES = TPB * 32 * AFRAG_BYTES,  // a block's weights of one K step
		BLOCKS = COUT / OCB,
	};

	const u32 lane = Lane(), g = lane >> 2, t = lane & 3;
	const u32 outW = (u32)size, outH = (u32)(size >> 32), inWP = (u32)pitch, outWP = (u32)(pitch >> 32);
	const u32 unitsX = (u32)units, unitsY = (u32)(units >> 32), pl = (u32)(q1 >> 32);
	const u32 block0 = BlockY() * ND;

	// The unit's blocks; where ND doesn't divide them, the last group makes its last block again and doesn't store it
	u32 block[ND];
#pragma unroll
	for (int d = 0; d < ND; d++)
		block[d] = block0 + d < BLOCKS ? block0 + d : BLOCKS - 1;

	// The lane's requant parameters: storage channels OB * g .. + OB - 1 of each block
	u64 param[ND][4];
#pragma unroll
	for (int d = 0; d < ND; d++)
#pragma unroll
		for (int k = 0; k < OB; k++)
			param[d][k] = Ld64(par + (block[d] * OCB + OB * g + k) * 8);

	for (u32 p = 0; p < pl; p++)
	{
		const u32 unit = (BlockX() * WarpsPerBlock() + Warp()) * pl + p;
		// The same for all of a warp's lanes: the multiplies below run with every lane or none
		if (unit >= unitsX * unitsY)
			break;
		const u32 ux = unit % unitsX, uy = unit / unitsX;
		// Conv column of the lane's pixel column in B tile 0, and the unit's first conv row
		const u32 x0 = ux * 8 * XT + g, y0 = uy * ROWS;

		CFrag acc[NB][NT];
#pragma unroll
		for (int b = 0; b < NB; b++)
#pragma unroll
			for (int n = 0; n < NT; n++)
#pragma unroll
				for (int i = 0; i < (int)(sizeof(CFrag) / 4); i++)
					acc[b][n].c[i] = 0;

		// B tile b = r * XT + x: conv row y0 + r, columns x0 + 8 * x; its K bytes of kernel row 0 start at the
		// halo'd input pixel (STRIDE * column, STRIDE * row), a lane's at KB / 4 * t in each step
		RPtr pb[NB];
#pragma unroll
		for (int b = 0; b < NB; b++)
			pb[b] = in + ((u64)(STRIDE * (y0 + b / XT)) * inWP + STRIDE * (x0 + 8 * (b % XT))) * CIN + (KB / 4) * t;
		// A tile n = block d * TPB + tile of the block: a contiguous stream of K steps per block
		RPtr pa[NT];
#pragma unroll
		for (int n = 0; n < NT; n++)
			pa[n] = wt + (u64)block[n / TPB] * KS * STEP_BYTES + (n % TPB) * 32 * AFRAG_BYTES;
		const u64 rowJump = (u64)inWP * CIN - (u64)SPR * KB;

		// One step ahead: the next step's loads go out before this step's multiplies, between two sets of
		// registers in turn (copying a set to the other costs a move per register and step)
		u32 inRow = 0;
		const auto loadNext = [&](AFrag* an, BFrag* bn)
			{
				const u64 advance = ++inRow == SPR ? KB + rowJump : KB;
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
		for (u32 s = 0; s + 2 < KS; s += 2)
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

		// Epilogue: the lane's pixel columns 2t and 2t + 1 of each B tile (POOL: their one pooled pixel)
#pragma unroll
		for (int x = 0; x < XT; x++)
#pragma unroll
			for (int i = 0; i < (POOL ? 1 : 2); i++)
			{
				const u32 px = POOL ? ux * 4 * XT + 4 * x + t : ux * 8 * XT + 8 * x + 2 * t + i;
				const bool inside = px < outW && uy < outH;
#pragma unroll
				for (int d = 0; d < ND; d++)
				{
					u32 bytes = 0;
#pragma unroll
					for (int k = 0; k < OB; k++)
					{
						i32 sum = SUM(&acc[x][d * TPB], k, i);
						if (POOL)
							sum = Max(Max(sum, SUM(&acc[x][d * TPB], k, 1)),
								Max(SUM(&acc[XT + x][d * TPB], k, 0), SUM(&acc[XT + x][d * TPB], k, 1)));
						bytes |= (RQ ? RequantUNet(sum, param[d][k], (i32)(u32)q0) :
							RequantFlow(sum, param[d][k], (u32)q0, (u32)(q0 >> 32), (i32)(u32)q1)) << (8 * k);
					}
					const WPtr at = out + ((u64)(uy + 1) * outWP + px + 1) * COUT + block[d] * OCB + OB * g;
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

#ifdef CONV_ONE
// build_cuda.py: one kernel a module, -DCONV_ONE="name, CIN, COUT, STRIDE, POOL, RQ, ND, XT"
#define VARIANT(name, CIN, COUT, STRIDE, POOL, RQ, ND, XT) \
	KERNEL name(RPtr in, RPtr wt, RPtr par, WPtr out, u64 size, u64 pitch, u64 units, u64 q0, u64 q1) \
	{ Conv<CIN, COUT, STRIDE, POOL, RQ, ND, XT>(in, wt, par, out, size, pitch, units, q0, q1); }
#define VARIANT_(...) VARIANT(__VA_ARGS__)
VARIANT_(CONV_ONE)
#else

#ifndef CONV_UTIL_ONLY
#define VARIANT(name, CIN, COUT, STRIDE, POOL, RQ, ND, XT) \
	KERNEL name(RPtr in, RPtr wt, RPtr par, WPtr out, u64 size, u64 pitch, u64 units, u64 q0, u64 q1) \
	{ Conv<CIN, COUT, STRIDE, POOL, RQ, ND, XT>(in, wt, par, out, size, pitch, units, q0, q1); }
#include "PortCudaVariants.inc"
#undef VARIANT
#endif

// ---- The kernels around the convs. A thread makes 4 bytes unless said otherwise; grids are x over a row's or a
// buffer's threads in blocks of any size, y the rows where there are any ----

DEVICE u32 Thread() { return BlockX() * (WarpsPerBlock() * 32) + Warp() * 32 + Lane(); }
DEVICE i32 SByte(u32 v, u32 k) { return (i32)(v << (24 - 8 * k)) >> 24; }

// Where channel ch of a C-channel tensor is stored within its pixel, and the channel stored at a position
// (PortCudaLayout.h StoragePos)
DEVICE u32 StoragePos(u32 c, u32 ch)
{
	if (c == 16)
		return 2 * (ch % 8) + ch / 8;
	if (c % 32)
		return ch;
	const u32 r = ch % 32;
	return ch - r + 4 * (r % 8) + r / 8;
}
DEVICE u32 ChannelAt(u32 c, u32 pos)
{
	if (c == 16)
		return (pos >> 1) + 8 * (pos & 1);
	if (c % 32)
		return pos;
	const u32 r = pos % 32;
	return pos - r + (r >> 2) + 8 * (r & 3);
}

// The U-Net's up layers' input: out(X, Y) = clamp(skip + (9 near + far + 3 (near-x far-y + far-x near-y)) / 16, 0, 127)
// per signed byte, C division, near = X / 2, far = near - 1 for even X, + 1 for odd; low-res pixels outside are 0
// (PortUNetUp.hlsl). low and out are PM tensors of c channels in the same order. mode 0: so is skip. mode 1 (the last
// up layer, c 16): skip is the copy of XeFG's input texture the first conv reads, channels in order and
// 0x80808080 added to every dword, which comes off again here.
//
// A thread makes the same dword of the four output pixels over one low-res pixel, which share its neighbourhood, two
// bytes at a time: the even and the odd bytes of a dword in the 16-bit halves of a register, every byte + 128 so
// that nothing is negative and no half carries into the other. Grid: x over a low-res row's dwords, y its rows.
// size: outW | outH << 32; pitch: lowWP | outWP << 32; geometry: c | mode << 32
DEVICE u32 EvenBytes(u32 v) { return v & 0x00FF00FFu; }
DEVICE u32 OddBytes(u32 v) { return (v >> 8) & 0x00FF00FFu; }

// The four outputs' sums + 2048 of one half: 9 near + far + 3 (the two between), h the 3x3 low-res neighbourhood
DEVICE void UpSums(const u32 h[3][3], u32 sums[4])
{
	const u32 near9 = (h[1][1] << 3) + h[1][1];
	const u32 top = near9 + (h[0][1] << 1) + h[0][1], bottom = near9 + (h[2][1] << 1) + h[2][1];
	const u32 left = (h[1][0] << 1) + h[1][0], right = (h[1][2] << 1) + h[1][2];
	sums[0] = top + left + h[0][0];
	sums[1] = top + right + h[0][2];
	sums[2] = bottom + left + h[2][0];
	sums[3] = bottom + right + h[2][2];
}

// Two output bytes from their sums + 2048 (12 bits a half) and the skip's two bytes + 128
DEVICE u32 UpBytes(u32 sum, u32 skip)
{
	// / 16 towards zero: 15 more for a negative sum, which is one whose bit 11 is clear under the 2048. The quotient
	// keeps 128 of it
	const u32 negative = (~sum >> 11) & 0x00010001u;
	const u32 quotient = ((sum + (negative << 4) - negative) >> 4) & 0x00FF00FFu;
	// Both are 128 too high: 256 + the value, whose bit 8 says it isn't negative
	const u32 biased = quotient + skip;
	const u32 positive = (biased >> 8) & 0x00010001u, value = biased & 0x00FF00FFu, over = (value >> 7) & 0x00010001u;
	return (value | ((over << 7) - over)) & 0x007F007Fu & ((positive << 8) - positive);
}

KERNEL up(RPtr low, RPtr skip, WPtr out, u64 size, u64 pitch, u64 geometry, u64 skipWP)
{
	const u32 outW = (u32)size, outH = (u32)(size >> 32), lowWP = (u32)pitch, outWP = (u32)(pitch >> 32);
	const u32 c = (u32)geometry, mode = (u32)(geometry >> 32);
	const u32 words = c / 4;
	const u32 index = Thread();
	// Low-res pixel (n, m), which is at (n + 1, m + 1) with the halo; the halo is 0 like pixels outside
	const u32 w = index % words, n = index / words, m = BlockY();
	if (2 * n >= outW || 2 * m >= outH)
		return;

	u32 even[3][3], odd[3][3];
#pragma unroll
	for (u32 dy = 0; dy < 3; dy++)
#pragma unroll
		for (u32 dx = 0; dx < 3; dx++)
		{
			const u32 v = Ld32(low + ((u64)(m + dy) * lowWP + n + dx) * c + w * 4) ^ 0x80808080u;
			even[dy][dx] = EvenBytes(v);
			odd[dy][dx] = OddBytes(v);
		}
	u32 evenSums[4], oddSums[4];
	UpSums(even, evenSums);
	UpSums(odd, oddSums);

#pragma unroll
	for (u32 q = 0; q < 4; q++)
	{
		const u32 x = 2 * n + (q & 1), y = 2 * m + (q >> 1);
		if (x >= outW || y >= outH)
			continue;
		const RPtr skipPixel = skip + ((u64)(y + 1) * (u32)skipWP + x + 1) * c;
		u32 sk;
		if (mode)
		{
			// Stored bytes 4w .. 4w + 3 are channels 2w, 2w + 8, 2w + 1, 2w + 9: two bytes of the texture's dword w / 2
			// and two of the dword two further
			const u32 a = Ld32(skipPixel + (w / 2) * 4) - 0x80808080u;
			const u32 b = Ld32(skipPixel + (w / 2) * 4 + 8) - 0x80808080u;
			const u32 shift = (w & 1) * 16;
			sk = ((a >> shift) & 0xFF) | ((b >> shift) & 0xFF) << 8 | ((a >> (shift + 8)) & 0xFF) << 16 |
				((b >> (shift + 8)) & 0xFF) << 24;
		}
		else
			sk = Ld32(skipPixel + w * 4);
		sk ^= 0x80808080u;
		St32(out + ((u64)(y + 1) * outWP + x + 1) * c + w * 4,
			UpBytes(evenSums[q], EvenBytes(sk)) | UpBytes(oddSums[q], OddBytes(sk)) << 8);
	}
}

// One of the port's tensors, [c / 16][rows][WP][16] bytes with channels in order (PortConv.hlsl), into a PM tensor of
// its first c channels, in order too. size: w | h << 32; pitch: srcWP | dstWP << 32; geometry: srcRows | c << 32
KERNEL to_pm(RPtr src, WPtr dst, u64 size, u64 pitch, u64 geometry)
{
	const u32 w = (u32)size, h = (u32)(size >> 32), srcWP = (u32)pitch, dstWP = (u32)(pitch >> 32);
	const u32 srcRows = (u32)geometry, c = (u32)(geometry >> 32);
	const u32 words = c / 4;
	const u32 index = Thread();
	const u32 word = index % words, x = index / words, y = BlockY();
	if (x >= w || y >= h)
		return;
	const u32 v = Ld32(src + (((u64)(word / 4) * srcRows + y + 1) * srcWP + x + 1) * 16 + (word % 4) * 4);
	St32(dst + ((u64)(y + 1) * dstWP + x + 1) * c + word * 4, v);
}

// A PM tensor a conv wrote (c a multiple of 32, channels in storage order) into one of the port's tensors with
// channels in order. size: w | h << 32; pitch: srcWP | dstWP << 32; geometry: dstRows | c << 32
KERNEL from_pm(RPtr src, WPtr dst, u64 size, u64 pitch, u64 geometry)
{
	const u32 w = (u32)size, h = (u32)(size >> 32), srcWP = (u32)pitch, dstWP = (u32)(pitch >> 32);
	const u32 dstRows = (u32)geometry, c = (u32)(geometry >> 32);
	const u32 words = c / 4;
	const u32 index = Thread();
	const u32 word = index % words, x = index / words, y = BlockY();
	if (x >= w || y >= h)
		return;
	// Channels 4 * word .. + 3 are byte (their offset in the block of 32) / 8 of four neighbouring stored dwords
	const u32 first = word * 4, inBlock = first % 32;
	const v4u32 stored = Ld128(src + ((u64)(y + 1) * srcWP + x + 1) * c + (first - inBlock) + 4 * (inBlock % 8));
	const u32 shift = 8 * (inBlock / 8);
	const u32 v = ((stored[0] >> shift) & 0xFF) | ((stored[1] >> shift) & 0xFF) << 8 | ((stored[2] >> shift) & 0xFF) << 16 |
		((stored[3] >> shift) & 0xFF) << 24;
	St32(dst + (((u64)(word / 4) * dstRows + y + 1) * dstWP + x + 1) * 16 + (word % 4) * 4, v);
}

// A conv's weights from the port's tiles, 256 bytes [oc / 16][tap][ic / 16] of 16 output channels x 16 input channels
// (PortCoarse.hlsl KIND 11 and 16), into the fragments the conv kernels load, see the top and PortCudaLayout.h
// RepackWeights, which is the same on the CPU. geometry: cin | cout << 32; order: 1 if the input tensor's channels are
// in storage order (a conv's or up's output), 0 if in order (a tensor from elsewhere)
KERNEL repack_w(RPtr src, WPtr dst, u64 geometry, u64 order)
{
	const u32 cin = (u32)geometry, cout = (u32)(geometry >> 32);
	const u32 ocb = cout == 16 ? 16 : 32, tpb = ocb / OCT, spr = (3 * cin + KB - 1) / KB, ks = 3 * spr;
	const u32 stepBytes = tpb * 32 * AFRAG_BYTES;
	const u32 at = Thread() * 4;
	if (at >= (cout / ocb) * ks * stepBytes)
		return;
	const u32 block = at / (ks * stepBytes), s = at / stepBytes % ks, tile = at % stepBytes / (32 * AFRAG_BYTES);
	const u32 lane = at % (32 * AFRAG_BYTES) / AFRAG_BYTES;
	u32 word = 0;
#pragma unroll
	for (u32 i = 0; i < 4; i++)
	{
		const u32 byte = at % AFRAG_BYTES + i;
#if SM >= 80
		// Register byte -> row and K row of A, K row -> the step's memory byte (B's lanes load 8 bytes a register pair)
		const u32 row = (lane >> 2) + ((byte >> 2) & 1) * 8, k = 4 * (lane & 3) + (byte & 3) + (byte >= 8 ? 16 : 0);
		const u32 m = 8 * (k % 16 / 4) + (k & 3) + (k >= 16 ? 4 : 0);
#else
		const u32 row = lane >> 2, m = 4 * (lane & 3) + byte;
#endif
		const u32 offset = s % spr * KB + m;
		if (offset < 3 * cin)
		{
			const u32 dy = s / spr, dx = offset / cin, position = offset % cin;
			const u32 ic = order ? ChannelAt(cin, position) : position, oc = block * ocb + tile * OCT + row;
			word |= Ld8(src + (((u64)(oc / 16) * 9 + dy * 3 + dx) * (cin / 16) + ic / 16) * 256 + (oc % 16) * 16 + ic % 16)
				<< (8 * i);
		}
	}
	St32(dst + at, word);
}

// A conv's requantization numbers into storage order, a thread an output channel. mode 0: the flow nets' pairs of
// (bias, negative scale) per channel. mode 1: the U-Net's cout scales followed by its cout biases, into
// (scale, bias) pairs. geometry: cout | mode << 32
KERNEL repack_p(RPtr src, WPtr dst, u64 geometry)
{
	const u32 cout = (u32)geometry, mode = (u32)(geometry >> 32);
	const u32 oc = Thread();
	if (oc >= cout)
		return;
	const WPtr at = dst + (u64)StoragePos(cout, oc) * 8;
	St32(at, Ld32(src + (mode ? oc * 4 : oc * 8)));
	St32(at + 4, Ld32(src + (mode ? (cout + oc) * 4 : oc * 8 + 4)));
}

// The self-test, one warp each. selftest_fill writes every lane's fragments, selftest reads them back, multiplies
// once and stores the accumulators and what it was built for: with PortCudaLayout.h SelfTestExpected that checks that
// kernels run, reach buffers by their addresses and that the multiply's registers are where the kernels expect them
DEVICE u32 TestWord(u32 lane, u32 i) { return (lane * 0x9E3779B9u + i * 0x85EBCA6Bu + 0x7F4A7C15u) * 0xC2B2AE35u; }
KERNEL selftest_fill(WPtr data)
{
	const u32 lane = Lane();
#pragma unroll
	for (u32 i = 0; i < 16; i++)
		St32(data + (lane * 16 + i) * 4, TestWord(lane, i));
}
KERNEL selftest(RPtr data, WPtr out)
{
	const u32 lane = Lane();
	const RPtr mine = data + lane * 64;
	AFrag a = LoadA(mine - lane * AFRAG_BYTES, lane);
	BFrag b = LoadB(mine + 16);
	CFrag c;
#pragma unroll
	for (u32 i = 0; i < sizeof(CFrag) / 4; i++)
		c.c[i] = (i32)Ld32(mine + 32 + i * 4);
	Mma(c, a, b);
#pragma unroll
	for (u32 i = 0; i < 4; i++)
		St32(out + (lane * 4 + i) * 4, i < sizeof(CFrag) / 4 ? (u32)c.c[i] : 0);
	if (lane == 0)
	{
		St32(out + 128 * 4, 0xC0DA0000u | SM);
		St32(out + 129 * 4, KB);
	}
}
#endif
