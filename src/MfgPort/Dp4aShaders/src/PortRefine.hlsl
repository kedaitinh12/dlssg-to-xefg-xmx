// The network port's refinement flow net ends (the 3x3 convs between are PortConv.hlsl, the weight repacking
// PortCoarse.hlsl). XeFG's own resources are read and written through its descriptors, the port's buffers through root
// views. Constants: words 0-11 are XeFG's root constants of the dispatch the kernel stands in for (c0, c1, c2), the
// rest the port's.
// KIND 0 / 1: XeFG's 16432, stride-2 3x3 conv of (warped features, 1/4 flow as int8, t) -> 32 channels, free layout
//         out, on dot4 (0) or wave matrices (1, LINALG 0: AMD intrinsics, 1: SM 6.10).
// KIND 3: XeFG's 5860, 1x1 head on (A + B) -> 16 channels, written as XeFG's 4-byte 2x pixel-shuffle cells.

cbuffer Constants : register(b0) { uint4 c0, c1, c2; uint k0, k1, k2, k3; };

#if KIND == 0 || KIND == 1

ByteAddressBuffer Flow : register(t0);     // XeFG's 1/4 flow, halfs
ByteAddressBuffer Features : register(t1); // XeFG's warped features
ByteAddressBuffer Wt : register(t2);       // [oc][10 taps][8 bytes], tap 9 zero
ByteAddressBuffer Params : register(t3);   // int2 (bias, negative scale) per oc
RWByteAddressBuffer Out : register(u0);

#define RS "RootConstants(num32BitConstants=16, b0), DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), SRV(t2), " \
	"SRV(t3), UAV(u0)"

int RequantPosNeg(int v, int negScale, int clampV, uint posScale, uint shifts)
{
	v = clamp(v, -clampV, clampV - 1);
	uint shiftPos = shifts & 31, shiftNeg = (shifts >> 8) & 31;
	int roundPos = int(1u << ((shifts + 31) & 31)), roundNeg = int(1u << (((shifts >> 8) + 31) & 31));
	int r = ((int(posScale) * max(v, 0) + roundPos) >> shiftPos) + ((min(v, 0) * negScale + roundNeg) >> shiftNeg);
	return clamp(r, -128, 127);
}

// XeFG: c0.x flow / feature row stride in pixels, c0.zw input size, c1.xy output size, c1.zw input offset, c2.x halfs
// per flow pixel, c2.y / c2.z requantization, c2.w t. Ours: k0 output buffer width WP, k1 (KIND 1) pixel tiles per
// row
uint Int8OfHalf(uint h) { return uint(clamp(int(f16tof32(h)), -128, 127)) & 0xFF; }

// The 8 input bytes of output pixel (x, y) at tap (dy * 3 + dx): warped features, 5 flow halfs as int8, t. Zero
// outside the input and for the padding tap 9
uint2 Input16432(uint x, uint y, uint tap)
{
	const int X = int(2 * x) - 1 + int(tap % 3) - int(c1.z), Y = int(2 * y) + int(tap / 3) - int(c1.w);
	uint2 v = 0;
	if (tap < 9 && X >= 0 && X < int(c0.z) && Y >= 1 && Y <= int(c0.w))
	{
		const uint p = c0.x * uint(Y) + uint(X);
		const uint3 h = Flow.Load3(2 * c2.x * p);
		const uint f = Features.Load(4 * p) & 0xFFFF;
		v.x = f | (Int8OfHalf(h.x) << 16) | (Int8OfHalf(h.x >> 16) << 24);
		v.y = Int8OfHalf(h.y) | (Int8OfHalf(h.y >> 16) << 8) | (Int8OfHalf(h.z) << 16) | ((c2.w & 0xFF) << 24);
	}
	return v;
}

#if KIND == 0

// One thread per output pixel and block of 16 channels: dispatch (ceil(OW * OH / 64), 2, 1)
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const uint OW = c1.x, OH = c1.y;
	if (id.x >= OW * OH)
		return;
	const uint x = id.x % OW, y = id.x / OW, cb = id.y;
	uint2 v[9];
	[unroll] for (uint tap = 0; tap < 9; tap++)
		v[tap] = Input16432(x, y, tap);
	uint4 o = 0;
	[unroll] for (uint k = 0; k < 16; k++)
	{
		const uint oc = cb * 16 + k;
		const int2 p = asint(Params.Load2(oc * 8));
		int s = p.x;
		[unroll] for (uint tap = 0; tap < 9; tap++)
		{
			const uint2 w = Wt.Load2((oc * 10 + tap) * 8);
			s = dot4add_i8packed(v[tap].x, w.x, s);
			s = dot4add_i8packed(v[tap].y, w.y, s);
		}
		o[k / 4] |= (uint(RequantPosNeg(s, p.y, 131072, c2.y, c2.z)) & 0xFF) << (8 * (k % 4));
	}
	Out.Store4(((cb * (OH + 2) + y + 1) * k0 + x + 1) * 16, o);
}

#else

// A wave makes 16 pixels of a row x 32 channels (two 16x16 tiles), K = 5 steps of taps (2k, 2k + 1) x 8 bytes, tap 9
// zero. Lane l builds B column l % 16 (its pixel), K half l / 16 = tap 2k + l / 16 from the inputs itself; A rows are
// the weights, 80 bytes per output channel.
// LINALG 2 (PortLinAlg.hlsli, 16x32x8 matrices): K = 3 steps of taps 4k .. 4k + 3, the lanes of a pixel store its
// taps 0 .. 11 (9 and up zero) as 96 contiguous bytes; an A row's last step runs 16 bytes into the next output
// channel's weights (after the last one: the buffer's padding), which meet the zero taps 10 and 11
#define WAVES 4
#if LINALG
#include "PortLinAlg.hlsli"
#define RS1 RS
// Per wave: the B tiles (LINALG 1: 5 of 64 words, 2: 16 pixels x 24 words), then over them the two accumulator tiles
// (512 words)
groupshared uint LDS[WAVES * 512 + LA_PAD];
#else
#define RS1 RS ", UAV(u0, space=2147420894)"
#if RDNA3
#include "AmdRdna3.hlsli"
#else
RWByteAddressBuffer AmdExtD3DShaderIntrinsicsUAV : register(u0, space2147420894);

uint AmdMagic(uint opcode, uint phase, uint data, uint arg0, uint arg1)
{
	uint code = (0x5u << 28) | ((data & 0xFFFF) << 8) | ((phase & 0x3) << 24) | (opcode & 0xFF);
	uint ret;
	AmdExtD3DShaderIntrinsicsUAV.InterlockedCompareExchange(code, arg0, arg1, ret);
	return ret;
}

uint MatrixIO(uint channel, uint reg, uint type) { return channel | (reg << 4) | (type << 8); }

// C += A * B, 16x16x16 int8 -> int32. Lane l: A row l % 16, K (l / 16) * 8 .. + 7; B column l % 16, same K; C column
// l % 16, rows (l / 16) * 8 + r in c[r]
void MatMulAccI8(uint2 a, uint2 b, inout uint c[8])
{
	const uint MulAcc = 0x28, RegA = 1, RegB = 2, RegC = 3, OpI32I8 = 0xC;
	AmdMagic(MulAcc, 0, MatrixIO(0, 0, RegA), a.x, a.y);
	AmdMagic(MulAcc, 0, MatrixIO(1, 0, RegA), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 1, RegA), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(1, 1, RegA), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 0, RegB), b.x, b.y);
	AmdMagic(MulAcc, 0, MatrixIO(1, 0, RegB), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 1, RegB), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(1, 1, RegB), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 0, RegC), c[0], c[1]);
	AmdMagic(MulAcc, 0, MatrixIO(1, 0, RegC), c[2], c[3]);
	AmdMagic(MulAcc, 0, MatrixIO(0, 1, RegC), c[4], c[5]);
	AmdMagic(MulAcc, 0, MatrixIO(1, 1, RegC), c[6], c[7]);
	AmdMagic(MulAcc, 1, OpI32I8, 0, 0);
	[unroll] for (uint r = 0; r < 8; r++)
		c[r] = AmdMagic(MulAcc, 2, MatrixIO(r % 4, r / 4, 0), 0, 0);
}
struct Acc { uint v[8]; };
#endif
#endif

// Dispatch ceil(k1 * OH / WAVES) groups
[RootSignature(RS1)]
[numthreads(32 * WAVES, 1, 1)]
[WaveSize(32)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
	const uint OW = c1.x, OH = c1.y;
	const uint wave = tid / 32, lane = tid % 32;
	const uint unitAll = gid.x * WAVES + wave, unit = min(unitAll, k1 * OH - 1);
	const uint tx = unit % k1, y = unit / k1;
	const uint x = tx * 16 + lane % 16, half = lane / 16;

#if RDNA3
	// All 16 K bytes (taps 2k, 2k + 1) of the lane's pixel
	uint4 b[5];
	[unroll] for (uint k = 0; k < 5; k++)
		b[k] = uint4(Input16432(x, y, 2 * k), Input16432(x, y, 2 * k + 1));
#else
	uint2 b[5];
	[unroll] for (uint k = 0; k < 5; k++)
		b[k] = Input16432(x, y, 2 * k + half);
#endif

#if LINALG
	const uint base = wave * 512;
#if LINALG == 2
	[unroll] for (uint k = 0; k < 6; k++)
	{
		const uint at = base + (lane % 16) * 24 + (2 * k + half) * 2;
		LDS[at] = k < 5 ? b[min(k, 4)].x : 0, LDS[at + 1] = k < 5 ? b[min(k, 4)].y : 0;
	}
	GroupMemoryBarrierWithGroupSync();
	MatC c[2][2];
	[unroll] for (uint n = 0; n < 2; n++)
		[unroll] for (uint p = 0; p < 2; p++)
		{
			c[n][p] = LA_ZERO();
			[unroll] for (uint k = 0; k < 3; k++)
				LA_MMA(c[n][p], LA_LOAD_A(Wt, (n * 160 + 4 * k) * 8, 80), LA_LOAD_B(LDS, (base + p * 192 + k * 8) * 4, 96));
		}
	GroupMemoryBarrierWithGroupSync();
	[unroll] for (uint n = 0; n < 2; n++)
		[unroll] for (uint p = 0; p < 2; p++)
			LA_STORE(c[n][p], LDS, base + n * 256 + p * 128);
#else
	[unroll] for (uint k = 0; k < 5; k++)
		LDS[base + k * 64 + (lane % 16) * 4 + half * 2] = b[k].x, LDS[base + k * 64 + (lane % 16) * 4 + half * 2 + 1] = b[k].y;
	GroupMemoryBarrierWithGroupSync();
	MatC c[2];
	[unroll] for (uint n = 0; n < 2; n++)
	{
		c[n] = LA_ZERO();
		[unroll] for (uint k = 0; k < 5; k++)
			LA_MMA(c[n], LA_LOAD_A(Wt, (n * 160 + 2 * k) * 8, 80), LA_LOAD_B(LDS, (base + k * 64) * 4, 16));
	}
	GroupMemoryBarrierWithGroupSync();
	[unroll] for (uint n = 0; n < 2; n++)
		LA_STORE(c[n], LDS, base + n * 256);
#endif
	GroupMemoryBarrierWithGroupSync();
#else
	Acc c[2];
	[unroll] for (uint n = 0; n < 2; n++)
	{
		[unroll] for (uint r = 0; r < 8; r++)
			c[n].v[r] = 0;
		[unroll] for (uint k = 0; k < 5; k++)
#if RDNA3
			MatMulAccI8(Wt.Load4(((n * 16 + lane % 16) * 10 + 2 * k) * 8), b[k], c[n].v);
#else
			MatMulAccI8(Wt.Load2(((n * 16 + lane % 16) * 10 + 2 * k + half) * 8), b[k], c[n].v);
#endif
	}
#endif

	// Epilogue: pixel l % 16, channels (l / 16) * 8 .. + 7 of each tile; every lane stores (see PortConv.hlsl), the
	// ones outside the image to the scratch bytes after the tensor
	[unroll] for (uint n = 0; n < 2; n++)
	{
		uint o[2] = { 0, 0 };
#if RDNA3
		int sums[8];
		Channels8(c[n].v, sums);
#endif
		[unroll] for (uint r = 0; r < 8; r++)
		{
			const uint oc = n * 16 + half * 8 + r;
#if LINALG
			const int s = int(LDS[base + n * 256 + (lane % 16) * 16 + half * 8 + r]);
#elif RDNA3
			const int s = sums[r];
#else
			const int s = int(c[n].v[r]);
#endif
			const int2 p = asint(Params.Load2(oc * 8));
			o[r / 4] |= (uint(RequantPosNeg(s + p.x, p.y, 131072, c2.y, c2.z)) & 0xFF) << (8 * (r % 4));
		}
		const bool inside = unitAll < k1 * OH && x < OW;
		Out.Store2(inside ? ((n * (OH + 2) + y + 1) * k0 + x + 1) * 16 + half * 8 : 2 * (OH + 2) * k0 * 16 + lane * 8,
			uint2(o[0], o[1]));
	}
}

#endif

#elif KIND == 3

RWByteAddressBuffer A : register(u1);  // last 20832's output, free layout
RWByteAddressBuffer B : register(u2);  // 20336's output, free layout
StructuredBuffer<uint> Wt : register(t2);    // XeFG's weights
StructuredBuffer<uint4> Bias : register(t3); // XeFG's bias
RWByteAddressBuffer Out : register(u0);      // XeFG's flow buffer

#define RS "RootConstants(num32BitConstants=16, b0), UAV(u1), UAV(u2), DescriptorTable(SRV(t2)), " \
	"DescriptorTable(SRV(t3)), DescriptorTable(UAV(u0))"

// XeFG: c0.z cell grid width, c1.y output rows (threads y with 2y < c1.y - 1), c1.w scale, c2.x shift; its threads
// cover its dispatch, 8 x 8 per group (c0.x can be wider than that and the image: the cells of the threads right of
// the grid would land in the next row). Ours: k0 / k1 A / B buffer widths, k2 their height, k3 XeFG's thread grid
// width | height << 16. One thread per input pixel and output cell s: outputs s, 4 + s, 8 + s, 12 + s
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const uint gx = k3 & 0xFFFF, rows = min(c1.y / 2, k3 >> 16);
	const uint s = id.x % 4, pixel = id.x / 4, x = pixel % gx, y = pixel / gx;
	if (y >= rows)
		return;
	int4 acc;
	[unroll] for (uint q = 0; q < 4; q++)
		acc[q] = asint(Bias[q][s]);
	[unroll] for (uint cb = 0; cb < 4; cb++)
	{
		const uint4 a = A.Load4(((cb * (k2 + 2) + y + 1) * k0 + x + 1) * 16);
		const uint4 b = B.Load4(((cb * (k2 + 2) + y + 1) * k1 + x + 1) * 16);
		[unroll] for (uint d = 0; d < 4; d++)
			[unroll] for (uint q = 0; q < 4; q++)
			{
				const uint w = Wt[(cb * 4 + d) * 20 + q * 4 + s];
				acc[q] = dot4add_i8packed(b[d], w, dot4add_i8packed(a[d], w, acc[q]));
			}
	}
	uint r = 0;
	[unroll] for (uint q = 0; q < 4; q++)
	{
		const int v = clamp(acc[q], -131072, 131071);
		r |= (uint(clamp((v * int(c1.w) + int(1u << ((c2.x + 31) & 31))) >> (c2.x & 31), -128, 127)) & 0xFF) << (8 * q);
	}
	Out.Store(((2 * y + s / 2) * c0.z + 2 * x + s % 2) * 4, r);
}

#endif
