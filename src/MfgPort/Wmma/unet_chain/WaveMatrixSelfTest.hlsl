// One 16x16x16 int8 multiply-accumulate on AMD's wave matrix intrinsics, loaded and stored the way the dll's kernels
// do (PortConv.hlsl): checks that the driver's register layout is the one they assume. RDNA3 builds the RDNA3 layout's
// kernels (AmdRdna3.hlsli): 16 K bytes per lane, accumulator rows 2 * r + lane / 16, merged into the RDNA4 lanes'
// channels with Channels8.
//
// In: A (16 rows x 16 k, row major bytes), B (16 columns x 16 k, 16 bytes per column), C (16 x 16 int32, row major).
// Out: A * B + C, 16 x 16 int32, row major.
#define RS "SRV(t0), UAV(u0), UAV(u0, space=2147420894)"

ByteAddressBuffer In : register(t0);
RWByteAddressBuffer Out : register(u0);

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
#endif

[RootSignature(RS)]
[numthreads(32, 1, 1)]
[WaveSize(32)]
void main(uint lane : SV_GroupIndex)
{
#if RDNA3
	const uint lo = (lane % 16) * 16;
	uint c[8];
	[unroll] for (uint r = 0; r < 8; r++)
		c[r] = In.Load(512 + (TileChannel(r) * 16 + lane % 16) * 4);

	MatMulAccI8(In.Load4(lo), In.Load4(256 + lo), c);

	int sums[8];
	Channels8(c, sums);
	[unroll] for (uint r2 = 0; r2 < 8; r2++)
		Out.Store((((lane / 16) * 8 + r2) * 16 + lane % 16) * 4, sums[r2]);
#else
	const uint lo = (lane % 16) * 16 + (lane / 16) * 8;
	uint c[8];
	[unroll] for (uint r = 0; r < 8; r++)
		c[r] = In.Load(512 + (((lane / 16) * 8 + r) * 16 + lane % 16) * 4);

	MatMulAccI8(In.Load2(lo), In.Load2(256 + lo), c);

	[unroll] for (uint r2 = 0; r2 < 8; r2++)
		Out.Store((((lane / 16) * 8 + r2) * 16 + lane % 16) * 4, c[r2]);
#endif
}
