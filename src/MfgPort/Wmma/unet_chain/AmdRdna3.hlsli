// AMD's int8 16x16x16 wave matrix multiply-accumulate on the RDNA3 (GFX11) wave32 register layout, for the kernels built
// with RDNA3 (the RDNA4 layout is the one each kernel declares itself).
//
// Operands: lane l holds row (A) or column (B) l % 16 with all 16 K bytes, in the dwords of channels (0,0) and (1,0);
// the other channels are ignored. The hardware reads row R of A from lane R (R even) or lane R + 16 (R odd), and B
// column j from lanes j (even rows) and j + 16 (odd rows), so both halves of the wave carry the same data.
// Accumulator: lane l, dword r is row 2 * r + l / 16, column l % 16, in and out in the same dwords.
//
// EMULATE_RDNA3 goes through groupshared memory from exactly those lanes instead, without waves of 32, for the check on WARP.
#ifndef AMD_RDNA3_HLSLI
#define AMD_RDNA3_HLSLI

RWByteAddressBuffer AmdExtD3DShaderIntrinsicsUAV : register(u0, space2147420894);

uint AmdMagic(uint opcode, uint phase, uint data, uint arg0, uint arg1)
{
	uint code = (0x5u << 28) | ((data & 0xFFFF) << 8) | ((phase & 0x3) << 24) | (opcode & 0xFF);
	uint ret;
	AmdExtD3DShaderIntrinsicsUAV.InterlockedCompareExchange(code, arg0, arg1, ret);
	return ret;
}

uint MatrixIO(uint channel, uint reg, uint type) { return channel | (reg << 4) | (type << 8); }

// C += A * B; a and b are the 16 K bytes of the lane's row / column
#if EMULATE_RDNA3
groupshared uint EMU[WAVES * 32 * 4];
static uint emuTid;
#define RDNA3_LANE (emuTid % 32)

void MatMulAccI8(uint4 a, uint4 b, inout uint c[8])
{
	const uint wave0 = emuTid / 32 * 32, half = RDNA3_LANE / 16;
	[unroll] for (uint i = 0; i < 4; i++)
		EMU[emuTid * 4 + i] = a[i];
	GroupMemoryBarrierWithGroupSync();
	[unroll] for (uint r = 0; r < 8; r++)
	{
		const uint source = (wave0 + 2 * r + half * 17) * 4;
		int sum = int(c[r]);
		sum = dot4add_i8packed(EMU[source], b.x, sum);
		sum = dot4add_i8packed(EMU[source + 1], b.y, sum);
		sum = dot4add_i8packed(EMU[source + 2], b.z, sum);
		sum = dot4add_i8packed(EMU[source + 3], b.w, sum);
		c[r] = uint(sum);
	}
	GroupMemoryBarrierWithGroupSync();
}
#else
#define RDNA3_LANE WaveGetLaneIndex()

void MatMulAccI8(uint4 a, uint4 b, inout uint c[8])
{
	const uint MulAcc = 0x28, RegA = 1, RegB = 2, RegC = 3, OpI32I8 = 0xC;
	AmdMagic(MulAcc, 0, MatrixIO(0, 0, RegA), a.x, a.y);
	AmdMagic(MulAcc, 0, MatrixIO(1, 0, RegA), a.z, a.w);
	AmdMagic(MulAcc, 0, MatrixIO(0, 1, RegA), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(1, 1, RegA), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 0, RegB), b.x, b.y);
	AmdMagic(MulAcc, 0, MatrixIO(1, 0, RegB), b.z, b.w);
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

struct Acc { uint v[8]; };

// Index in a column-major tile (16 channels per pixel) of accumulator dword r of the lane: row 2 * r + lane / 16
uint TileChannel(uint r) { return 2 * r + RDNA3_LANE / 16; }

// The sums of output channels (lane / 16) * 8 .. + 7 of pixel lane % 16 (the RDNA4 layout's lane contents) from the
// accumulator: each lane keeps its own rows and gets the others from lane ^ 16
void Channels8(uint c[8], out int s[8])
{
	const uint lane = RDNA3_LANE, half = lane / 16;
#if EMULATE_RDNA3
	[unroll] for (uint i = 0; i < 4; i++)
		EMU[emuTid * 4 + i] = half ? c[i] : c[4 + i];
	GroupMemoryBarrierWithGroupSync();
	uint others[4];
	[unroll] for (uint k = 0; k < 4; k++)
		others[k] = EMU[(emuTid ^ 16) * 4 + k];
	GroupMemoryBarrierWithGroupSync();
#endif
	[unroll] for (uint j = 0; j < 4; j++)
	{
		const uint own = half ? c[4 + j] : c[j];
#if EMULATE_RDNA3
		const uint other = others[j];
#else
		const uint other = WaveReadLaneAt(half ? c[j] : c[4 + j], lane ^ 16);
#endif
		s[2 * j] = int(half == 0 ? own : other);
		s[2 * j + 1] = int(half == 1 ? own : other);
	}
}

#endif
