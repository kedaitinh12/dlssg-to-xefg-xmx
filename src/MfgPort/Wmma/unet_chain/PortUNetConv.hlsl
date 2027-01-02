// The network port's fusion U-Net: its 3x3 int8 convolutions on wave matrices (as PortConv.hlsl), with XeFG's U-Net epilogue:
// sums (optionally 2x2 max pooled) -> float(sum) * scale[oc] + bias[oc] -> truncated -> clamped to [LO, 127] (LO: 0, or -128
// for XeFG's 56280, 35316, 28764, whose outputs are the signed low-res inputs of the up layers).
//
// Tensors: free layout, RWByteAddressBuffer [C / 16][HB][WP][16] bytes with a zero halo: pixel (x, y) at column x + 1,
// row y + 1; HB = H + 4 rows so that the pooled layers' conv positions one past an odd edge read zeros.
// Weights: 256-byte tiles [oc / 16][tap][ic / 16] of 16 oc x 16 ic bytes (repacked from XeFG's by PortCoarse.hlsl KIND 16).
// Scale / bias: XeFG's floats per output channel (copied by PortCoarse.hlsl KIND 17), root SRVs.
//
// Bindings: In u1 (root UAV), Wt t1, Scale t2, Bias t3 (root SRVs), Out u0 (root UAV); IN_TEX / SKIP_TEX: t4 (table),
// UP without SKIP_TEX: the skip u2 (root UAV); OUT_TEX: u3 (table).
// IN_TEX: the input is XeFG's R32G32B32A32_UINT texture (16 channels) read through a descriptor table, dwords + 0x80808080
//   as XeFG's 47728 does (out of bounds texels read 0, so its padding is -128); staged per wave in LDS.
// UP: the input is XeFG's up-layer input, computed while staging (PortUNetUp.hlsl computes the same as a separate pass):
//   In is the low-res tensor, the skip a free-layout buffer (u2) or, SKIP_TEX, XeFG's texture (t4, descriptor table).
// POOL: a unit is 16 conv columns x 2 conv rows (MT must be 2), output pixel (x / 2, row) = max of the 2x2 sums.
// POOL and UP use vertical units: 16 columns x MT conv rows, staged with their halo in LDS; others MT x 16 columns of a row.
// OUT_TEX: the output goes to XeFG's RWTexture2D<uint4> (COUT 16) through a descriptor table; on AGS without KSPLIT
//   lanes l and l ^ 16 swap their 8-channel halves (WaveReadLaneAt) and both write the texel, no LDS round trip.
// C (16 oc x 16 px) += A (weights 16 oc x 16 ic) x B (activations 16 ic x 16 px); accumulator lane l: pixel l % 16,
// channels (l / 16) * 8 .. + 7.

#ifndef MT
#define MT 2
#endif
#ifndef NT
#define NT 1
#endif
#ifndef WAVES
#define WAVES 4
#endif
#ifndef KSPLIT
#define KSPLIT 1
#endif
#ifndef BATCH
#define BATCH 1
#endif
#ifndef POOL
#define POOL 0
#endif
#ifndef IN_TEX
#define IN_TEX 0
#endif
#ifndef OUT_TEX
#define OUT_TEX 0
#endif
#ifndef LO
#define LO 0
#endif
#define KS 3
#define CB (CIN / 16)
#define NB (COUT / 16)
#define TAPS 9
#define KSTEPS (TAPS * CB)
#define KPART (KSTEPS / KSPLIT)
#if KPART % BATCH
#error BATCH must divide the K steps of a part
#endif
#if POOL && MT != 2
#error POOL needs MT 2 (the two conv rows of an output row)
#endif
#if OUT_TEX && COUT != 16
#error OUT_TEX needs COUT 16
#endif
#if IN_TEX && CIN != 16
#error IN_TEX needs CIN 16
#endif
#if IN_TEX && !POOL
#error IN_TEX needs POOL
#endif
#ifndef UP
#define UP 0
#endif
#ifndef SKIP_TEX
#define SKIP_TEX 0
#endif
// What follows is FakeMichau's second set of RDNA 4's kernels (build 33, "early loads"), whose waves wait less for memory. They
// make the same bytes. Without these the kernels are the first set's
// BLOCKS: the K loop goes over the channel blocks with the 9 taps unrolled, so an offset is a few constants added to the
// unit's first one. A loop over single steps divides for each. Only where the layer reads and writes buffers
#ifndef BLOCKS
#define BLOCKS 0
#endif
// POOL_REGS: the 2x2 max in registers, lane l ^ 1 has the pixel next to lane l's. Without: through LDS
#ifndef POOL_REGS
#define POOL_REGS 0
#endif
// WT_BASE: a staged layer's weights at a base per tile and a constant per step, which AMD's compiler reads all at once
#ifndef WT_BASE
#define WT_BASE 0
#endif
// LOAD4: scales and biases four at a time. One at a time AMD's compiler reads them in groups that wait for each other
#ifndef LOAD4
#define LOAD4 0
#endif
// LANE_XOR: OUT_TEX's exchange by the wave's own lane index. AMD's compiler makes a trip through LDS of tid's
#ifndef LANE_XOR
#define LANE_XOR 0
#endif
// RDNA 3's small tiles have BLOCKS, POOL_REGS and LOAD4 as well, after FakeMichau's kernels for its layout on Vulkan (dlssg-to-xefg-linux, 1a0c593)
#if (BLOCKS || POOL_REGS || WT_BASE || LOAD4 || LANE_XOR) && (LINALG || KSPLIT > 1)
#error The second set is for the layouts of AMD's intrinsics, and KSPLIT 1
#endif
#if RDNA3 && (WT_BASE || LANE_XOR || (LOAD4 && !POOL))
#error RDNA 3's small tiles have LOAD4 with POOL alone, and neither WT_BASE nor LANE_XOR
#endif
#if POOL_REGS && !(POOL && LOAD4)
#error POOL_REGS needs POOL and LOAD4
#endif
#if LOAD4 && POOL && !POOL_REGS
#error LOAD4 needs POOL_REGS with POOL
#endif
// EMULATE_RDNA4: RDNA 4's matrix intrinsics through groupshared memory and no waves of 32, for the check on WARP
#ifndef EMULATE_RDNA4
#define EMULATE_RDNA4 0
#endif
#ifndef EMULATE_RDNA3
#define EMULATE_RDNA3 0
#endif
#define VERT (POOL || UP)
#define STAGE (IN_TEX || UP)
#define USE_LDS (KSPLIT > 1 || LINALG || (POOL && !POOL_REGS))
#define BY_BLOCK (BLOCKS && !STAGE && !OUT_TEX && TAPS % BATCH == 0)
#if WT_BASE && BY_BLOCK
#error WT_BASE is for the layers without BLOCKS
#endif

#define RS_BASE "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), SRV(t3), UAV(u0)"
#if IN_TEX || SKIP_TEX
#define RS_IN ", DescriptorTable(SRV(t4))"
#elif UP
#define RS_IN ", UAV(u2)"
#else
#define RS_IN ""
#endif
#if OUT_TEX
#define RS_OUT ", DescriptorTable(UAV(u3))"
#else
#define RS_OUT ""
#endif
#if LINALG
#define RS RS_BASE RS_IN RS_OUT
#else
#define RS RS_BASE RS_IN RS_OUT ", UAV(u0, space=2147420894)"
#endif

// Our activation buffers stay UAVs (no state transitions between layers)
RWByteAddressBuffer In : register(u1);
ByteAddressBuffer Wt : register(t1);
ByteAddressBuffer Scale : register(t2);
ByteAddressBuffer Bias : register(t3);
RWByteAddressBuffer Out : register(u0);
#if IN_TEX || SKIP_TEX
Texture2D<uint4> InTex : register(t4); // XeFG's own SRV
#elif UP
RWByteAddressBuffer Skip : register(u2);
#endif
#if OUT_TEX
RWTexture2D<uint4> OutTex : register(u3); // XeFG's own UAV
#endif
// W x H conv positions; output buffer WP pixels wide, outHB rows per channel block, outW x outH pixels stored;
// input buffer inWP x inHB (UP: the low-res one; skip buffer skipWP x skipHB); unitsX x unitsY units
cbuffer Constants : register(b0) { uint W, H, WP, unitsX, inHB, inWP, outW, outH, outHB, unitsY, skipWP, skipHB; };

uint Requant(int s, uint oc)
{
	const float f = float(s) * asfloat(Scale.Load(oc * 4)) + asfloat(Bias.Load(oc * 4));
	return uint(clamp(int(f), LO, 127)) & 0xFF;
}

#if LOAD4
// Output channels oc .. + 7 packed in two dwords, from their sums
uint Requant4(int4 s, uint oc)
{
	const int4 v = clamp(int4(float4(s) * asfloat(Scale.Load4(oc * 4)) + asfloat(Bias.Load4(oc * 4))), LO, 127) & 0xFF;
	return v.x | (v.y << 8) | (v.z << 16) | (v.w << 24);
}
uint2 Requant8(uint s[8], uint oc)
{
	return uint2(Requant4(int4(s[0], s[1], s[2], s[3]), oc), Requant4(int4(s[4], s[5], s[6], s[7]), oc + 4));
}
#endif

uint OutOffset(uint cb, uint x, uint y) { return ((cb * outHB + y + 1) * WP + x + 1) * 16; }
uint InOffset(uint cb, uint bx, uint by) { return ((cb * inHB + by) * inWP + bx) * 16; }

#if LINALG
#include <dx/linalg.h>
using namespace dx::linalg;
typedef Matrix<ComponentType::I8, 16, 16, MatrixUse::A, MatrixScope::Wave> MatA;
typedef Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave> MatB;
typedef Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> MatC;
#elif RDNA3
#include "AmdRdna3.hlsli"
#elif EMULATE_RDNA4
// The operands as the lanes hold them on RDNA 4: lane l has row (A) or column (B) l % 16, K bytes (l / 16) * 8 .. + 7
groupshared uint EMU[WAVES * 32 * 4];
static uint emuTid;

void MatMulAccI8(uint2 a, uint2 b, inout uint c[8])
{
	const uint wave0 = emuTid / 32 * 32, lane = emuTid % 32, column = wave0 + lane % 16;
	EMU[emuTid * 4] = a.x;
	EMU[emuTid * 4 + 1] = a.y;
	EMU[emuTid * 4 + 2] = b.x;
	EMU[emuTid * 4 + 3] = b.y;
	GroupMemoryBarrierWithGroupSync();
	[unroll] for (uint r = 0; r < 8; r++)
	{
		const uint row = wave0 + (lane / 16) * 8 + r;
		int sum = int(c[r]);
		sum = dot4add_i8packed(EMU[row * 4], EMU[column * 4 + 2], sum);
		sum = dot4add_i8packed(EMU[row * 4 + 1], EMU[column * 4 + 3], sum);
		sum = dot4add_i8packed(EMU[(row + 16) * 4], EMU[(column + 16) * 4 + 2], sum);
		sum = dot4add_i8packed(EMU[(row + 16) * 4 + 1], EMU[(column + 16) * 4 + 3], sum);
		c[r] = uint(sum);
	}
	GroupMemoryBarrierWithGroupSync();
}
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

#if USE_LDS
groupshared uint LDS[WAVES * MT * NT * 256];
#endif

#if STAGE
// Per wave: the unit's input pixels [CB][MT + 2 rows][18 columns] x 16 bytes
#define SROWS (MT + 2)
#define SCOLS 18
#define SWORDS (CB * SROWS * SCOLS * 4)
groupshared uint Stage[WAVES * SWORDS];

int4 Bytes(uint v) { return int4(int(v << 24) >> 24, int(v << 16) >> 24, int(v << 8) >> 24, int(v) >> 24); }
uint4 LowAt(uint cb, int x, int y) { return In.Load4(((cb * inHB + uint(y + 1)) * inWP + uint(x + 1)) * 16); }

// Input pixel (x, y) of channel block cb as XeFG's layer reads it
uint4 Input(uint cb, int x, int y)
{
#if IN_TEX
	return InTex.Load(int3(x, y, 0)) + 0x80808080u;  // out of bounds: 0 + 0x80808080
#else
	if (x < 0 || y < 0 || x >= int(W) || y >= int(H))
		return 0;
	const int nx = x / 2, ny = y / 2, fx = x & 1 ? nx + 1 : nx - 1, fy = y & 1 ? ny + 1 : ny - 1;
	const uint4 nn = LowAt(cb, nx, ny), ff = LowAt(cb, fx, fy), nf = LowAt(cb, nx, fy), fn = LowAt(cb, fx, ny);
#if SKIP_TEX
	const uint4 skip = InTex.Load(int3(x, y, 0));
#else
	const uint4 skip = Skip.Load4(((cb * skipHB + y + 1) * skipWP + x + 1) * 16);
#endif
	uint4 o;
	[unroll] for (uint k = 0; k < 4; k++)
	{
		const int4 v = (Bytes(nn[k]) * 9 + Bytes(ff[k]) + (Bytes(nf[k]) + Bytes(fn[k])) * 3) / 16;
		const uint4 u = uint4(clamp(Bytes(skip[k]) + v, 0, 127));
		o[k] = u.x | (u.y << 8) | (u.z << 16) | (u.w << 24);
	}
	return o;
#endif
}
#endif

// Conv position of pixel tile m of a unit: x of its first pixel, row
#if VERT
#define TILE_X(m) (ux * 16)
#define TILE_Y(m) (row * MT + (m))
#else
#define TILE_X(m) ((ux * MT + (m)) * 16)
#define TILE_Y(m) (row)
#endif

#define W_OFF(s_, n) ((((ng * NT + (n)) * TAPS + (s_) / CB) * CB + (s_) % CB) * 256)
// Input byte offset of K step s_ for tile m (the pixel tile's first pixel, tap shift applied; the halo makes
// conv position x read buffer column x + dx)
#define A_OFF(s_, m) InOffset((s_) % CB, TILE_X(m) + ((s_) / CB) % KS, TILE_Y(m) + ((s_) / CB) / KS)
// The same from the staged pixels: word offset of the tile's first pixel
#define S_OFF(s_, m) (wave * SWORDS + ((((s_) % CB) * SROWS + (m) + ((s_) / CB) / KS) * SCOLS + ((s_) / CB) % KS) * 4)

#define STEP(s_, u_) min((s_) + (u_), k1 - 1)
#if LINALG
#if STAGE
#define LOADX(s_, m_) MatB::Load(Stage, S_OFF(s_, m_) * 4, 16, MatrixLayout::ColMajor)
#else
#define LOADX(s_, m_) MatB::Load(In, A_OFF(s_, m_), 16, MatrixLayout::ColMajor)
#endif
#define LOAD(dst, s_) [unroll] for (uint u_ = 0; u_ < BATCH; u_++) { \
	[unroll] for (uint n_ = 0; n_ < NT; n_++) dst##W[u_][n_] = MatA::Load(Wt, W_OFF(STEP(s_, u_), n_), 16, MatrixLayout::RowMajor); \
	[unroll] for (uint m_ = 0; m_ < MT; m_++) dst##X[u_][m_] = LOADX(STEP(s_, u_), m_); }
#define MMA(src) [unroll] for (uint u_ = 0; u_ < BATCH; u_++) [unroll] for (uint m_ = 0; m_ < MT; m_++) \
	[unroll] for (uint n_ = 0; n_ < NT; n_++) c[m_][n_].MultiplyAccumulate(src##W[u_][n_], src##X[u_][m_]);
#define DECL(name) MatA name##W[BATCH][NT]; MatB name##X[BATCH][MT];
#else
#if RDNA3
#if STAGE
#define LOADX(s_, m_) uint4(Stage[S_OFF(s_, m_) + loS], Stage[S_OFF(s_, m_) + loS + 1], Stage[S_OFF(s_, m_) + loS + 2], \
	Stage[S_OFF(s_, m_) + loS + 3])
#else
#define LOADX(s_, m_) In.Load4(A_OFF(s_, m_) + loX)
#endif
#if BY_BLOCK
#if VERT
#define TILE_OFF(m) ((m) * pitch)
#else
#define TILE_OFF(m) ((m) * 256)
#endif
#define LOAD(dst, s_) [unroll] for (uint u_ = 0; u_ < BATCH; u_++) { \
	[unroll] for (uint n_ = 0; n_ < NT; n_++) dst##W[u_][n_] = Wt.Load4(wtBase + block * 256 + (n_ * TAPS + (s_) + u_) * (CB * 256)); \
	[unroll] for (uint m_ = 0; m_ < MT; m_++) dst##X[u_][m_] = In.Load4(inBase + block * plane + (((s_) + u_) / KS) * pitch + \
		(((s_) + u_) % KS) * 16 + TILE_OFF(m_)); }
#else
#define LOAD(dst, s_) [unroll] for (uint u_ = 0; u_ < BATCH; u_++) { \
	[unroll] for (uint n_ = 0; n_ < NT; n_++) dst##W[u_][n_] = Wt.Load4(W_OFF(STEP(s_, u_), n_) + lo); \
	[unroll] for (uint m_ = 0; m_ < MT; m_++) dst##X[u_][m_] = LOADX(STEP(s_, u_), m_); }
#endif
#define DECL(name) uint4 name##W[BATCH][NT]; uint4 name##X[BATCH][MT];
#else
#if STAGE
#define LOADX(s_, m_) uint2(Stage[S_OFF(s_, m_) + loS], Stage[S_OFF(s_, m_) + loS + 1])
#else
#define LOADX(s_, m_) In.Load2(A_OFF(s_, m_) + loX)
#endif
#if BY_BLOCK
// Taps s_ .. of channel block `block`, from the unit's first offsets
#if VERT
#define TILE_OFF(m) ((m) * pitch)
#else
#define TILE_OFF(m) ((m) * 256)
#endif
#define LOAD(dst, s_) [unroll] for (uint u_ = 0; u_ < BATCH; u_++) { \
	[unroll] for (uint n_ = 0; n_ < NT; n_++) dst##W[u_][n_] = Wt.Load2(wtBase + block * 256 + (n_ * TAPS + (s_) + u_) * (CB * 256)); \
	[unroll] for (uint m_ = 0; m_ < MT; m_++) dst##X[u_][m_] = In.Load2(inBase + block * plane + (((s_) + u_) / KS) * pitch + \
		(((s_) + u_) % KS) * 16 + TILE_OFF(m_)); }
#elif WT_BASE
#define LOAD(dst, s_) [unroll] for (uint u_ = 0; u_ < BATCH; u_++) { \
	[unroll] for (uint n_ = 0; n_ < NT; n_++) dst##W[u_][n_] = Wt.Load2(wtBase[n_] + STEP(s_, u_) * 256); \
	[unroll] for (uint m_ = 0; m_ < MT; m_++) dst##X[u_][m_] = LOADX(STEP(s_, u_), m_); }
#else
#define LOAD(dst, s_) [unroll] for (uint u_ = 0; u_ < BATCH; u_++) { \
	[unroll] for (uint n_ = 0; n_ < NT; n_++) dst##W[u_][n_] = Wt.Load2(W_OFF(STEP(s_, u_), n_) + lo); \
	[unroll] for (uint m_ = 0; m_ < MT; m_++) dst##X[u_][m_] = LOADX(STEP(s_, u_), m_); }
#endif
#define DECL(name) uint2 name##W[BATCH][NT]; uint2 name##X[BATCH][MT];
#endif
#define MMA(src) [unroll] for (uint u_ = 0; u_ < BATCH; u_++) [unroll] for (uint m_ = 0; m_ < MT; m_++) \
	[unroll] for (uint n_ = 0; n_ < NT; n_++) MatMulAccI8(src##W[u_][n_], src##X[u_][m_], c[m_][n_].v);
#if !RDNA3
struct Acc { uint v[8]; };
#endif
#endif

[RootSignature(RS)]
[numthreads(32 * WAVES, 1, 1)]
#if !EMULATE_RDNA4 && !EMULATE_RDNA3
[WaveSize(32)]
#endif
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
#if EMULATE_RDNA4 || EMULATE_RDNA3
	emuTid = tid;
#endif
	const uint wave = tid / 32, lane = tid % 32;
	const uint part = wave % KSPLIT, slot = wave / KSPLIT;
	const uint ng = gid.y;
	const uint rows = unitsY;
	const uint unitAll = gid.x * (WAVES / KSPLIT) + slot;
	const uint unit = min(unitAll, unitsX * rows - 1);
	const uint ux = unit % unitsX, row = unit / unitsX;
#if RDNA3
	const uint lo = (lane % 16) * 16, loX = lo, loS = (lane % 16) * 4;
#else
	const uint lo = (lane % 16) * 16 + (lane / 16) * 8, loX = lo, loS = (lane % 16) * 4 + (lane / 16) * 2;
#endif

#if STAGE
	// Stage the unit's input pixels: rows TILE_Y(0) - 1 .., columns TILE_X(0) - 1 ..
	[unroll] for (uint j = 0; j < (CB * SROWS * SCOLS + 31) / 32; j++)
	{
		const uint i = min(j * 32 + lane, CB * SROWS * SCOLS - 1);
		const uint p = i % (SROWS * SCOLS);
		const int x = int(TILE_X(0)) - 1 + int(p % SCOLS), y = int(TILE_Y(0)) - 1 + int(p / SCOLS);
		const uint4 t = Input(i / (SROWS * SCOLS), x, y);
		const uint at = wave * SWORDS + i * 4;
		Stage[at] = t.x;
		Stage[at + 1] = t.y;
		Stage[at + 2] = t.z;
		Stage[at + 3] = t.w;
	}
	GroupMemoryBarrierWithGroupSync();
#endif

#if LINALG
	MatC c[MT][NT];
	[unroll] for (uint m = 0; m < MT; m++) [unroll] for (uint n = 0; n < NT; n++) c[m][n] = MatC::Splat(0);
#else
	Acc c[MT][NT];
	[unroll] for (uint m = 0; m < MT; m++) [unroll] for (uint n = 0; n < NT; n++) [unroll] for (uint r = 0; r < 8; r++)
		c[m][n].v[r] = 0;
#endif

	const uint k0 = part * KPART, k1 = k0 + KPART;
	DECL(b0) DECL(b1)
#if BY_BLOCK
	const uint plane = inHB * inWP * 16, pitch = inWP * 16;
	const uint wtBase = ng * NT * KSTEPS * 256 + lo, inBase = TILE_Y(0) * pitch + TILE_X(0) * 16 + loX;
	// Always CB: a tensor is 34 pixels wide or more (allocTensor in MfgUNetChainRuntime.h). AMD's D3D12 compiler unrolls a
	// loop whose trip count it sees and moves the loads down to their multiplies: load, wait, multiply. It keeps this one,
	// and the next batch's loads in front of the multiplies. One block stays unrolled
	const uint blocks = CB > 1 ? min(CB, inWP) : 1;
	uint block = 0;
	LOAD(b0, 0)
	[loop] for (uint next = 1; next <= blocks; next++)
	{
		[unroll] for (uint t = 0; t + 2 * BATCH <= TAPS; t += 2 * BATCH)
		{
			LOAD(b1, t + BATCH)
			MMA(b0)
			LOAD(b0, t + 2 * BATCH)
			MMA(b1)
		}
		// The block's last batch, after the loads of the next one's first
		block = min(next, blocks - 1);
		LOAD(b1, 0)
		MMA(b0)
		b0W = b1W;
		b0X = b1X;
	}
#else
#if WT_BASE
	uint wtBase[NT];
	[unroll] for (uint bn = 0; bn < NT; bn++)
		wtBase[bn] = (ng * NT + bn) * (KSTEPS * 256) + lo;
#endif
	LOAD(b0, k0)
	uint s = k0;
	[loop] for (; s + 2 * BATCH <= k1; s += 2 * BATCH)
	{
		LOAD(b1, s + BATCH)
		MMA(b0)
		LOAD(b0, s + 2 * BATCH)
		MMA(b1)
	}
	if ((KPART / BATCH) % 2)
	{
		MMA(b0)
	}
#endif

#if USE_LDS
	// All tiles to LDS, column major (word pixel * 16 + channel)
	[unroll] for (uint m = 0; m < MT; m++)
		[unroll] for (uint n = 0; n < NT; n++)
		{
			const uint base = (wave * MT * NT + m * NT + n) * 256;
#if LINALG
			c[m][n].Store(LDS, base, 16, MatrixLayout::ColMajor);
#else
			[unroll] for (uint r = 0; r < 8; r++)
#if RDNA3
				LDS[base + (lane % 16) * 16 + TileChannel(r)] = c[m][n].v[r];
#else
				LDS[base + (lane % 16) * 16 + (lane / 16) * 8 + r] = c[m][n].v[r];
#endif
#endif
		}
	GroupMemoryBarrierWithGroupSync();
#define SUM(m, n, px, oc, dst) { dst = 0; [unroll] for (uint p_ = 0; p_ < KSPLIT; p_++) \
	dst += int(LDS[((slot * KSPLIT + p_) * MT * NT + (m) * NT + (n)) * 256 + (px) * 16 + (oc)]); }
#endif
	const bool unitInside = unitAll < unitsX * rows;

#if POOL && POOL_REGS
	// Lanes l and l ^ 1 have the 8 channels of two neighbouring conv pixels and after the max the same 8 sums: each stores
	// 4 of them. No branch around the store, for the reason below
	[unroll] for (uint n = 0; n < NT; n++)
	{
		const uint oc4 = (lane / 16) * 8 + (lane & 1) * 4, x = ux * 8 + (lane % 16) / 2;
		int4 s;
#if RDNA3
		// A lane has every other channel of its pixel. The max first, so that half as much goes to the other half of the wave
		uint best[8];
		[unroll] for (uint b = 0; b < 8; b++)
		{
			const int own = max(int(c[0][n].v[b]), int(c[1][n].v[b]));
			best[b] = uint(max(own, QuadReadAcrossX(own)));
		}
		int s8[8];
		Channels8(best, s8);
		[unroll] for (uint r = 0; r < 4; r++)
			s[r] = lane & 1 ? s8[r + 4] : s8[r];
#else
		[unroll] for (uint r = 0; r < 4; r++)
		{
			const int low = max(int(c[0][n].v[r]), int(c[1][n].v[r])), high = max(int(c[0][n].v[r + 4]), int(c[1][n].v[r + 4]));
			const int lowMax = max(low, QuadReadAcrossX(low)), highMax = max(high, QuadReadAcrossX(high));
			s[r] = lane & 1 ? highMax : lowMax;
		}
#endif
		const uint o = Requant4(s, (ng * NT + n) * 16 + oc4);
		const bool inside = unitInside && x < outW && row < outH;
		Out.Store(inside ? OutOffset(ng * NT + n, x, row) + oc4 : NB * outHB * WP * 16 + lane * 4, o);
	}
#elif POOL
	// Lane: pooled pixel q = lane % 8 of the unit, channels (lane / 8) * 4 .. + 3 of oc tile n
	[unroll] for (uint t = 0; t < (NT + KSPLIT - 1) / KSPLIT; t++)
	{
		const uint n = min(t * KSPLIT + part, NT - 1);
		const uint q = lane % 8, oc4 = (lane / 8) * 4;
		uint o = 0;
		[unroll] for (uint k = 0; k < 4; k++)
		{
			int a, b, c2, d;
			SUM(0, n, 2 * q, oc4 + k, a)
			SUM(0, n, 2 * q + 1, oc4 + k, b)
			SUM(1, n, 2 * q, oc4 + k, c2)
			SUM(1, n, 2 * q + 1, oc4 + k, d)
			o |= Requant(max(max(a, b), max(c2, d)), (ng * NT + n) * 16 + oc4 + k) << (8 * k);
		}
		const uint x = ux * 8 + q;
		const bool inside = unitInside && x < outW && row < outH && t * KSPLIT + part < NT;
		if (inside)
			Out.Store(OutOffset(ng * NT + n, x, row) + oc4, o);
	}
#elif OUT_TEX && !USE_LDS
	// Lanes l and l ^ 16 hold the two channel halves of pixel l % 16 (COUT 16: NT 1): both write the whole texel
	[unroll] for (uint m = 0; m < MT; m++)
	{
		uint2 o = 0;
#if RDNA3
		int s8[8];
		Channels8(c[m][0].v, s8);
#endif
#if LOAD4
		o = Requant8(c[m][0].v, (lane / 16) * 8);
#else
		[unroll] for (uint r = 0; r < 8; r++)
#if RDNA3
			o[r / 4] |= Requant(s8[r], (lane / 16) * 8 + r) << (8 * (r % 4));
#else
			o[r / 4] |= Requant(int(c[m][0].v[r]), (lane / 16) * 8 + r) << (8 * (r % 4));
#endif
#endif
#if EMULATE_RDNA4 || EMULATE_RDNA3
		EMU[tid * 4] = o.x;
		EMU[tid * 4 + 1] = o.y;
		GroupMemoryBarrierWithGroupSync();
		const uint2 p = uint2(EMU[(tid ^ 16) * 4], EMU[(tid ^ 16) * 4 + 1]);
		GroupMemoryBarrierWithGroupSync();
#elif LANE_XOR
		const uint2 p = WaveReadLaneAt(o, WaveGetLaneIndex() ^ 16);
#else
		const uint2 p = WaveReadLaneAt(o, lane ^ 16);
#endif
		const uint x = TILE_X(m) + lane % 16, y = TILE_Y(m);
		if (unitInside && x < outW && y < outH)
			OutTex[uint2(x, y)] = lane < 16 ? uint4(o, p) : uint4(p, o);
	}
#elif OUT_TEX
	// Lanes 0 .. 15: pixel lane of each tile, all 16 channels (COUT 16: NT 1, one oc tile)
	[unroll] for (uint t = 0; t < (MT + KSPLIT - 1) / KSPLIT; t++)
	{
		const uint m = min(t * KSPLIT + part, MT - 1);
		uint4 o = 0;
		[unroll] for (uint oc = 0; oc < 16; oc++)
		{
			int v;
			SUM(m, 0, lane % 16, oc, v)
			o[oc / 4] |= Requant(v, oc) << (8 * (oc % 4));
		}
		const uint x = TILE_X(m) + lane % 16, y = TILE_Y(m);
		if (lane < 16 && unitInside && x < outW && y < outH && t * KSPLIT + part < MT)
			OutTex[uint2(x, y)] = o;
	}
#else
	// Pixel l % 16, output channels (l / 16) * 8 .. + 7 of each tile
	[unroll] for (uint t = 0; t < (MT * NT + KSPLIT - 1) / KSPLIT; t++)
	{
		const uint tile = t * KSPLIT + part;
		const uint m = min(tile / NT, MT - 1), n = tile % NT;
		int s8[8];
#if USE_LDS
		[unroll] for (uint r = 0; r < 8; r++)
			SUM(m, n, lane % 16, (lane / 16) * 8 + r, s8[r])
#elif RDNA3
		Channels8(c[m][n].v, s8);
#else
		[unroll] for (uint r = 0; r < 8; r++)
			s8[r] = int(c[m][n].v[r]);
#endif
		const uint x = TILE_X(m) + lane % 16, y = TILE_Y(m);
		const uint oc0 = (ng * NT + n) * 16 + (lane / 16) * 8;
		uint2 o = 0;
#if LOAD4
		o = Requant8(c[m][n].v, oc0);
#else
		[unroll] for (uint r = 0; r < 8; r++)
			o[r / 4] |= Requant(s8[r], oc0 + r) << (8 * (r % 4));
#endif
		// Every lane stores, the ones outside to scratch bytes after the tensor (a divergent store branch lets the
		// compiler sink the AGS intrinsics' result reads into it)
		const bool inside = unitInside && x < outW && y < outH && tile < MT * NT;
		Out.Store2(inside ? OutOffset(ng * NT + n, x, y) + (lane / 16) * 8 : NB * outHB * WP * 16 + lane * 8, o);
	}
#endif
}
