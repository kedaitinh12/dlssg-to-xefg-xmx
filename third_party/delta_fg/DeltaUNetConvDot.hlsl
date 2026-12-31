// SPDX-License-Identifier: GPL-3.0-or-later
// PortUNetConvDot.hlsl of dlssg-to-xefg (FakeMichau, GPL-3.0; src/MfgPort/Dp4aShaders/src) with the changes that Valarck82/Delta-FG makes
// to it for its faster networks (Builds 59 and 73, kernels/build_networks_dxil.py, GPL-3.0): an up layer's input is made four pixels at a
// time in 16-bit numbers, and the select around reads outside XeFG's texture, which give 0 by themselves, is gone. It writes the same bytes.
//
// The network port's fusion U-Net on packed 4x8-bit dot products (SM 6.6: dot4add_i8packed, [WaveSize]) for D3D12:
// PortUNetConvDot.comp's kernel (its header comment has the work split, PATCH, UP tiles and dispatch) with
// PortUNetConv.hlsl's tensors, weights, scale / bias, constants, variants and root signatures, so the D3D12 U-Net chain
// (weight repack, PortUNetUp.hlsl's pass, XeFG's texture descriptors) runs it unchanged. Every dot product is
// signed x signed. LANES is the wave size the kernel is compiled for.
//
// Bindings: In u1 and Out u0 (root UAVs), Wt t1, Scale t2, Bias t3 (root SRVs); IN_TEX / SKIP_TEX: t4 (table), UP
// without SKIP_TEX: the skip u2 (root UAV); OUT_TEX: u3 (table). The root signature has In and Out also where the
// variant doesn't read / write them. D3D12 allows 32 KB of groupshared memory (Vulkan on RADV 64): configurations
// whose Stage / Partial need more don't compile.
//
// The weights are rows of min(OC, 16) output channels' 16 bytes of a K step, so that a group's weights of a K step are
// one structured element plus constant offsets, which dxil-spirv adds itself: Mesa then merges them into 16-dword
// scalar loads under vkd3d-proton's robustness (DXC turns the adds of a ByteAddressBuffer's offsets into ors, and the
// load vectorizer can't take those apart).

#ifndef POOL
#define POOL 0
#endif
#ifndef IN_TEX
#define IN_TEX 0
#endif
#ifndef OUT_TEX
#define OUT_TEX 0
#endif
#ifndef UP
#define UP 0
#endif
#ifndef SKIP_TEX
#define SKIP_TEX 0
#endif
#ifndef LO
#define LO 0
#endif
#ifndef OC
#define OC 16
#endif
#ifndef PX
#define PX 1
#endif
#ifndef LANES
#define LANES 32
#endif
#ifndef WAVES
#define WAVES 2
#endif
#ifndef KSPLIT
#define KSPLIT 1
#endif
#ifndef BSPLIT
#define BSPLIT 1
#endif
#ifndef OSPLIT
#define OSPLIT 1
#endif
#ifndef UNROLL
#define UNROLL 1
#endif
#ifndef PATCH
#define PATCH 0
#endif
#ifndef TW
#if UP
#define TW 32
#else
#define TW 0
#endif
#endif

#define CB (CIN / 16)
#define TAPS 9
#define KP (KSPLIT * BSPLIT)
#define PARTS (KP * OSPLIT)
#define CBP (CB / BSPLIT)
#define BATCHES (CBP / UNROLL)
#define THREADS (LANES * WAVES)
#define T (THREADS / PARTS)
#define QUAD (1 + 3 * POOL)
#define NPOS (PX * QUAD)
#define QW (PX * (1 + POOL))
#define QH (1 + POOL)
#define PW (QW + 2)
#define PH (QH + 2)
#if PATCH
#define NBASE (PW * PH)
#else
#define NBASE NPOS
#endif
#if TW && PATCH
#define TILE_W (TW * PX)
#define TILE_H (T / TW)
#elif TW
#define TILE_W TW
#define TILE_H (T * PX / TW)
#endif

#if TAPS % KSPLIT || CB % BSPLIT || CBP % UNROLL || WAVES % PARTS
#error KSPLIT must divide the taps, BSPLIT the input blocks, UNROLL a part's, the parts the waves
#endif
#if OC % 4 || COUT % (OC * OSPLIT) || (OC > 16 && OC % 16)
#error OC must be a multiple of 4 (of 16 above 16), OC * OSPLIT divide COUT
#endif
#if OUT_TEX && (COUT != 16 || OC != 16)
#error OUT_TEX needs COUT 16 and OC 16
#endif
#if IN_TEX && (CIN != 16 || !POOL)
#error IN_TEX needs CIN 16 and POOL
#endif
#if UP && (POOL || IN_TEX || !TW)
#error UP is a plain conv in tiles
#endif
#if PATCH && KSPLIT != 1
#error PATCH needs all taps in a thread
#endif
#if TW
#if T % TW || (T * PX) % TW
#error The tile width TW must divide the part's threads
#endif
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
#define RS RS_BASE RS_IN RS_OUT

// A K step's weights of WR output channels, 16 bytes each (one row of the 256-byte tile per channel)
#define WR (OC < 16 ? OC : 16)
struct WRow { uint4 v[WR]; };

RWByteAddressBuffer In : register(u1);
StructuredBuffer<WRow> Wt : register(t1);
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
// input buffer inWP x inHB (UP: the low-res one; skip buffer skipWP x skipHB); unitsX and unitsY aren't read
cbuffer Constants : register(b0) { uint W, H, WP, unitsX, inHB, inWP, outW, outH, outHB, unitsY, skipWP, skipHB; };

uint4 InAt(uint pixel) { return In.Load4(pixel * 16); }

uint Requant(int s, uint oc)
{
	// XeFG's own is a mad, as in PortUNetConvDot.hlsl: with the two apart one output in some millions came out one lower
	const float f = clamp(mad(float(s), asfloat(Scale.Load(oc * 4)), asfloat(Bias.Load(oc * 4))), float(LO), 127.0);
#if LO < 0
	return uint(int(f)) & 0xFF;
#else
	return uint(f);
#endif
}

#if IN_TEX
// Texel at + 0x80808080, out of bounds 0 + 0x80808080: a select, not a branch, so the loads stay in flight together
// (HLSL 2021's ?: and && short-circuit into branches around the loads)
uint4 Texel(int2 at)
{
	uint w, h;
	InTex.GetDimensions(w, h);
	const int2 size = int2(w, h);
	const uint4 t = InTex.Load(int3(clamp(at, int2(0, 0), size - 1), 0)) + 0x80808080u;
	return select(and(all(at >= int2(0, 0)), all(at < size)), t, uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u));
}
#endif

#if UP
// The tile's input pixels with their halo: [CB][TILE_H + 2][TILE_W + 2] pixels of 16 bytes
#define SW (TILE_W + 2)
#define SH (TILE_H + 2)
#ifndef HALVES
#define HALVES 0
#endif
#if HALVES == 2
groupshared uint Stage0[CB * SH * SW], Stage1[CB * SH * SW], Stage2[CB * SH * SW], Stage3[CB * SH * SW];
uint4 Staged(uint at) { return uint4(Stage0[at], Stage1[at], Stage2[at], Stage3[at]); }
void Put(uint at, uint4 v) { Stage0[at] = v.x; Stage1[at] = v.y; Stage2[at] = v.z; Stage3[at] = v.w; }
#elif HALVES
groupshared uint2 StageA[CB * SH * SW], StageB[CB * SH * SW];
uint4 Staged(uint at) { return uint4(StageA[at], StageB[at]); }
void Put(uint at, uint4 v) { StageA[at] = v.xy; StageB[at] = v.zw; }
#else
groupshared uint4 Stage[CB * SH * SW];
uint4 Staged(uint at) { return Stage[at]; }
void Put(uint at, uint4 v) { Stage[at] = v; }
#endif

#define QUADS_X (SW / 2)
#define QUADS (QUADS_X * (SH / 2))

// A dword's bytes 0 and 2, or 1 and 3, signed
int16_t2 Halves(uint v) { return int16_t2(int16_t(v & 0xFFFF), int16_t(v >> 16)); }
int16_t2 Even(uint v) { return Halves(v << 8) >> int16_t(8); }
int16_t2 Odd(uint v) { return Halves(v) >> int16_t(8); }
uint Whole(int16_t2 v) { return uint(uint16_t(v.x)) | uint(uint16_t(v.y)) << 16; }

// skip + sum / 16, clamped. The division rounds toward 0 (C's, XeFG's): the sum is within -2048 .. 2032, so the top 4 bits
// of a negative one are the 15 to add to it
int16_t2 Add(int16_t2 skip, int16_t2 sum)
{
	return clamp(skip + ((sum + int16_t2(uint16_t2(sum) >> uint16_t(12))) >> int16_t(4)), int16_t(0), int16_t(127));
}
#endif

#if KP > 1
groupshared int Partial[OSPLIT * (KP - 1) * T * NPOS * OC];
#endif

[RootSignature(RS)]
[numthreads(THREADS, 1, 1)]
[WaveSize(LANES)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
#if PARTS > 1
	const uint part = WaveReadLaneFirst(tid / T);
#else
	const uint part = 0;
#endif
	const uint t = tid % T, kpart = part % KP, opart = part / KP;
	const uint oc0 = (gid.y * OSPLIT + opart) * OC;

	uint px[PX], py[PX];
	bool inside[PX];
#if TW
	const uint tilesX = (outW + TILE_W - 1) / TILE_W, tile = gid.x;
	const uint tx0 = (tile % tilesX) * TILE_W, ty0 = (tile / tilesX) * TILE_H;
	[unroll] for (uint k = 0; k < PX; k++)
	{
#if PATCH
		px[k] = tx0 + (t % TW) * PX + k, py[k] = ty0 + t / TW;
#else
		px[k] = tx0 + t % TW, py[k] = ty0 + t / TW + k * (T / TW);
#endif
		inside[k] = px[k] < outW && py[k] < outH;
	}
#elif PATCH
	const uint rowGroups = (outW + PX - 1) / PX, groups = rowGroups * outH;
	const uint g = gid.x * T + t, gc = min(g, groups - 1);
	const uint gy = gc / rowGroups, gx = gc - gy * rowGroups;
	[unroll] for (uint k = 0; k < PX; k++)
	{
		px[k] = gx * PX + k, py[k] = gy;
		inside[k] = g < groups && px[k] < outW;
	}
#else
	const uint pixels = outW * outH, first = gid.x * (T * PX);
	[unroll] for (uint k = 0; k < PX; k++)
	{
		const uint p = first + k * T + t;
		inside[k] = p < pixels;
		const uint pc = min(p, pixels - 1);
		py[k] = pc / outW, px[k] = pc - py[k] * outW;
	}
#endif

	// Where each conv position (PATCH: each input pixel of the patch) reads its tap (0, 0) of block 0
#if IN_TEX
	int2 base[NBASE];
#define BASE_OF(cx, cy) (int2(cx, cy) - 1)
#elif UP
	uint base[NBASE];
#define BASE_OF(cx, cy) (((cy) - ty0) * SW + (cx) - tx0)
#else
	uint base[NBASE];
#define BASE_OF(cx, cy) ((cy) * inWP + (cx))
#endif
#if PATCH
	const uint cx0 = POOL != 0 ? 2 * px[0] : px[0], cy0 = POOL != 0 ? 2 * py[0] : py[0];
	[unroll] for (uint b = 0; b < PH; b++)
		[unroll] for (uint a = 0; a < PW; a++)
			base[b * PW + a] = BASE_OF(cx0 + a, cy0 + b);
#else
	[unroll] for (uint k = 0; k < PX; k++)
		[unroll] for (uint q = 0; q < QUAD; q++)
		{
			const uint cx = POOL != 0 ? 2 * px[k] + (q & 1) : px[k], cy = POOL != 0 ? 2 * py[k] + (q >> 1) : py[k];
			base[k * QUAD + q] = BASE_OF(cx, cy);
		}
#endif

#if UP
	// The tile's input pixels, rows ty0 - 1 .. ty0 + TILE_H, columns tx0 - 1 .. tx0 + TILE_W, 0 outside
	const bool border = tx0 == 0 || ty0 == 0 || tx0 + TILE_W >= W || ty0 + TILE_H >= H;
	[loop] for (uint i = tid; i < CB * QUADS; i += THREADS)
	{
		const uint cb = i / QUADS, quad = i % QUADS, sx = quad % QUADS_X * 2, sy = quad / QUADS_X * 2;
		// The rows past the image aren't used: the clamp only keeps their reads inside the buffers
		const int2 first = int2(tx0 + sx, ty0 + sy) - 1, at = int2(first.x, min(first.y, int(H)));
		const uint low = (cb * inHB + uint((at.y >> 1) + 1)) * inWP + uint((at.x >> 1) + 1);
		const uint4 a = InAt(low), b = InAt(low + 1), c = InAt(low + inWP), d = InAt(low + inWP + 1);
		uint4 skip[4], o[4];
		[unroll] for (uint p = 0; p < 4; p++)
#if SKIP_TEX
			skip[p] = InTex.Load(int3(at + int2(p & 1, p >> 1), 0));
#else
			skip[p] = Skip.Load4(((cb * skipHB + uint(at.y + 1) + (p >> 1)) * skipWP + uint(at.x + 1) + (p & 1)) * 16);
#endif
		[unroll] for (uint k = 0; k < 4; k++)
		{
			int16_t2 even[4];
			[unroll] for (uint l = 0; l < 2; l++)
			{
				const int16_t2 A = l == 0 ? Even(a[k]) : Odd(a[k]), B = l == 0 ? Even(b[k]) : Odd(b[k]);
				const int16_t2 C = l == 0 ? Even(c[k]) : Odd(c[k]), D = l == 0 ? Even(d[k]) : Odd(d[k]);
				const int16_t w = int16_t(3);
				const int16_t2 ab = A * w + B, ba = B * w + A, cd = C * w + D, dc = D * w + C;
				const int16_t2 sums[4] = { ab * w + cd, ba * w + dc, cd * w + ab, dc * w + ba };
				[unroll] for (uint p = 0; p < 4; p++)
					if (l == 0)
						even[p] = Add(Even(skip[p][k]), sums[p]);
					else
						o[p][k] = Whole(even[p]) | Whole(Add(Odd(skip[p][k]), sums[p])) << 8;
			}
		}
		if (border)
			[unroll] for (uint p = 0; p < 4; p++)
			{
				const int2 pixel = first + int2(p & 1, p >> 1);
				if (any(pixel < 0) || any(pixel >= int2(W, H)))
					o[p] = uint4(0, 0, 0, 0);
			}
		[unroll] for (uint p = 0; p < 4; p++)
			Put((cb * SH + sy + (p >> 1)) * SW + sx + (p & 1), o[p]);
	}
	GroupMemoryBarrierWithGroupSync();
#define TAP_T uint
#define BLOCK_STRIDE (SH * SW)
#define TAP_OFFSET(tap) (b0 * BLOCK_STRIDE + (tap) / 3 * SW + (tap) % 3)
#define ACT(k, off, blk) Staged(base[k] + (off) + (blk) * BLOCK_STRIDE)
#elif IN_TEX && PATCH
#define TAP_T int2
#define TAP_OFFSET(tap) int2(0, 0)
#define ACT(e, off, blk) (InTex.Load(int3(base[e], 0)) + 0x80808080u)
#elif IN_TEX
#define TAP_T int2
#define TAP_OFFSET(tap) int2((tap) % 3, (tap) / 3)
#define ACT(k, off, blk) Texel(base[k] + (off))
#else
	const uint blockStride = inHB * inWP;
#define TAP_T uint
#define TAP_OFFSET(tap) (b0 * blockStride + (tap) / 3 * inWP + (tap) % 3)
#define ACT(k, off, blk) InAt(base[k] + (off) + (blk) * blockStride)
#endif

	int acc[NPOS][OC];
	[unroll] for (uint k = 0; k < NPOS; k++)
		[unroll] for (uint j = 0; j < OC; j++)
			acc[k][j] = 0;

	// Word of weight dword 0 of output channel oc0 in tile [oc / 16][tap][cb], row oc % 16, without the tap and block;
	// a K step's channels oc0 + h * 16 + j (j < WR) are element (word + h * tile stride) / (WR * 4), member j
	const uint b0 = (kpart % BSPLIT) * CBP;
	const uint wBase = (oc0 / 16) * (TAPS * CB * 64) + (oc0 % 16) * 4 + b0 * 64;
// The WR rows of channel group h (OC > 16: a tile's 16 at a time, so that only 64 weight dwords are live)
#define W_ROWS(w4, tap, blk, h) [unroll] for (uint j_ = 0; j_ < WR; j_++) \
	w4[j_] = Wt[(wBase + ((tap) * CB + (blk)) * 64 + (h) * (TAPS * CB * 64)) / (WR * 4)].v[j_];

#if PATCH
	// Per input block: the patch, then every tap's dot products. The trip count is hidden from the driver (W < 2^31),
	// which otherwise unrolls a loop of 2 blocks and keeps both blocks' weights and patches live
#if CBP > 1
	const uint blocks = CBP + (W >> 31);
#else
	const uint blocks = CBP;
#endif
#define CONV \
	[loop] for (uint blk = 0; blk < blocks; blk++) \
	{ \
		uint4 P[NBASE]; \
		[unroll] for (uint e = 0; e < NBASE; e++) \
			P[e] = ACT(e, TAP_OFFSET(0), blk); \
		[unroll] for (uint tap = 0; tap < TAPS; tap++) \
			[unroll] for (uint h = 0; h < OC / WR; h++) \
			{ \
				uint4 w4[WR]; \
				W_ROWS(w4, tap, blk, h) \
				[unroll] for (uint k = 0; k < PX; k++) \
					[unroll] for (uint q = 0; q < QUAD; q++) \
						[unroll] for (uint d = 0; d < 4; d++) \
						{ \
							const uint x = P[((q >> 1) + tap / 3) * PW + (POOL != 0 ? 2 * k + (q & 1) : k) + tap % 3][d]; \
							[unroll] for (uint j = 0; j < WR; j++) \
								acc[k * QUAD + q][h * WR + j] = dot4add_i8packed(x, w4[j][d], acc[k * QUAD + q][h * WR + j]); \
						} \
			} \
	}
#else
	// Batch i + 1's activations are loaded before batch i's dot products, a tap's last batch loads the next tap's
	// first; each load also gets a use after those dot products (keep is 0), see PortUNetConvDot.comp
	const uint keep = W >> 31;
	uint4 xA[UNROLL][NPOS], xB[UNROLL][NPOS];
#define LOAD_X(b, off, i) [unroll] for (uint u = 0; u < UNROLL; u++) [unroll] for (uint k = 0; k < NPOS; k++) \
	x##b[u][k] = ACT(k, off, (i) * UNROLL + u);
#define PIN_X(b) [unroll] for (uint u = 0; u < UNROLL; u++) [unroll] for (uint k = 0; k < NPOS; k++) x##b[u][k].x ^= keep;
#define DOTS(b, tap, i) [unroll] for (uint u = 0; u < UNROLL; u++) [unroll] for (uint h = 0; h < OC / WR; h++) \
	{ \
		uint4 w4[WR]; \
		W_ROWS(w4, tap, (i) * UNROLL + u, h) \
		[unroll] for (uint k = 0; k < NPOS; k++) \
			[unroll] for (uint d = 0; d < 4; d++) \
				[unroll] for (uint j = 0; j < WR; j++) \
					acc[k][h * WR + j] = dot4add_i8packed(x##b[u][k][d], w4[j][d], acc[k][h * WR + j]); \
	}
#define NEXT(b, i) \
	if ((i) + 1 < BATCHES) \
	{ \
		LOAD_X(b, tapOff, (i) + 1) \
	} \
	else \
	{ \
		LOAD_X(b, nextOff, 0) \
	}
	const uint tap0 = (kpart / BSPLIT) * (TAPS / KSPLIT), tap1 = tap0 + TAPS / KSPLIT;
#define CONV \
	LOAD_X(A, TAP_OFFSET(tap0), 0) PIN_X(A) \
	[loop] for (uint tap = tap0; tap < tap1; tap++) \
	{ \
		/* The last tap loads its own first batch again */ \
		const uint nextTap = min(tap + 1, tap1 - 1); \
		const TAP_T tapOff = TAP_OFFSET(tap), nextOff = TAP_OFFSET(nextTap); \
		[unroll] for (uint i = 0; i < BATCHES; i++) \
			if (i % 2 == 0) \
			{ \
				NEXT(B, i) \
				DOTS(A, tap, i) \
				PIN_X(B) \
			} \
			else \
			{ \
				NEXT(A, i) \
				DOTS(B, tap, i) \
				PIN_X(A) \
			} \
		/* A tap of an odd number of batches loaded the next tap's first one into B */ \
		if (BATCHES % 2 != 0) \
			xA = xB; \
	}
#endif

	CONV

#if KP > 1
	// Parts 1 .. KP - 1 of an output channel slice leave their sums in LDS, its part 0 adds them and finishes
#define PARTIAL(q, j, k) Partial[(((opart * (KP - 1) + (q)) * OC + (j)) * NPOS + (k)) * T + t]
	if (kpart > 0)
		[unroll] for (uint k = 0; k < NPOS; k++)
			[unroll] for (uint j = 0; j < OC; j++)
				PARTIAL(kpart - 1, j, k) = acc[k][j];
	GroupMemoryBarrierWithGroupSync();
	if (kpart > 0)
		return;
	[unroll] for (uint q = 0; q < KP - 1; q++)
		[unroll] for (uint k = 0; k < NPOS; k++)
			[unroll] for (uint j = 0; j < OC; j++)
				acc[k][j] += PARTIAL(q, j, k);
#endif

	// Every pixel's sums (pooled: the max of its quad's), requantized and packed 4 channels to a dword. DXC sinks a
	// pixel's dot products into the block of their only use, its store behind the earlier pixels' branches (a later
	// pixel is only inside when the earlier ones are), and their weights then stay live until there, in spilled scalar
	// registers: the never taken store (W < 2^31) uses them all before the branches
	uint o[PX][OC / 4];
	[unroll] for (uint k = 0; k < PX; k++)
		[unroll] for (uint q = 0; q < OC / 4; q++)
		{
			o[k][q] = 0;
			[unroll] for (uint c = 0; c < 4; c++)
			{
				const uint j = 4 * q + c;
#if POOL
				const int s = max(max(acc[4 * k][j], acc[4 * k + 1][j]), max(acc[4 * k + 2][j], acc[4 * k + 3][j]));
#else
				const int s = acc[k][j];
#endif
				o[k][q] |= Requant(s, oc0 + j) << (8 * c);
			}
		}
	uint used = 0;
	[unroll] for (uint k = 0; k < PX; k++)
		[unroll] for (uint q = 0; q < OC / 4; q++)
			used |= o[k][q];
	if ((used & (W >> 31)) != 0)
		Out.Store(0, used);
	[unroll] for (uint k = 0; k < PX; k++)
	{
		if (!inside[k])
			continue;
#if OUT_TEX
		OutTex[uint2(px[k], py[k])] = uint4(o[k][0], o[k][1], o[k][2], o[k][3]);
#else
		// A pixel's block of 16 channel bytes, or OC / 4 dwords of it
		[unroll] for (uint j = 0; j < OC; j += 16)
		{
			const uint oc = oc0 + j;
			const uint word = (((oc / 16) * outHB + py[k] + 1) * WP + px[k] + 1) * 4 + (oc % 16) / 4;
			[unroll] for (uint q = 0; q < min(OC, 16) / 4; q++)
				Out.Store((word + q) * 4, o[k][j / 4 + q]);
		}
#endif
	}
}
