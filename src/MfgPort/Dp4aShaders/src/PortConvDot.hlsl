// The network port's int8 3x3 convolutions on packed 4x8-bit dot products for D3D12 (SM 6.6: dot4add_i8packed,
// [WaveSize]): PortConvDot.comp's kernel (its header comment has the work split and dispatch) with PortConv.hlsl's
// tensors, weights, params, constants and root signature. LANES is the wave size the kernel is compiled for.
//
// The weights are rows of min(OC, 16) output channels' 16 bytes of a K step, so that a group's weights of a K step are
// one structured element plus constant offsets, which dxil-spirv adds itself: Mesa then merges them into 16-dword
// scalar loads under vkd3d-proton's robustness (with a ByteAddressBuffer DXC turns the adds of the channels' offsets
// into ors, which the load vectorizer doesn't take apart, and every dot product gets its own scalar load).

#ifndef KS
#define KS 3
#endif
#ifndef STRIDE
#define STRIDE 1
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
#ifndef UNROLL
#define UNROLL 1
#endif
#define PARTS (KSPLIT * BSPLIT)
#define CB (CIN / 16)
#define CBP (CB / BSPLIT)
#define TAPS (KS * KS)
#define KSTEPS (TAPS * CB)
#define BATCHES (CBP / UNROLL)
#if TAPS % KSPLIT || CB % BSPLIT || CBP % UNROLL || WAVES % PARTS
#error KSPLIT must divide the taps, BSPLIT the input blocks, UNROLL a part's, KSPLIT * BSPLIT the waves
#endif
#if OC != 4 && OC != 8 && OC % 16 || COUT % OC
#error OC must be 4, 8 or a multiple of 16 that divides COUT
#endif
#define THREADS (LANES * WAVES)
#define T (THREADS / PARTS)

#define RS "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), UAV(u0)"

RWByteAddressBuffer In : register(u1);
// A K step's weights of WR output channels, 16 bytes each (one row of the 256-byte tile per channel): channel j of
// the K step at word kword (its channel 0) is element (kword + (j / 16) * tile stride) / (WR * 4), member j % WR
#define WR (OC < 16 ? OC : 16)
struct WRow { uint4 v[WR]; };
StructuredBuffer<WRow> Wt : register(t1);
#define W4(kword, j) Wt[((kword) + (j) / 16 * (KSTEPS * 64)) / (WR * 4)].v[(j) % WR]
ByteAddressBuffer Params : register(t2);
RWByteAddressBuffer Out : register(u0);
cbuffer Constants : register(b0) { uint W, H, WP, posScale, shifts, unitsX, inH, inWP, clampV, pad0, pad1, pad2; };

int Requant(int v, int negScale)
{
	v = clamp(v, -int(clampV), int(clampV) - 1);
	uint shiftPos = shifts & 31, shiftNeg = (shifts >> 8) & 31;
	int roundPos = int(1u << ((shifts + 31) & 31)), roundNeg = int(1u << (((shifts >> 8) + 31) & 31));
	int r = ((int(posScale) * max(v, 0) + roundPos) >> shiftPos) + ((min(v, 0) * negScale + roundNeg) >> shiftNeg);
	return clamp(r, -128, 127);
}

uint Pack4(int s0, int s1, int s2, int s3, uint oc0)
{
	const int s[4] = { s0, s1, s2, s3 };
	uint r = 0;
	[unroll] for (uint k = 0; k < 4; k++)
	{
		const int2 p = asint(Params.Load2((oc0 + k) * 8));
		r |= (uint(Requant(s[k] + p.x, p.y)) & 0xFF) << (8 * k);
	}
	return r;
}

#if PARTS > 1
groupshared int Partial[(PARTS - 1) * T * PX * OC];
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
	const uint t = tid % T;
	const uint oc0 = gid.y * OC;
	const uint pixels = W * H, first = gid.x * (T * PX);

	uint base[PX];
	[unroll] for (uint k = 0; k < PX; k++)
	{
		const uint p = min(first + k * T + t, pixels - 1);
		const uint y = p / W, x = p - y * W;
		base[k] = STRIDE * (y * inWP + x);
	}

	int acc[PX][OC];
	[unroll] for (uint k = 0; k < PX; k++)
		[unroll] for (uint j = 0; j < OC; j++)
			acc[k][j] = 0;

	const uint blockStride = (inH + 2) * inWP;
	const uint b0 = (part % BSPLIT) * CBP;
	const uint wBase = (oc0 / 16) * (KSTEPS * 64) + (oc0 % 16) * 4 + b0 * 64;
	const uint tapBase = b0 * blockStride;
#define TAP_OFFSET(tap) (tapBase + (tap) / KS * inWP + (tap) % KS)

	// Batch i + 1's activations are loaded before batch i's dot products, each load pinned by a use after them (keep is
	// 0), see PortConvDot.comp
	const uint keep = W >> 31;
	uint4 xA[UNROLL][PX], xB[UNROLL][PX];
#define LOAD_X(b, tapOff, i) [unroll] for (uint u = 0; u < UNROLL; u++) [unroll] for (uint k = 0; k < PX; k++) \
	x##b[u][k] = In.Load4((base[k] + (tapOff) + ((i) * UNROLL + u) * blockStride) * 16);
#define PIN_X(b) [unroll] for (uint u = 0; u < UNROLL; u++) [unroll] for (uint k = 0; k < PX; k++) x##b[u][k].x ^= keep;
#define DOTS(b, tap, i) [unroll] for (uint u = 0; u < UNROLL; u++) [unroll] for (uint j = 0; j < OC; j++) \
	{ \
		const uint4 w4 = W4(wBase + ((tap) * CB + (i) * UNROLL + u) * 64, j); \
		[unroll] for (uint d = 0; d < 4; d++) \
			[unroll] for (uint k = 0; k < PX; k++) \
				acc[k][j] = dot4add_i8packed(x##b[u][k][d], w4[d], acc[k][j]); \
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

	const uint tap0 = (part / BSPLIT) * (TAPS / KSPLIT), tap1 = tap0 + TAPS / KSPLIT;
	LOAD_X(A, TAP_OFFSET(tap0), 0) PIN_X(A)
#ifndef LOOPS
#define LOOPS 0
#endif
#if LOOPS
	[loop] for (uint tap = tap0; tap < tap1 + keep; tap++) // how often isn't known when it's compiled, so it stays a loop
#else
	[loop] for (uint tap = tap0; tap < tap1; tap++)
#endif
	{
		const uint tapOff = TAP_OFFSET(tap), nextOff = TAP_OFFSET(min(tap + 1, tap1 - 1));
#if LOOPS > 1
		[loop] for (uint i = 0; i < BATCHES + keep; i++)
		{
			const bool more = i + 1 < BATCHES;
			const uint off = select(more, tapOff, nextOff), n = select(more, i + 1, 0u);
			LOAD_X(B, off, n)
			DOTS(A, tap, i)
			PIN_X(B)
			xA = xB;
		}
	}
#else
		[unroll] for (uint i = 0; i < BATCHES; i++)
			if (i % 2 == 0)
			{
				NEXT(B, i)
				DOTS(A, tap, i)
				PIN_X(B)
			}
			else
			{
				NEXT(A, i)
				DOTS(B, tap, i)
				PIN_X(A)
			}
#if BATCHES % 2
		xA = xB;
#endif
	}
#endif

#if PARTS > 1
	if (part > 0)
		[unroll] for (uint k = 0; k < PX; k++)
			[unroll] for (uint j = 0; j < OC; j++)
				Partial[(((part - 1) * OC + j) * PX + k) * T + t] = acc[k][j];
	GroupMemoryBarrierWithGroupSync();
	if (part > 0)
		return;
	[unroll] for (uint q = 0; q < PARTS - 1; q++)
		[unroll] for (uint k = 0; k < PX; k++)
			[unroll] for (uint j = 0; j < OC; j++)
				acc[k][j] += Partial[((q * OC + j) * PX + k) * T + t];
#endif

	[unroll] for (uint k = 0; k < PX; k++)
	{
		const uint p = first + k * T + t;
		if (p >= pixels)
			break;
		const uint y = p / W, x = p - y * W;
		const uint at = (y + 1) * WP + x + 1;
		[unroll] for (uint j = 0; j < OC; j += 16)
		{
			const uint oc = oc0 + j, cb = oc / 16;
			uint o[4];
			[unroll] for (uint q = 0; q < min(OC, 16) / 4; q++)
				o[q] = Pack4(acc[k][j + 4 * q], acc[k][j + 4 * q + 1], acc[k][j + 4 * q + 2], acc[k][j + 4 * q + 3], oc + 4 * q);
			const uint word = (cb * (H + 2) * WP + at) * 4 + (oc % 16) / 4;
			[unroll] for (uint q = 0; q < min(OC, 16) / 4; q++)
				Out.Store((word + q) * 4, o[q]);
		}
	}
}
