// The network port's coarse flow net ends and its weight repacking (the 3x3 convs between are PortConv.hlsl). XeFG's
// own resources are read and written through its descriptors (single-descriptor tables pointed at XeFG's handles), the
// port's buffers through root views.
// KIND 0: XeFG's 6468, stride-2 3x3 conv of the R8G8 features plus the t byte -> 128 channels, free layout out.
// KIND 3: XeFG's 6972, 1x1 head on (A + B) -> 20 channels, written to XeFG's 2x pixel-shuffle buffer.
// KIND 10..17: XeFG's weights, biases and scales -> the port's layouts (once per context), also those of the
// refinement flow net (PortRefine.hlsl, 15) and the fusion U-Net (PortUNetConv.hlsl, 16, 17).

#if KIND == 0

#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0)), SRV(t2), SRV(t3), UAV(u0)"
Texture2D<int2> Features : register(t0);
ByteAddressBuffer Wt : register(t2);     // [oc][tap] dwords of (r, g, t, 0) weights
ByteAddressBuffer Params : register(t3); // int2 (bias, negative scale) per oc
RWByteAddressBuffer Out : register(u0);

// Output OW x OH in a free-layout buffer WP pixels wide; input features inW x inH, sampled at
// (2x - 1 + dx - ox, 2y - 1 + dy - oy), zero outside; t = int(t * 127)
cbuffer Constants : register(b0) { uint OW, OH, WP, posScale, shifts, inW, inH; int ox, oy; uint t, clampV, pad0; };

int Requant(int v, int negScale)
{
	v = clamp(v, -int(clampV), int(clampV) - 1);
	uint shiftPos = shifts & 31, shiftNeg = (shifts >> 8) & 31;
	int roundPos = int(1u << ((shifts + 31) & 31)), roundNeg = int(1u << (((shifts >> 8) + 31) & 31));
	int r = ((int(posScale) * max(v, 0) + roundPos) >> shiftPos) + ((min(v, 0) * negScale + roundNeg) >> shiftNeg);
	return clamp(r, -128, 127);
}

// One thread per output pixel and block of 16 channels
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= OW * OH)
		return;
	const uint x = id.x % OW, y = id.x / OW, cb = id.y;
	uint v[9];
	[unroll] for (uint tap = 0; tap < 9; tap++)
	{
		const int X = int(2 * x) - 1 + int(tap % 3) - ox, Y = int(2 * y) - 1 + int(tap / 3) - oy;
		const int2 f = X >= 0 && X < int(inW) && Y >= 0 && Y < int(inH) ? Features.Load(int3(X, Y, 0)) : 0;
		v[tap] = X >= 0 && X < int(inW) && Y >= 0 && Y < int(inH) ?
			(uint(f.x) & 0xFF) | ((uint(f.y) & 0xFF) << 8) | ((t & 0xFF) << 16) : 0;
	}
	uint4 o = 0;
	[unroll] for (uint k = 0; k < 16; k++)
	{
		const uint oc = cb * 16 + k;
		const int2 p = asint(Params.Load2(oc * 8));
		int s = p.x;
		[unroll] for (uint tap = 0; tap < 9; tap++)
			s = dot4add_i8packed(v[tap], Wt.Load((oc * 9 + tap) * 4), s);
		o[k / 4] |= (uint(Requant(s, p.y)) & 0xFF) << (8 * (k % 4));
	}
	Out.Store4(((cb * (OH + 2) + y + 1) * WP + x + 1) * 16, o);
}

#elif KIND == 3

#define RS "RootConstants(num32BitConstants=12, b0), UAV(u1), UAV(u2), SRV(t2), SRV(t3), DescriptorTable(UAV(u0))"
RWByteAddressBuffer A : register(u1);
RWByteAddressBuffer B : register(u2);
ByteAddressBuffer Wt : register(t2);     // [j][56] dwords
ByteAddressBuffer Params : register(t3); // int bias per j
RWByteAddressBuffer Out : register(u0);  // XeFG's flow buffer

// A, B: free-layout 224-channel tensors OW x OH (buffers WPa / WPb wide); output cells of 8 bytes in a gw-wide grid.
// XeFG fills gw / 2 x OH input pixels, the ones right of the image from its zero padding
cbuffer Constants : register(b0) { uint OW, OH, gw, scale, shift, WPa, WPb, clampV, pad0, pad1, pad2, pad3; };

groupshared uint R[32];

// One wave per input pixel, lane j < 20 computes output j
[RootSignature(RS)]
[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID, uint lane : SV_GroupIndex)
{
	const uint x = gid.x % (gw / 2), y = gid.x / (gw / 2), j = min(lane, 19);
	int s = asint(Params.Load(j * 4));
	[unroll] for (uint cb = 0; cb < 14; cb++)
	{
		const uint4 a = A.Load4(((cb * (OH + 2) + y + 1) * WPa + x + 1) * 16);
		const uint4 b = B.Load4(((cb * (OH + 2) + y + 1) * WPb + x + 1) * 16);
		const uint4 w = Wt.Load4((j * 56 + cb * 4) * 4);
		[unroll] for (uint k = 0; k < 4; k++)
			s = dot4add_i8packed(b[k], w[k], dot4add_i8packed(a[k], w[k], s));
	}
	s = clamp(s, -int(clampV), int(clampV) - 1);
	R[lane] = uint(clamp((s * int(scale) + int(1u << ((shift + 31) & 31))) >> (shift & 31), -128, 127)) & 0xFF;
	GroupMemoryBarrierWithGroupSync();
	if (lane < 4)
	{
		const uint d0 = R[lane] | (R[4 + lane] << 8) | (R[8 + lane] << 16) | (R[12 + lane] << 24);
		Out.Store2((((2 * y + lane / 2) * gw) + 2 * x + lane % 2) * 8, uint2(d0, R[16 + lane]));
	}
}

#elif KIND >= 10 && KIND <= 17

// Repacking: t0 / t1 are XeFG's structured buffers as its own shaders bind them, u0 the port's buffer, count threads
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), UAV(u0)"
cbuffer Constants : register(b0) { uint count, cout, chunks, group; };
RWByteAddressBuffer Out : register(u0);
#if KIND == 13
StructuredBuffer<uint> Src : register(t0);
#else
StructuredBuffer<uint4> Src : register(t0);
#endif
StructuredBuffer<uint4> Src2 : register(t1);

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const uint i = id.x;
	if (i >= count)
		return;
#if KIND == 10
	// 6468: [oc][tap] dwords from uint4 w[z * 18 + half * 9 + tap].(oc % 4), oc = z * 8 + half * 4 + oc % 4
	const uint oc = i / 9, tap = i % 9;
	Out.Store(i * 4, Src[(oc / 8) * 18 + ((oc % 8) / 4) * 9 + tap][oc % 4]);
#elif KIND == 11
	// 3x3 convs: 256-byte tiles [oc / 16][tap][ic / 16][16 oc][16 ic] from uint4 w[((oc / group) * chunks + chunk) *
	// group * 9 + ((oc % group) / 4) * 36 + tap * 4 + dword].(oc % 4), 4 ic bytes per dword; group: output channels
	// per group of XeFG's layout (8 coarse net, 16 refinement net)
	const uint dw = i % 4, ocLow = (i / 4) % 16, chunk = (i / 64) % chunks, tap = (i / (64 * chunks)) % 9;
	const uint oc = (i / (64 * chunks * 9)) * 16 + ocLow;
	Out.Store(i * 4, Src[((oc / group) * chunks + chunk) * group * 9 + ((oc % group) / 4) * 36 + tap * 4 + dw][oc % 4]);
#elif KIND == 12
	// int2 (bias, negative scale) per oc from two int4 buffers
	Out.Store2(i * 8, uint2(Src[i / 4][i % 4], Src2[i / 4][i % 4]));
#elif KIND == 13
	// 6972: [j][56] dwords from w[k * 20 + j]
	Out.Store(i * 4, Src[(i % 56) * 20 + i / 56]);
#elif KIND == 14
	// 6972's bias, one int per output
	Out.Store(i * 4, Src[i / 4][i % 4]);
#elif KIND == 15
	// 16432: [oc][10 taps][2] dwords of input bytes dword * 4 .. + 3 of (features, flow, t), tap 9 zero
	const uint dw = i % 2, tap = (i / 2) % 10, oc = i / 20;
	Out.Store(i * 4, tap < 9 ? Src[(oc / 16) * 72 + ((oc % 16) / 4) * 18 + tap * 2 + dw][oc % 4] : 0);
#elif KIND == 16
	// U-Net 3x3 convs (chunks: input channels): 256-byte tiles [oc / 16][tap][ic / 16][16 oc][16 ic] from uint4
	// w[((os * ISL + is) * 9 + tap) * 16 + d * 4 + og].(oc % 4), holding input channels is * 16 + d * 4 .. + 3 of output
	// channel os * 16 + og * 4 + oc % 4
	const uint isl = chunks / 16, tile = i / 64, ocl = (i % 64) / 4, d = i % 4;
	const uint os = tile / (9 * isl), tap = (tile / isl) % 9, is = tile % isl;
	Out.Store(i * 4, Src[((os * isl + is) * 9 + tap) * 16 + d * 4 + ocl / 4][ocl % 4]);
#elif KIND == 17
	// U-Net scale then bias, one float per oc each
	Out.Store(i * 4, i < cout ? Src[i / 4][i % 4] : Src2[(i - cout) / 4][(i - cout) % 4]);
#endif
}

#elif KIND == 18
// In-game XEFG_NATIVE_CHAIN_VERIFY=1 helper: snapshot XeFG's RWTexture2D<uint4> OutTex into a linear RWByteAddressBuffer.
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(UAV(u3)), UAV(u0)"
cbuffer Constants : register(b0) { uint W, H, pad0, pad1; };
RWTexture2D<uint4> OutTex : register(u3);
RWByteAddressBuffer Snap : register(u0);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= W || id.y >= H)
		return;
	Snap.Store4((id.y * W + id.x) * 16u, OutTex[id.xy]);
}

#elif KIND == 19
// In-game XEFG_NATIVE_CHAIN_VERIFY=1 helper: byte-for-byte compare XeFG's OutTex (chain output) vs Snap (per-layer reference).
// Result buffer (64 bytes, zeroed before dispatch):
//   [0]=mismatchPixels, [1]=mismatchBytes, [2]=firstRecordedFlag, [3]=firstX, [4]=firstY,
//   [5..8]=ref uint4, [9..12]=cand uint4, [14]=completedPixels (equals W*H when all threads finished).
#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(UAV(u3)), UAV(u0), UAV(u1)"
cbuffer Constants : register(b0) { uint W, H, pad0, pad1; };
RWTexture2D<uint4> OutTex : register(u3);
RWByteAddressBuffer Snap : register(u0);
RWByteAddressBuffer Result : register(u1);

groupshared uint gsDone;

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gidx : SV_GroupIndex)
{
	if (gidx == 0u)
		gsDone = 0u;
	GroupMemoryBarrierWithGroupSync();

	if (id.x < W && id.y < H)
	{
		const uint4 refV = Snap.Load4((id.y * W + id.x) * 16u);
		const uint4 candV = OutTex[id.xy];
		uint diffBytes = 0u;
		[unroll] for (uint w = 0u; w < 4u; ++w)
		{
			const uint x = refV[w] ^ candV[w];
			if (x != 0u)
			{
				diffBytes += ((x & 0x000000FFu) != 0u ? 1u : 0u)
				           + ((x & 0x0000FF00u) != 0u ? 1u : 0u)
				           + ((x & 0x00FF0000u) != 0u ? 1u : 0u)
				           + ((x & 0xFF000000u) != 0u ? 1u : 0u);
			}
		}
		if (diffBytes != 0u)
		{
			Result.InterlockedAdd(0u, 1u);
			Result.InterlockedAdd(4u, diffBytes);
			uint prev = 0u;
			Result.InterlockedCompareExchange(8u, 0u, 1u, prev);
			if (prev == 0u)
			{
				Result.Store(12u, id.x);
				Result.Store(16u, id.y);
				Result.Store4(20u, refV);
				Result.Store4(36u, candV);
			}
		}
		InterlockedAdd(gsDone, 1u);
	}
	GroupMemoryBarrierWithGroupSync();
	if (gidx == 0u && gsDone != 0u)
		Result.InterlockedAdd(56u, gsDone);
}

#endif
