// The network port's fusion U-Net: an up layer's input (XeFG's 57376, 57372, 35852 compute it per tap), the conv
// (PortUNetConv.hlsl) then reads it as a plain tensor. Hi-res pixel (X, Y) of channel block cb =
// clamp(skip + (9 * near + far + 3 * (near-x far-y + far-x near-y)) / 16, 0, 127) per byte (signed bytes, C division),
// near = X / 2, far = near - 1 for even X and near + 1 for odd X (same for Y), low-res pixels outside read 0.
// Written to a free-layout buffer whose zero halo is XeFG's padding. SKIP_TEX: the skip is XeFG's texture (16 channels).
//
// QUAD 1: a thread makes the four hi-res pixels over one low-res pixel, which share its 3x3 neighbourhood, two bytes at a
// time: every other byte of a dword in the 16-bit halves of another, all + 128 so that nothing is negative and no half
// carries into the next. A third faster on RDNA4, but 40% slower on RDNA2 for the last up layer (RX 6700M).
// QUAD 0: a thread makes one hi-res pixel, byte by byte.

#if SKIP_TEX
#define RS "RootConstants(num32BitConstants=12, b0), UAV(u1), UAV(u2), UAV(u0), DescriptorTable(SRV(t2))"
Texture2D<uint4> SkipTex : register(t2); // XeFG's own SRV
#else
#define RS "RootConstants(num32BitConstants=12, b0), UAV(u1), UAV(u2), UAV(u0)"
#endif
RWByteAddressBuffer Low : register(u1);
RWByteAddressBuffer Skip : register(u2);
RWByteAddressBuffer Dst : register(u0);
// Hi-res W x H; buffers: output WP x HB, low-res lowWP x lowHB, skip skipWP x skipHB (rows / columns with the halo)
cbuffer Constants : register(b0) { uint W, H, WP, HB, lowWP, lowHB, skipWP, skipHB, pad0, pad1, pad2, pad3; };

#if QUAD
uint4 Even(uint4 v) { return v & 0x00FF00FF; }
uint4 Odd(uint4 v) { return (v >> 8) & 0x00FF00FF; }

struct Quad { uint4 sums[4]; };

// The four outputs' weighted sums + 2048 of one half of the bytes, h: the 3x3 low-res pixels, every byte + 128
Quad Sums(uint4 h[9])
{
	const uint4 near = h[4] * 9, top = near + h[1] * 3, bottom = near + h[7] * 3, left = h[3] * 3, right = h[5] * 3;
	Quad quad;
	quad.sums[0] = top + left + h[0];
	quad.sums[1] = top + right + h[2];
	quad.sums[2] = bottom + left + h[6];
	quad.sums[3] = bottom + right + h[8];
	return quad;
}

// Output bytes from their sums + 2048 (12 bits a half) and the skip's bytes + 128
uint4 Bytes(uint4 sum, uint4 skip)
{
	// / 16 towards zero: 15 more for a negative sum, whose bit 11 is clear under the 2048
	const uint4 negative = (~sum >> 11) & 0x00010001;
	// 256 + the value: bit 8 says it isn't negative, bit 7 that it's over 127
	const uint4 biased = (((sum + negative * 15) >> 4) & 0x00FF00FF) + skip;
	const uint4 positive = (biased >> 8) & 0x00010001, over = (biased >> 7) & 0x00010001;
	return (biased | (over * 127)) & 0x007F007F & (positive * 255);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const uint lowW = (W + 1) / 2, lowH = (H + 1) / 2;
	if (id.x >= lowW * lowH)
		return;
	const uint X = id.x % lowW, Y = id.x / lowW, cb = id.y;

	uint4 even[9], odd[9];
	[unroll] for (uint k = 0; k < 9; k++)
	{
		const uint4 v = Low.Load4(((cb * lowHB + Y + k / 3) * lowWP + X + k % 3) * 16) ^ 0x80808080;
		even[k] = Even(v), odd[k] = Odd(v);
	}
	const Quad evens = Sums(even), odds = Sums(odd);

	[unroll] for (uint q = 0; q < 4; q++)
	{
		const uint x = 2 * X + (q & 1), y = 2 * Y + (q >> 1);
		if (x < W && y < H)
		{
#if SKIP_TEX
			const uint4 skip = SkipTex.Load(int3(x, y, 0)) ^ 0x80808080;
#else
			const uint4 skip = Skip.Load4(((cb * skipHB + y + 1) * skipWP + x + 1) * 16) ^ 0x80808080;
#endif
			Dst.Store4(((cb * HB + y + 1) * WP + x + 1) * 16,
				Bytes(evens.sums[q], Even(skip)) | (Bytes(odds.sums[q], Odd(skip)) << 8));
		}
	}
}
#else
int4 Bytes(uint v) { return int4(int(v << 24) >> 24, int(v << 16) >> 24, int(v << 8) >> 24, int(v) >> 24); }

uint4 LowAt(uint cb, int x, int y) { return Low.Load4(((cb * lowHB + uint(y + 1)) * lowWP + uint(x + 1)) * 16); }

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= W * H)
		return;
	const uint X = id.x % W, Y = id.x / W, cb = id.y;
	const int nx = int(X / 2), ny = int(Y / 2), fx = X & 1 ? nx + 1 : nx - 1, fy = Y & 1 ? ny + 1 : ny - 1;
	const uint4 nn = LowAt(cb, nx, ny), ff = LowAt(cb, fx, fy), nf = LowAt(cb, nx, fy), fn = LowAt(cb, fx, ny);
#if SKIP_TEX
	const uint4 skip = SkipTex.Load(int3(X, Y, 0));
#else
	const uint4 skip = Skip.Load4(((cb * skipHB + Y + 1) * skipWP + X + 1) * 16);
#endif
	uint4 o;
	[unroll] for (uint k = 0; k < 4; k++)
	{
		const int4 v = (Bytes(nn[k]) * 9 + Bytes(ff[k]) + (Bytes(nf[k]) + Bytes(fn[k])) * 3) / 16;
		const uint4 u = uint4(clamp(Bytes(skip[k]) + v, 0, 127));
		o[k] = u.x | (u.y << 8) | (u.z << 16) | (u.w << 24);
	}
	Dst.Store4(((cb * HB + Y + 1) * WP + X + 1) * 16, o);
}
#endif
