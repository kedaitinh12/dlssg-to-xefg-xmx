// The network port's fusion U-Net: an up layer's input (XeFG's 57376, 57372, 35852 compute it per tap), the conv
// (PortUNetConv.hlsl) then reads it as a plain tensor. Hi-res pixel (X, Y) of channel block cb =
// clamp(skip + (9 * near + far + 3 * (near-x far-y + far-x near-y)) / 16, 0, 127) per byte (signed bytes, C division),
// near = X / 2, far = near - 1 for even X and near + 1 for odd X (same for Y), low-res pixels outside read 0.
// Written to a free-layout buffer whose zero halo is XeFG's padding. SKIP_TEX: the skip is XeFG's texture (16 channels).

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
