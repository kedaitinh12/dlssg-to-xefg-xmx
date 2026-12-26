// SPDX-License-Identifier: GPL-3.0-or-later
// From Delta-FG (Valarck82, xefg/kernels/DeltaUNetDown.hlsl, build 28 and 32, GPL-3.0). The fusion U-Net at a smaller size, its input: XeFG's input
// texture (W x H, 16 channels, bytes 0 .. 127) becomes two of the port's tensors of dstW x dstH (one 16-channel block, rows of WP pixels, HB rows, a pixel at
// (y + 1) * WP + x + 1, 16 bytes each):
//   In, read by layer 0 as PortUNetConvDot.hlsl with IN_TEX reads the texture: each dword + 0x80808080, the halo 0x80808080 (what it has out of bounds), so
//   that the kernel with IN_TEX 0 gives what IN_TEX 1 would on the smaller texture;
//   Skip, read by the last up layer as SKIP_TEX reads the texture (as it is, halo 0).
// Each pixel is the area average of the texels that it covers. A group makes 8 x 8 pixels, all 3 x 3 texels are loaded before the sums.
// Dispatch: (ceil(WP / 8), ceil(HB / 8), 1). Root parameters 1 and 2 are the two tensors, 3 isn't used, 4 is XeFG's table with the texture.

#define RS "RootConstants(num32BitConstants=12, b0), UAV(u1), UAV(u2), UAV(u0), DescriptorTable(SRV(t2))"

cbuffer Constants : register(b0) { uint W, H, dstW, dstH, WP, HB; };

RWByteAddressBuffer In : register(u1);
RWByteAddressBuffer Skip : register(u2);
Texture2D<uint4> Src : register(t2); // XeFG's own SRV

// GLSL's unpackUnorm4x8 and packUnorm4x8
float4 Unpack(uint v)
{
	return float4(v & 0xffu, (v >> 8) & 0xffu, (v >> 16) & 0xffu, v >> 24) / 255.0;
}

uint Pack(float4 c)
{
	const uint4 b = uint4(round(saturate(c) * 255.0));
	return b.x | (b.y << 8) | (b.z << 16) | (b.w << 24);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint lane : SV_GroupIndex)
{
	const uint2 p = group.xy * 8 + uint2(lane & 7, lane >> 3);
	if (p.x >= WP || p.y >= HB)
		return;
	const uint i = p.y * WP + p.x;
	const int x = int(p.x) - 1, y = int(p.y) - 1;
	if (x < 0 || y < 0 || x >= int(dstW) || y >= int(dstH))
	{
		In.Store4(i * 16, uint4(0x80808080u, 0x80808080u, 0x80808080u, 0x80808080u));
		Skip.Store4(i * 16, uint4(0u, 0u, 0u, 0u));
		return;
	}

	// The texels under [a, b), at most 3 per axis (scale up to 2). One outside weighs exactly 0 and adds exactly 0
	const float2 scale = float2(W, H) / float2(dstW, dstH);
	const float2 a = float2(x, y) * scale, b = a + scale;
	const int2 first = int2(floor(a)), last = int2(W, H) - 1;
	uint4 t[3][3];
	[unroll] for (int ly = 0; ly < 3; ly++)
		[unroll] for (int lx = 0; lx < 3; lx++)
			t[ly][lx] = Src.Load(int3(clamp(first + int2(lx, ly), int2(0, 0), last), 0));

	float4 sum[4] = { float4(0.0, 0.0, 0.0, 0.0), float4(0.0, 0.0, 0.0, 0.0), float4(0.0, 0.0, 0.0, 0.0),
		float4(0.0, 0.0, 0.0, 0.0) };
	float total = 0.0;
	[unroll] for (int dy = 0; dy < 3; dy++)
	{
		const float wy = max(0.0, min(b.y, float(first.y + dy + 1)) - max(a.y, float(first.y + dy)));
		[unroll] for (int dx = 0; dx < 3; dx++)
		{
			const float w = wy * max(0.0, min(b.x, float(first.x + dx + 1)) - max(a.x, float(first.x + dx)));
			[unroll] for (uint k = 0; k < 4; k++)
				sum[k] += w * Unpack(t[dy][dx][k]);
			total += w;
		}
	}

	uint4 o;
	[unroll] for (uint k = 0; k < 4; k++)
		o[k] = Pack(sum[k] / total);
	Skip.Store4(i * 16, o);
	In.Store4(i * 16, o + 0x80808080u);
}
