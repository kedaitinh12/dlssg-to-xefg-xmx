// SPDX-License-Identifier: GPL-3.0-or-later
// From dlssg-to-xefg (src/shaders/XeFGLastLayer.hlsl, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.
// The last layer of XeFG's fusion U-Net for model 17, where it's a part of the CM kernel that also blends the frame. For the dll's
// own blend (SharpBlend.hlsl's BUFFER), which takes that kernel's place: the bytes model 18's last layer gives (its second 35852).
//
// A half size pixel's input u is the stem's features plus the layer before at a quarter of the size, scaled up, and 0 outside the
// picture. The output is a 3x3 convolution of 16 channels over it. A group makes the input of its pixels and their neighbours
// first, so that each is made once or twice instead of nine times.
//
// Both inputs have a border of one pixel, which is read as it is: XeFG keeps zeros there

cbuffer Constants : register(b0)
{
	uint2 size; // of the picture, half of the output's
	uint skipWidth, lowWidth; // the inputs' rows with the border, in pixels
	uint2 tile; // see Offset
};

ByteAddressBuffer low : register(t0); // signed bytes, 16 a pixel
ByteAddressBuffer skip : register(t1);
ByteAddressBuffer weights : register(t2);
ByteAddressBuffer scales : register(t3);
ByteAddressBuffer biases : register(t4);
RWByteAddressBuffer output : register(u0); // 16 bytes a pixel, rows of size.x

#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), UAV(u0)"

#include "XeFGCmWeights.hlsli"

static const int Group = 8, Side = Group + 2;
groupshared uint4 inputs[Side * Side];

int4 Bytes(uint v) { return int4(v << 24, v << 16, v << 8, v) >> 24; }
uint4 Low(int2 p) { return low.Load4((lowWidth * uint(p.y + 1) + uint(p.x + 1)) << 4); }

uint4 Input(int2 p)
{
	if (any(p < 0) || any(p >= int2(size)))
		return 0;

	const int2 near = p >> 1, far = near + (p & 1) * 2 - 1;
	const uint4 nn = Low(near), ff = Low(far), nf = Low(int2(near.x, far.y)), fn = Low(int2(far.x, near.y));
	const uint4 own = skip.Load4((skipWidth * uint(p.y + 1) + uint(p.x + 1)) << 4);
	uint4 result;

	[unroll] for (uint k = 0; k < 4; k++)
	{
		const int4 up = (Bytes(nn[k]) * 9 + Bytes(ff[k]) + (Bytes(nf[k]) + Bytes(fn[k])) * 3) / 16;
		const uint4 v = uint4(clamp(Bytes(own[k]) + up, 0, 127));
		result[k] = v.x | v.y << 8 | v.z << 16 | v.w << 24;
	}

	return result;
}

[RootSignature(RS)]
[numthreads(Group, Group, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint index : SV_GroupIndex)
{
	const int2 first = int2(group.xy) * Group - 1;

	inputs[index] = Input(first + int2(index % Side, index / Side));

	if (index + Group * Group < Side * Side)
	{
		const uint more = index + Group * Group;
		inputs[more] = Input(first + int2(more % Side, more / Side));
	}

	GroupMemoryBarrierWithGroupSync();

	if (any(id.xy >= size))
		return;

	int4 sums[4] = { (int4)0, (int4)0, (int4)0, (int4)0 };
	uint o;

	[unroll] for (uint tap = 0; tap < 9; tap++)
	{
		const uint4 u = inputs[Side * (local.y + tap / 3) + local.x + tap % 3];

		[unroll] for (uint g = 0; g < 4; g++)
			[unroll] for (o = 0; o < 4; o++)
			{
				const uint4 w = weights.Load4(Offset(tap, g, o, tile));
				sums[o] = int4(dot4add_i8packed(u[g], w.x, sums[o].x), dot4add_i8packed(u[g], w.y, sums[o].y),
					dot4add_i8packed(u[g], w.z, sums[o].z), dot4add_i8packed(u[g], w.w, sums[o].w));
			}
	}

	uint4 bytes;

	[unroll] for (o = 0; o < 4; o++)
	{
		const uint4 v = uint4(clamp(int4(asfloat(scales.Load4(o << 4)) * float4(sums[o]) + asfloat(biases.Load4(o << 4))), 0, 127));
		bytes[o] = v.x | v.y << 8 | v.z << 16 | v.w << 24;
	}

	output.Store4((size.x * id.y + id.x) << 4, bytes);
}
