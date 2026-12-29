// SPDX-License-Identifier: GPL-3.0-or-later
// PortTensorSums.comp (Vulkan's) for DX12: two sums over what a layer wrote, for Dp4aNetworkPort.cpp's trial of the faster kernels. Two kernels that
// wrote the same bytes have the same sums. Only the picture counts, not what a kernel leaves in the rows and columns around it.
// TEX: the U-Net's last layer, which writes XeFG's texture. Its table is the one that the layer has, and the sums are at root parameter 1 then

#ifndef TEX
#define TEX 0
#endif

#if TEX
#define RS "RootConstants(num32BitConstants=12, b0), UAV(u0), DescriptorTable(UAV(u1))"
#else
#define RS "RootConstants(num32BitConstants=12, b0), UAV(u1), UAV(u0)"
#endif

// at: where this layer's four numbers are. spoil: leave other bytes behind, so that a kernel that writes nothing is found the next time
cbuffer Constants : register(b0) { uint W, H, WP, HB, at, spoil; };

RWByteAddressBuffer Sums : register(u0);
#if TEX
RWTexture2D<uint4> Tex : register(u1); // XeFG's own view
#else
RWByteAddressBuffer Tensor : register(u1);
#endif

uint Mix(uint v)
{
	v = (v ^ (v >> 16)) * 0x7FEB352Du;
	v = (v ^ (v >> 15)) * 0x846CA68Bu;
	return v ^ (v >> 16);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID)
{
	const uint i = id.x, cb = group.y;
	if (i >= W * H)
		return;
	const uint x = i % W, y = i / W;
#if TEX
	const uint4 v = Tex[uint2(x, y)];
#else
	const uint place = ((cb * HB + y + 1) * WP + x + 1) * 16;
	const uint4 v = Tensor.Load4(place);
#endif
	uint first = 0, second = 0;
	[unroll] for (uint k = 0; k < 4; k++)
	{
		const uint where = Mix((cb * W * H + i) * 4 + k + 1);
		first += Mix(v[k] ^ where);
		second += Mix(v[k] * 0x9E3779B1u + where);
	}
	Sums.InterlockedAdd(at * 4, first);
	Sums.InterlockedAdd(at * 4 + 4, second);
	Sums.InterlockedAdd(at * 4 + 8, 1u);
#if !TEX
	if (spoil != 0)
		Tensor.Store4(place, ~v);
#endif
}
