// The U-Net's two ends on the CUDA path (PortCuda.cu): XeFG's input and output textures (R32G32B32A32_UINT, 16
// channels) are reached through XeFG's own descriptors, which a CUDA kernel can't take, so the convs read and write
// buffers and these copy.
//
// KIND 0: XeFG's input texture -> the first conv's input, a pixel-major tensor ((y + 1) * WP + x + 1) * 16 with the
//   channels in order: every dword + 0x80808080 as XeFG's 47728 reads it, and a halo of the texels around the image as
//   that shader would read them (0 outside the texture, so -128 after the add): one pixel left and top, two right,
//   three below, which is as far as the pooling conv's positions reach.
// KIND 1: the last conv's output, the same kind of tensor with channel c stored at byte 2 * (c % 8) + c / 8
//   (PortCudaLayout.h StoragePos), -> XeFG's output texture.

#ifndef KIND
#define KIND 0
#endif

// W x H: the image; WP: the tensor's pixels per row
cbuffer Constants : register(b0) { uint W, H, WP, pad0; };

#if KIND == 0

#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0)), UAV(u0)"
Texture2D<uint4> InTex : register(t0);
RWByteAddressBuffer Out : register(u0);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= W + 3 || id.y >= H + 4)
		return;
	Out.Store4((id.y * WP + id.x) * 16, InTex.Load(int3(int2(id.xy) - 1, 0)) + 0x80808080u);
}

#else

#define RS "RootConstants(num32BitConstants=4, b0), UAV(u1), DescriptorTable(UAV(u0))"
RWByteAddressBuffer In : register(u1);
RWTexture2D<uint4> OutTex : register(u0);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= W || id.y >= H)
		return;
	const uint4 stored = In.Load4(((id.y + 1) * WP + id.x + 1) * 16);
	uint4 texel = 0;
	[unroll] for (uint c = 0; c < 16; c++)
	{
		const uint at = 2 * (c % 8) + c / 8;
		texel[c / 4] |= ((stored[at / 4] >> (8 * (at % 4))) & 0xFF) << (8 * (c % 4));
	}
	OutTex[id.xy] = texel;
}

#endif
