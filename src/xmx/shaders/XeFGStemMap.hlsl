// SPDX-License-Identifier: GPL-3.0-or-later
// From dlssg-to-xefg (src/shaders/XeFGStemMap.hlsl, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.
// XeFG's stem, the pass between its flows and its fusion network: for every generated pixel the two real frames warped
// along the optical flow and along the game's motion vectors, and from those and the unwarped frames the network's input,
// a 1x1 convolution over the 4 x 20 values of a 2x2 quad. This one gives the bits XeFG's gives, but goes by the motion map
// (XeFGMotionMap.hlsl), and without the textures the warps are stored in, for the blend that takes its own (SharpBlend.hlsl's
// MAP). One for every output and depth.
//
// Written so that the GPU waits for memory as few times as it can: a quad's reads are asked for together, first all that
// say where to sample, then the colors in two halves, so that they aren't all in registers at once.
//
// WHOLE, GROUPED: see XeFGWarps.hlsli
// BUFFER 1: model 17's, whose CM kernels take the features from a buffer: a pixel's 16 bytes one after another, with a border of
// one pixel that the threads past the picture write. XeFG's view of the flows is one of single bytes there, so they come by
// their address

#ifndef BUFFER
#define BUFFER 0
#endif

#include "XeFGStemConstants.hlsli"
cbuffer Weights : register(b2) { uint4 weights[80]; };
cbuffer Scales : register(b3) { float4 scales[4]; };
cbuffer Biases : register(b4) { float4 biases[4]; };

SamplerState linearClamp : register(s0);
ByteAddressBuffer flows : register(t0); // to the previous frame and to the next, half floats
Texture2D<float4> previous : register(t2);
Texture2D<float4> next : register(t3);
Texture2D<float2> vectors : register(t4);
Texture2D<float> dither : register(t6);
#if BUFFER
RWByteAddressBuffer features : register(u0);
#define FLOWS "SRV(t0), "
#else
RWTexture2DArray<uint4> features : register(u0);
#define FLOWS TABLE(SRV(t0))
#endif
RWByteAddressBuffer map : register(u1);

#define TABLE(r) "DescriptorTable(" #r "), "
#define RS "RootConstants(num32BitConstants=51, b6), " FLOWS TABLE(SRV(t2)) TABLE(SRV(t3)) TABLE(SRV(t4)) \
	TABLE(SRV(t6)) TABLE(CBV(b2)) TABLE(CBV(b3)) TABLE(CBV(b4)) TABLE(UAV(u0)) "UAV(u1), " \
	"StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, " \
	"addressV=TEXTURE_ADDRESS_CLAMP, addressW=TEXTURE_ADDRESS_CLAMP)"

#include "XeFGWarps.hlsli"

// HDR10's curve to gamma 2.2, 1 at 350 nits
float3 FromPq(float3 v)
{
	const float3 e = exp2(log2(v) * 0.012683313);
	return min(exp2(log2(max(e + -0.8359375, 0.0) / (18.8515625 - e * 18.6875)) * 2.85336113) * 4.58973074, 1.0);
}

// at: in half size pixels
#if BUFFER
void Store(uint2 at, uint4 bytes)
{
	// The last column and row are the ones before the first
	const uint2 cell = (at + 1) % clearTo;
	features.Store4((clearTo.x * cell.y + cell.x) << 4, bytes);
}
#else
#define Store(at, bytes) features[uint3(at, 0)] = bytes
#endif

static uint4 sums[4];

// A word of the network's input, value k of the quad's pixels, a byte each with its top bit the other way round
void Add(uint k, uint bytes)
{
	[unroll] for (uint r = 0; r < 4; r++)
	{
		const uint4 w = weights[4 * k + r];
		sums[r] = uint4(dot4add_i8packed(bytes, w.x, sums[r].x), dot4add_i8packed(bytes, w.y, sums[r].y),
			dot4add_i8packed(bytes, w.z, sums[r].z), dot4add_i8packed(bytes, w.w, sums[r].w));
	}
}

// Three of them, the quad's colors
void AddColors(uint k, float3 colors[4])
{
	uint i;

	[branch] if (pq == 1)
		[unroll] for (i = 0; i < 4; i++)
			colors[i] = FromPq(colors[i]);

	uint3 bytes = 0x80808080u;
	[unroll] for (i = 0; i < 4; i++)
		bytes ^= uint3(saturate(colors[i]) * 255.0) << (8 * i);

	Add(k, bytes.r);
	Add(k + 1, bytes.g);
	Add(k + 2, bytes.b);
}

[RootSignature(RS)]
[numthreads(8, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if ((id.x >= clearFrom.x && id.x < clearTo.x) || (id.y >= clearFrom.y && id.y < clearTo.y))
	{
		Store(id.xy, 0);
		return;
	}

	if (any(id.xy >= clearTo))
		return;

	const uint2 corner = id.xy << 1;
	uint i, r;
	float2 motions[4];
	const uint found = Picked(corner, motions);

	[unroll] for (r = 0; r < 4; r++)
		sums[r] = 0;

	{
		float3 still0[4], still1[4], flow0[4], flow1[4];

		[unroll] for (i = 0; i < 4; i++)
		{
			const uint2 p = corner | uint2(i & 1, i >> 1);
			still0[i] = previous.Load(int3(previousBase + p, 0)).rgb;
			still1[i] = next.Load(int3(nextBase + p, 0)).rgb;
		}

		AlongFlow(corner, flow0, flow1);
		AddColors(13, still0);
		AddColors(16, still1);
		AddColors(6, flow0);
		AddColors(9, flow1);
	}

	float3 moved0[4], moved1[4];
	AlongVectors(corner, motions, moved0, moved1);

	// XeFG leaves these black past an odd size
	[branch] if (any(size & 1))
		[unroll] for (i = 0; i < 4; i++)
			if (any((corner | uint2(i & 1, i >> 1)) >= size))
				moved0[i] = moved1[i] = 0;

	AddColors(0, moved0);
	AddColors(3, moved1);
	Add(12, found ^ 0x80808080u);
	Add(19, 0x80808080u);

	uint4 output;

	[unroll] for (r = 0; r < 4; r++)
	{
		const uint4 v = uint4(clamp(int4(scales[r] * float4(int4(sums[r])) + biases[r]), 0, 127));
		output[r] = v.x | v.y << 8 | v.z << 16 | v.w << 24;
	}

	Store(id.xy, output);
}
