// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from upstream dlssg-to-xefg (https://github.com/Michau/dlssg-to-xefg, GPL-3.0), see NOTICE.md.
// Depth and motion vectors at half the size per axis, the way a game with an upscaler hands them to XeFG: one pixel
// of each 2x2 block, with its motion vector, never a mix of two.
//
// XeFG's motion vector splat and its stem's reads then cover a quarter of the pixels. The vectors keep their unit,
// the caller halves XeFG's motion vector scale.
//
// Which pixel: XeFG widens whatever is in front by itself, a cell around in its stem, and a cell is two output pixels
// at this size. So a block with an edge in it gives its farthest pixel, which takes the object back by a pixel there.
// That would take away what is only a pixel or two wide, so a block keeps its nearest pixel where no block around it
// is all in front: where the object has no inside next to the block.

#define RS "RootConstants(num32BitConstants=7, b0), DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0, numDescriptors=2))"

cbuffer Constants : register(b0)
{
	uint2 depthBase; // top left of the valid region in each source
	uint2 vectorBase;
	uint2 size;      // of that region, the same in both
	uint inverted;   // depth 1 is near
};

Texture2D<float> depths : register(t0);
Texture2D<float2> vectors : register(t1);
RWTexture2D<float> halfDepths : register(u0);
RWTexture2D<float2> halfVectors : register(u1);

// Pixel k of a block, the last column and row of an odd size stand for their whole block
uint2 Pixel(uint2 block, uint k)
{
	return min(block * 2 + uint2(k & 1, k >> 1), size - 1);
}

// Depth with smaller values nearer, whichever way the buffer goes
float Distance(uint2 pixel)
{
	const float depth = depths.Load(int3(pixel + depthBase, 0));
	return inverted ? -depth : depth;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy * 2 >= size))
		return;

	const uint2 blocks = (size + 1) / 2;
	uint2 nearest = Pixel(id.xy, 0), farthest = nearest;
	float near = Distance(nearest), far = near;

	for (uint k = 1; k < 4; k++)
	{
		const uint2 p = Pixel(id.xy, k);
		const float d = Distance(p);

		if (d < near)
		{
			near = d;
			nearest = p;
		}

		if (d >= far)
		{
			far = d;
			farthest = p;
		}
	}

	uint2 pick = nearest;

	if (near != far)
	{
		const float middle = (near + far) * 0.5;

		for (uint n = 0; n < 9 && all(pick == nearest); n++)
		{
			const int2 block = int2(id.xy) + int2(n % 3, n / 3) - 1;

			if (n == 4 || block.x < 0 || block.y < 0 || uint(block.x) >= blocks.x || uint(block.y) >= blocks.y)
				continue;

			float blockFar = Distance(Pixel(block, 0));

			for (uint j = 1; j < 4; j++)
				blockFar = max(blockFar, Distance(Pixel(block, j)));

			if (blockFar < middle)
				pick = farthest;
		}
	}

	halfDepths[id.xy] = depths.Load(int3(pick + depthBase, 0));
	halfVectors[id.xy] = vectors.Load(int3(pick + vectorBase, 0));
}
