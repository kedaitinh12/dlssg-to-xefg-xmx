// Depth and motion vectors at half the output's size per axis, from ones between that and the output's size, the way a
// game with an upscaler hands them to XeFG: one pixel of each block, with its motion vector, never a mix of two.
//
// A block is what one pixel of the result covers: 2x2 pixels of a source of the output's size, one or two per axis of
// a smaller one. Every source pixel is in exactly one block, the one its center is in.
//
// XeFG's motion vector splat and its stem's reads then cover a quarter of the output's pixels. The vectors keep their
// unit, the caller scales XeFG's motion vector scale.
//
// Which pixel: XeFG widens whatever is in front by itself, a cell around in its stem, and a cell is two output pixels
// at this size. So a block with an edge in it gives its farthest pixel, which takes the object back by a pixel there.
// That would take away what is only a pixel or two wide, so a block keeps its nearest pixel where no block around it
// is all in front: where the object has no inside next to the block.
//
// quarters, for a source of the output's size: a block with an edge in it always gives its nearest pixel, and the lowest four
// bits of its depth say which of its pixels are of another surface. XeFGSplatPadded.hlsl moves the others, a quarter of a
// cell each, and XeFGMotionMap.hlsl gives every quarter a vector of its own, so edges are a pixel exact as at full size.

// UINT 1: the depth is a texture of integers that are the bits of its floats
// GROUPED 1: the same result, a thread group reads each block's farthest pixel once for all of the blocks around it
#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0, numDescriptors=2))"

cbuffer Constants : register(b0)
{
	uint2 depthBase; // top left of the valid region in each source
	uint2 vectorBase;
	uint2 size;      // of that region in the depth, whose pixels the blocks are made of
	uint2 vectorSize; // and in the motion vectors
	uint2 blocks;    // the result's size, at least half of size and at most size
	uint inverted;   // depth 1 is near
	uint quarters;   // say in the depth which quarters of a block its pixel covers
};

#if UINT
Texture2D<uint> depths : register(t0);
float Depth(uint2 pixel) { return asfloat(depths.Load(int3(pixel, 0))); }
#else
Texture2D<float> depths : register(t0);
float Depth(uint2 pixel) { return depths.Load(int3(pixel, 0)); }
#endif
Texture2D<float2> vectors : register(t1);
RWTexture2D<float> halfDepths : register(u0);
RWTexture2D<float2> halfVectors : register(u1);

// The first pixel whose center is in a block or after it. The same value ends the block before, so rounding can't lose
// a pixel between two blocks
uint2 First(uint2 block)
{
	precise const float2 edge = float2(block) * (float2(size) / float2(blocks));
	return uint2(ceil(edge - 0.5));
}

// Pixel k of a block, the ones of a block that is a single pixel wide or high are the same
uint2 Pixel(uint2 block, uint k)
{
	return min(First(block) + uint2(k & 1, k >> 1), min(First(block + 1), size) - 1);
}

// The motion vector's pixel at the center of a depth pixel
uint2 VectorPixel(uint2 pixel)
{
	return min(uint2((float2(pixel) + 0.5) * float2(vectorSize) / float2(size)), vectorSize - 1);
}

// Depth with smaller values nearer, whichever way the buffer goes
float Distance(uint2 pixel)
{
	const float depth = Depth(pixel + depthBase);
	return inverted ? -depth : depth;
}

#if GROUPED
// The farthest pixel of the group's blocks and of the ones next to them
static const int Side = 10;
groupshared float fars[Side * Side];

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint index : SV_GroupIndex)
{
	// With quarters no block asks for the others'
	[branch] if (!quarters)
	{
		[unroll] for (uint i = 0; i < 2; i++)
		{
			const uint at = index + 64 * i;

			[branch] if (at < uint(Side * Side))
			{
				const int2 block = int2(group.xy) * 8 - 1 + int2(at % Side, at / Side);
				float blockFar = 3.4e38; // none there

				[branch] if (all(block >= 0) && all(uint2(block) < blocks))
				{
					blockFar = Distance(Pixel(block, 0));

					[unroll] for (uint j = 1; j < 4; j++)
						blockFar = max(blockFar, Distance(Pixel(block, j)));
				}

				fars[at] = blockFar;
			}
		}
	}

	GroupMemoryBarrierWithGroupSync();
#else
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
#endif
	if (any(id.xy >= blocks))
		return;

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

	// Of another surface: not within a tenth of the nearest's nearness, as XeFGSplatPadded.hlsl tells surfaces apart
	uint uncovered = 0;

	if (quarters && near != far)
	{
		const float front = inverted ? -near : 1.0 - near;

		for (uint q = 0; q < 4; q++)
		{
			const float distance = Distance(Pixel(id.xy, q));

			if (front - (inverted ? -distance : 1.0 - distance) > 0.1 * front)
				uncovered |= 1u << q;
		}

		if (uncovered == 0)
			pick = farthest;
	}
	else if (near != far)
	{
		const float middle = (near + far) * 0.5;

#if GROUPED
		const uint at = Side * (local.y + 1) + local.x + 1;
		const float least = min(min(min(fars[at - Side - 1], fars[at - Side]), min(fars[at - Side + 1], fars[at - 1])),
			min(min(fars[at + 1], fars[at + Side - 1]), min(fars[at + Side], fars[at + Side + 1])));

		if (least < middle)
			pick = farthest;
#else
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
#endif
	}

	const float depth = Depth(pick + depthBase);
	halfDepths[id.xy] = quarters ? asfloat((asuint(depth) & ~15u) | uncovered) : depth;
	halfVectors[id.xy] = vectors.Load(int3(VectorPixel(pick) + vectorBase, 0));
}
