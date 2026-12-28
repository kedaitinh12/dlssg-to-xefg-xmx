// SPDX-License-Identifier: GPL-3.0-or-later
// From dlssg-to-xefg (src/shaders/XeFGMotionMap.hlsl, commit 39dcd73, FakeMichau, GPL-3.0), see NOTICE.md.
// The motion map: for every cell of XeFG's splat, what the stem looks for at each of its pixels, the vector of the one next
// to it that is nearest to the camera, and what the blend asks of a cell, whether what is around it moves along. Both then
// read a word instead of searching, cheap enough for the blend to warp the frames itself: the stem doesn't store its four
// warps, and the blend only samples those that the network gives a share.
//
// The map is an idea of Valarck's fork, https://github.com/Valarck82/xefg-FakeMichau-tuned-by-Valarck (its rewritten warp and
// optical warp in composition).
//
// For motion vectors and depth smaller than the output. INVERTED 1: depth 1 is near
// GROUPED 1: the same map with one cell a thread instead of four, and the depths that stand for holes read together: a wait for
// each costs more than the reads

#ifndef INVERTED
#define INVERTED 0
#endif
#ifndef GROUPED
#define GROUPED 0
#endif

#include "XeFGStemConstants.hlsli"

Texture2D<float2> vectors : register(t4);
Texture2D<float> depths : register(t5);
ByteAddressBuffer splat : register(t8);
RWByteAddressBuffer map : register(u0);

#define RS "RootConstants(num32BitConstants=51, b6), DescriptorTable(SRV(t4)), DescriptorTable(SRV(t5)), " \
	"DescriptorTable(SRV(t8)), UAV(u0)"

#include "XeFGMotionMap.hlsli"
#include "Alike.hlsli"

// The splat's cells that the group's threads look at, x and y: each cell takes those around it, so the group reads them once.
// Past the splat's edge, the nearest one in it
static const int Cells = 16, Side = Cells + 2;
groupshared uint windowX[Side * Side], windowY[Side * Side];

float NearOf(uint bits) { return 1.0 - float((bits >> 16) & 32767) * (1.0 / 32767.0); }

// Quarters, with the constants' sameSize bit 1 (XeFGSplatPadded.hlsl's QUARTERS made the splat): a cell's word says which of
// its quarters the pixel that landed there covers, and how near it is in 11 bits
bool Real(uint bits) { return (bits & 0x7FF00000) != 0; } // not a hole, not padding
uint Steps(uint bits) { return (bits >> 20) & 2047; }
// The pixel that landed on a cell, by its vector (XeFGSplatPadded.hlsl's rounding)
int2 Source(int2 cell, uint w) { return cell - int2(floor(float2(f16tof32(windowX[w]), f16tof32(windowY[w])) + 0.5)); }
uint Halves(float2 v) { return f32tof16(v.x) | f32tof16(v.y) << 16; }

float HoleDepth(int2 at)
{
	const float depth = depths.Load(int3(at, 0));
	return INVERTED ? -1000.0 - depth : depth + -1000.0;
}

// The step to the cell itself or the one of its diagonal neighbours that is nearer to the camera, holes by the game's depth.
// around: left and right above, left and right below
int2 Pick(int2 cell, uint center, uint4 around)
{
	float here = NearOf(center);
	float4 there = float4(NearOf(around.x), NearOf(around.y), NearOf(around.z), NearOf(around.w));

	[branch] if (center == 0 || any(around == 0))
	{
		const int2 from = depthBase, to = depthBase + vectorSize - 1;
		const int2 lower = clamp(cell + depthBase - 1, from, to), upper = clamp(cell + depthBase + 1, from, to);
#if GROUPED
		const float own = HoleDepth(cell + depthBase);
		const float4 holes = float4(HoleDepth(lower), HoleDepth(int2(upper.x, lower.y)), HoleDepth(int2(lower.x, upper.y)), HoleDepth(upper));
		here = center == 0 ? own : here;
		there = select(around == 0, holes, there);
#else
		if (center == 0)
			here = HoleDepth(cell + depthBase);
		if (around.x == 0)
			there.x = HoleDepth(lower);
		if (around.y == 0)
			there.y = HoleDepth(int2(upper.x, lower.y));
		if (around.z == 0)
			there.z = HoleDepth(int2(lower.x, upper.y));
		if (around.w == 0)
			there.w = HoleDepth(upper);
#endif
	}

	const float top = max(-there.x, -there.y), bottom = max(-there.z, -there.w);
	const int2 to = top > bottom ? int2(there.x < there.y ? -1 : 1, -1) : int2(there.z < there.w ? -1 : 1, 1);
	return max(top, bottom) > -here ? to : 0;
}

#define WIDE (GROUPED ? 1 : 2) // cells a thread has, per axis

[RootSignature(RS)]
[numthreads(16 / WIDE, 16 / WIDE, 1)]
void main(uint3 group : SV_GroupID, uint3 local : SV_GroupThreadID, uint index : SV_GroupIndex)
{
	const int2 first = int2(group.xy) * Cells - 1, origin = first - 1;
	uint i;

	// Six in a row by each of the first threads
	if (index < Side * Side / 6)
	{
		const int2 own = int2(index % 3 * 6, index / 3);
		const int y = clamp(origin.y + own.y, 0, splatSize.y - 1);
		const uint row = splatSize.x * y, plane = splatSize.x * splatSize.y;
		uint xs[6], ys[6];

		[unroll] for (i = 0; i < 6; i++)
		{
			const uint at = row + clamp(origin.x + own.x + int(i), 0, splatSize.x - 1);
			xs[i] = splat.Load(at << 2);
			ys[i] = splat.Load((at + plane) << 2);
		}

		[unroll] for (i = 0; i < 6; i++)
		{
			windowX[Side * own.y + own.x + i] = xs[i];
			windowY[Side * own.y + own.x + i] = ys[i];
		}
	}

	GroupMemoryBarrierWithGroupSync();

	[unroll] for (i = 0; i < WIDE * WIDE; i++)
	{
		const int2 cell = first + int2(local.xy) * WIDE + int2(i & 1, i >> 1), in0 = cell - origin;

		if (any(cell > vectorSize))
			continue;

		const uint w = Side * in0.y + in0.x;
		const uint4 around = w + uint4(-Side - 1, -Side + 1, Side - 1, Side + 1);
		const uint4 xs = uint4(windowX[around.x], windowX[around.y], windowX[around.z], windowX[around.w]);
		const uint4 ys = uint4(windowY[around.x], windowY[around.y], windowY[around.z], windowY[around.w]);
		const uint x = windowX[w], y = windowY[w];

		const int2 picked = clamp(cell + Pick(cell, x, xs), 0, vectorSize - 1), in1 = picked - origin;
		const uint landedX = windowX[Side * in1.y + in1.x], landedY = windowY[Side * in1.y + in1.x];
		const uint at = MapAt(cell);
		uint code = Hole;
		uint2 more = 0;

		if (landedX != 0)
		{
			code = (landedX & 65535) | landedY << 16;

			// By the farthest its pixels can be, and with some to spare, against the least the border's dither starts from there
			const float2 cells = 1.0 / float2(vectorSize), middle = 2.0 * cells * (float2(cell) + 0.5 - cellOffset) - 1.0;
			const float2 landing = abs(middle - 2.0 * texel * toOutput * Unpacked(code)) + cells, own = abs(middle) - cells;
			const float fade = saturate((max(own.x, own.y) - 0.8) * 5.0 + 0.25) * 0.099;

			if (!(max(landing.x, landing.y) <= 0.898 + fade))
			{
				more = uint2(code, picked.x | picked.y << 16);
				code = Border;
			}
		}
		else
		{
			more = asuint(vectorScale * vectors.Load(int3(vectorBase + picked, 0)));

			// The block there holds two surfaces and gave its nearest pixel's vector. What a hole uncovers is behind:
			// the vector of the farthest cell around it
			[branch] if ((sameSize & 2) && (asuint(depths.Load(int3(depthBase + picked, 0))) & 15) != 0)
			{
				float farthest = INVERTED ? -depths.Load(int3(depthBase + picked, 0)) : depths.Load(int3(depthBase + picked, 0));
				int2 behind = picked;

				[unroll] for (uint n = 0; n < 9; n++)
				{
					const int2 beside = clamp(picked + int2(n % 3, n / 3) - 1, 0, vectorSize - 1);
					const float depth = depths.Load(int3(depthBase + beside, 0));
					const float distance = INVERTED ? -depth : depth;

					if (distance > farthest)
					{
						farthest = distance;
						behind = beside;
					}
				}

				more = asuint(vectorScale * vectors.Load(int3(vectorBase + behind, 0)));
			}
		}

		[branch] if (sameSize & 2)
		{
			// Quarters of the cell that take another vector than code, and that vector: bit 4, it is the game's own
			uint2 split = 0;

			[branch] if (all(cell >= 0) && all(cell < vectorSize) && code != Border && x != 0)
			{
				uint n;

				[branch] if (code != Hole && any(picked != cell) && Real(landedX))
				{
					// The cell took a nearer neighbour's vector, which widens what is in front by a cell. The quarters keep what
					// landed there. Only a gap in the front's surface stays the front's, or what is behind shows through in
					// pinholes: the front on two opposite sides that were next to each other in the frame they come from
					const uint front = Steps(landedX), slack = max(1u, front >> 4);
					uint sides = 0; // the cells around that hold something as near as the front

					[unroll] for (n = 0; n < 9; n++)
					{
						const uint beside = windowX[w + n % 3 - 1 + Side * (n / 3) - Side];

						if (Real(beside) && Steps(beside) + slack >= front)
							sides |= 1u << n;
					}

					const bool gap =
						(((sides >> 3) & (sides >> 5) & 1) && Source(cell + int2(1, 0), w + 1).x - Source(cell - int2(1, 0), w - 1).x < 2) ||
						(((sides >> 1) & (sides >> 7) & 1) && Source(cell + int2(0, 1), w + Side).y - Source(cell - int2(0, 1), w - Side).y < 2);

					if (!gap)
					{
						split.x = 15;

						// Padding of the same vector stands for a hole
						if (Real(x) || ((x ^ landedX) & 65535) != 0 || ((y ^ landedY) & 65535) != 0)
							split.y = (x & 65535) | y << 16;
						else
						{
							split.x |= 16;
							split.y = Halves(vectorScale * vectors.Load(int3(vectorBase + cell, 0)));
						}
					}
				}
				else if (code == Hole && Real(x))
				{
					// A pixel landed here and a neighbour is a hole, which took the cell
					split.x = 15;
					split.y = (x & 65535) | y << 16;
				}
				else if (code != Hole && all(picked == cell) && Real(x) && ((x >> 16) & 15) != 15)
				{
					// The cell's own pixel covers only some of its quarters. The others show what is behind it: the farthest
					// of the pixels that landed around it, if that is another surface
					const uint own = Steps(x), slack = max(1u, own >> 4);
					uint farthest = own, behind = 4;

					[unroll] for (n = 0; n < 9; n++)
					{
						const uint beside = windowX[w + n % 3 - 1 + Side * (n / 3) - Side];

						if (Real(beside) && Steps(beside) + slack < farthest)
						{
							farthest = Steps(beside);
							behind = n;
						}
					}

					if (behind != 4)
					{
						const uint at2 = w + behind % 3 - 1 + Side * (behind / 3) - Side;
						split.x = ~(x >> 16) & 15;
						split.y = (windowX[at2] & 65535) | windowY[at2] << 16;
					}
				}
			}

			map.Store2((4 * MapPlane() + 2 * at) << 2, split);
		}

		map.Store(at << 2, code);

		if (all(cell >= 0) && all(cell < vectorSize))
		{
			const bool edge = x == 0 || any(xs == 0) || Unlike(xs, ys, float2(f16tof32(x), f16tof32(y)), toOutput);
			map.Store((MapPlane() + at) << 2, edge ? Edge : (x & 65535) | y << 16);
		}

		[branch] if (code == Hole || code == Border)
			map.Store2((2 * (MapPlane() + at)) << 2, more);
	}
}
