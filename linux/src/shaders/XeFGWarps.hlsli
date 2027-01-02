// The four warps of XeFG's stem (see XeFGStemMap.hlsl) by the motion map (XeFGMotionMap.hlsl), for the two shaders that sample
// them: the stem for the network's input (XeFGStemMap.hlsl) and then the blend, instead of keeping them in textures
// (SharpBlend.hlsl's MAP).
//
// WHOLE 1: the two frames are all of their textures, the sampler clamps
// GROUPED 1: the reads of the flow and of the quarters are asked for together, with the same result. One that waits for a branch
// costs a trip to memory of its own, and nearly every wave has a quad that takes the branch. AMD's D3D12 compiler moves a read
// down into the branch that uses it, so it also has to be needed before
//
// The shader declares before it: previous, next, flows, vectors, dither, map, linearClamp and the stem's constants

#include "XeFGMotionMap.hlsli"

#ifndef GROUPED
#define GROUPED 0
#endif

static const float Inside = 0.500100017; // of the frame's border, for a bilinear sample

float4 Flow(uint x, uint y)
{
	const uint2 v = flows.Load2((flowWidth * y + x) << 3);
	return float4(f16tof32(v.x), f16tof32(v.x >> 16), f16tof32(v.y), f16tof32(v.y >> 16));
}

// The flow's texels around a quad of output pixels
struct FlowQuad
{
	float4 flow[3][3];
	float2 at0, at1; // the quad's first and last pixel in texels
	bool2 crosses;
};

FlowQuad FlowOf(uint2 corner)
{
	// The third column and row for quads across two of its cells
	const float2 ratio = float2(flowSize - 1) / float2(flowOutput - 1);
	const float2 at0 = ratio * float2(corner), at1 = ratio * float2(corner | 1);
	const uint2 cell0 = uint2(floor(at0));
	const bool2 crosses = uint2(floor(at1)) != cell0;
	const uint3 xs = min(cell0.x + uint3(0, 1, 2), flowSize.x - 1), ys = min(cell0.y + uint3(0, 1, 2), flowSize.y - 1);
	float4 flow[3][3];
#if GROUPED
	// Those that no pixel of the quad takes too
	uint2 texels[9];
	[unroll] for (uint t = 0; t < 9; t++)
		texels[t] = flows.Load2((flowWidth * ys[t / 3] + xs[t % 3]) << 3);
	[unroll] for (uint n = 0; n < 9; n++)
		flow[n / 3][n % 3] = float4(f16tof32(texels[n].x), f16tof32(texels[n].x >> 16), f16tof32(texels[n].y), f16tof32(texels[n].y >> 16));
#else
	flow[0][0] = Flow(xs.x, ys.x);
	flow[0][1] = Flow(xs.y, ys.x);
	flow[1][0] = Flow(xs.x, ys.y);
	flow[1][1] = Flow(xs.y, ys.y);
	flow[0][2] = flow[1][2] = flow[2][0] = flow[2][1] = flow[2][2] = 0;

	[branch] if (crosses.x)
	{
		flow[0][2] = Flow(xs.z, ys.x);
		flow[1][2] = Flow(xs.z, ys.y);
	}

	[branch] if (crosses.y)
	{
		flow[2][0] = Flow(xs.x, ys.z);
		flow[2][1] = Flow(xs.y, ys.z);
	}

	[branch] if (all(crosses))
		flow[2][2] = Flow(xs.z, ys.z);
#endif

	FlowQuad quad;
	quad.flow = flow;
	quad.at0 = at0;
	quad.at1 = at1;
	quad.crosses = crosses;
	return quad;
}

// The flows at pixel i of the quad
float4 Along(FlowQuad quad, uint i)
{
	const float2 at0 = quad.at0, at1 = quad.at1;
	const bool2 crosses = quad.crosses;
	const float4 flow[3][3] = quad.flow;
	const float2 w = frac(float2(i & 1 ? at1.x : at0.x, i & 2 ? at1.y : at0.y)), n = 1.0 - w;
	const bool right = (i & 1) && crosses.x, down = (i & 2) && crosses.y;
	const float4 f00 = down ? (right ? flow[1][1] : flow[1][0]) : (right ? flow[0][1] : flow[0][0]);
	const float4 f10 = down ? (right ? flow[1][2] : flow[1][1]) : (right ? flow[0][2] : flow[0][1]);
	const float4 f01 = down ? (right ? flow[2][1] : flow[2][0]) : (right ? flow[1][1] : flow[1][0]);
	const float4 f11 = down ? (right ? flow[2][2] : flow[2][1]) : (right ? flow[1][2] : flow[1][1]);
	// In the order XeFG adds and multiplies, here and below: the samples' positions keep their last bit
	precise const float4 along = mad(f11, w.y * w.x, mad(f01, n.x * w.y, mad(f10, n.y * w.x, f00 * (n.y * n.x))));
	return along;
}

// Whether the pixel takes the game's own vector instead of the splat's: more and more of them do towards the frame's border. With the
// constants' sameSize bit 2 only those whose vector goes past it: XeFG's dither breaks what moves fast there into specks
bool Dropped(float2 motion, float2 center, uint2 pixel)
{
	const float2 landing = abs((texel * 2.0) * (center - toOutput * motion) - 1.0);
	const float border = max(landing.x, landing.y);
	bool dropped = border > 1.0;

	if (sameSize & 4)
		return dropped;

	dropped = false;

	[branch] if (border > 0.899)
	{
		const float2 here = abs((center * 2.0) * texel - 1.0);
		const float fade = saturate((max(here.x, here.y) + -0.800000012) * 5.000000477 + 0.25) * 0.099000037;
		dropped = 1.0 - saturate(((-0.899999976 - fade) + border) / (0.100000024 - fade)) <
			dither.Load(int3(pixel & 31, 0));
	}

	return dropped;
}

float3 Sample(Texture2D<float4> frame, float2 position, float2 base, float2 extent, float2 frameTexel)
{
#if WHOLE
	return frame.SampleLevel(linearClamp, position * frameTexel, 0).rgb;
#else
	return frame.SampleLevel(linearClamp, clamp(position + base, base + Inside, base + extent - Inside) * frameTexel, 0).rgb;
#endif
}

#if CENTRE // SharpBlend.hlsl's
float3 FromPrevious(float2 position) { return Bare(0, position); }
float3 FromNext(float2 position) { return Bare(1, position); }
#else
float3 FromPrevious(float2 position)
{
	return Sample(previous, position, float2(previousBase), float2(previousSize), previousTexel);
}

float3 FromNext(float2 position) { return Sample(next, position, float2(nextBase), float2(nextSize), nextTexel); }
#endif

float2 Center(uint2 corner, uint i) { return float2(corner | uint2(i & 1, i >> 1)) + 0.5; }

// The previous frame (0) and the next (1) along the flow, at the quad's pixels
void AlongFlow(uint2 corner, out float3 flow0[4], out float3 flow1[4])
{
	const FlowQuad quad = FlowOf(corner);

	[unroll] for (uint i = 0; i < 4; i++)
	{
		precise const float4 along = Along(quad, i);
		flow0[i] = FromPrevious(flowScale * along.xy + Center(corner, i));
		flow1[i] = FromNext(flowScale * along.zw + Center(corner, i));
	}
}

// The vectors XeFG picks for the quad's pixels. Returns a byte for each that is from the splat
uint Picked(uint2 corner, out float2 motions[4])
{
	uint i, at[4], codes[4], found = 0xFFFFFFFF;

	[unroll] for (i = 0; i < 4; i++)
	{
		const int2 cell = int2(floor((texel * Center(corner, i)) * float2(vectorSize) + cellOffset) + 0.5);
		at[i] = MapAt(clamp(cell, -1, vectorSize));
	}

	[unroll] for (i = 0; i < 4; i++)
		codes[i] = map.Load(at[i] << 2);

	[unroll] for (i = 0; i < 4; i++)
		motions[i] = Unpacked(codes[i]);

	// Hole and Border are above all that motions pack to, as signed numbers
	[branch] if (any(int4(codes[0], codes[1], codes[2], codes[3]) >= int(Hole)))
		[unroll] for (i = 0; i < 4; i++)
			[branch] if (int(codes[i]) >= int(Hole))
			{
				const uint2 more = map.Load2((2 * (MapPlane() + at[i])) << 2);
				bool own = codes[i] == Hole;

				if (own)
					motions[i] = asfloat(more);
				else
				{
					motions[i] = Unpacked(more.x);
					own = Dropped(motions[i], Center(corner, i), corner | uint2(i & 1, i >> 1));

					[branch] if (own)
						motions[i] = vectorScale * vectors.Load(int3(vectorBase + int2(more.y & 65535, more.y >> 16), 0));
				}

				if (own)
					found ^= 255u << (8 * i);
			}

	// The constants' sameSize bit 1: quarters of a cell can have a vector of their own (XeFGMotionMap.hlsl)
	[branch] if (sameSize & 2)
	{
#if GROUPED
		uint2 splits[4];
		[unroll] for (i = 0; i < 4; i++)
			splits[i] = map.Load2((4 * MapPlane() + 2 * at[i]) << 2);

		[branch] if ((splits[0].x | splits[1].x | splits[2].x | splits[3].x) & 15)
#endif
		[unroll] for (i = 0; i < 4; i++)
		{
#if GROUPED
			const uint2 split = splits[i];
#else
			const uint2 split = map.Load2((4 * MapPlane() + 2 * at[i]) << 2);
#endif

			[branch] if (split.x & 15)
			{
				const float2 inCell = frac((texel * Center(corner, i)) * float2(vectorSize) + cellOffset);
				const uint quarter = (inCell.x >= 0.5 ? 1 : 0) + (inCell.y >= 0.5 ? 2 : 0);

				if ((split.x >> quarter) & 1)
				{
					motions[i] = Unpacked(split.y);
					found = (split.x & 16) ? found & ~(255u << (8 * i)) : found | 255u << (8 * i);
				}
			}
		}
	}

	return found;
}

// The two frames along them
void AlongVectors(uint2 corner, float2 motions[4], out float3 moved0[4], out float3 moved1[4])
{
	const float back = time / (1.0 - time);

	[unroll] for (uint i = 0; i < 4; i++)
	{
		precise const float2 way = back * motions[i];
		precise const float2 offset = way * toOutput;
		moved0[i] = FromPrevious(Center(corner, i) + offset);
		moved1[i] = FromNext(Center(corner, i) - toOutput * motions[i]);
	}
}
