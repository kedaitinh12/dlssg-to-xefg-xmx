// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from upstream dlssg-to-xefg (https://github.com/FakeMichau/dlssg-to-xefg, GPL-3.0), see NOTICE.md.
// The game's depth and motion vectors moved to where a distortion field puts them. A game with lens distortion hands over a
// distorted image and the depth and motion vectors from before it, and XeFG has no input for the field: with both distorted
// they fit the image like without the effect. OptiScaler's shader for it (region_convert).
//
// RG of the field leads from a distorted pixel to its undistorted one, in the units of the motion vectors. BA, the way back,
// isn't needed.
//
// Both results are of the depth's size, the vectors in its pixels.

// UINT 1: the depth is a texture of integers that are the bits of its floats
#define RS "RootConstants(num32BitConstants=18, b0), DescriptorTable(SRV(t0, numDescriptors=3), UAV(u0, numDescriptors=2))"

cbuffer Constants : register(b0)
{
	int2 depthBase; // top left of the valid region in each source, and its size
	int2 depthSize;
	int2 vectorBase;
	int2 vectorSize;
	int2 fieldBase;
	int2 fieldSize;
	float2 fieldScale; // the field's values * scale + bias are UVs
	float2 fieldBias;
	float2 vectorScale; // motion vectors to UVs
};

#if UINT
Texture2D<uint> depths : register(t0);
float Depth(int2 pixel) { return asfloat(depths.Load(int3(pixel, 0))); }
#else
Texture2D<float> depths : register(t0);
float Depth(int2 pixel) { return depths.Load(int3(pixel, 0)); }
#endif
Texture2D<float2> vectors : register(t1);
Texture2D<float2> field : register(t2);
RWTexture2D<float> distortedDepths : register(u0);
RWTexture2D<float2> distortedVectors : register(u1);

// Bilinear, the field is often of a lower resolution
float2 Field(float2 uv)
{
	const float2 position = clamp(uv * float2(fieldSize) - 0.5, 0.0, float2(fieldSize - 1));
	const int2 first = int2(position);
	const int2 second = min(first + 1, fieldSize - 1);
	const float2 weight = position - float2(first);

	const float2 a = field.Load(int3(fieldBase + first, 0));
	const float2 b = field.Load(int3(fieldBase + int2(second.x, first.y), 0));
	const float2 c = field.Load(int3(fieldBase + int2(first.x, second.y), 0));
	const float2 d = field.Load(int3(fieldBase + second, 0));

	return lerp(lerp(a, b, weight.x), lerp(c, d, weight.x), weight.y) * fieldScale + fieldBias;
}

// The distorted position that shows an undistorted one, the field only leads the other way. Newton's method, just following
// the field runs away where it changes faster than the position, like in the corners of a strong effect
float2 FindDistorted(float2 undistorted, float2 distorted, int steps)
{
	for (int i = 0; i < steps; i++)
	{
		const float2 offset = Field(distorted);
		const float2 error = distorted + offset - undistorted;

		// Inwards, outside of the field it doesn't change
		const float2 texel = float2(distorted.x < 0.5 ? 1.0 : -1.0, distorted.y < 0.5 ? 1.0 : -1.0) / float2(fieldSize);
		const float2 dx = (Field(distorted + float2(texel.x, 0.0)) - offset) / texel.x + float2(1.0, 0.0);
		const float2 dy = (Field(distorted + float2(0.0, texel.y)) - offset) / texel.y + float2(0.0, 1.0);
		const float determinant = dx.x * dy.y - dy.x * dx.y;

		// A field that folds the image has no single answer
		float2 change = error;
		if (determinant > 0.05)
			change = float2(dy.y * error.x - dy.x * error.y, dx.x * error.y - dx.y * error.x) / determinant;

		distorted -= clamp(change, -0.25, 0.25);
	}

	return distorted;
}

// The source pixel at a UV
int2 Pixel(float2 uv, int2 size)
{
	return clamp(int2(floor(uv * float2(size))), 0, size - 1);
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= uint2(depthSize)))
		return;

	const float2 uv = (float2(id.xy) + 0.5) / float2(depthSize);
	const float2 undistorted = uv + Field(uv);

	distortedDepths[id.xy] = Depth(depthBase + Pixel(undistorted, depthSize));

	// Both ends of the vector moved to where the distortion puts them
	const float2 motion = vectors.Load(int3(vectorBase + Pixel(undistorted, vectorSize), 0)) * vectorScale;
	distortedVectors[id.xy] = (FindDistorted(undistorted + motion, uv + motion, 3) - uv) * float2(depthSize);
}
