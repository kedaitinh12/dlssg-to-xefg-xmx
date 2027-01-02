#pragma once
// SPDX-License-Identifier: GPL-3.0-only
//
// From the inputs of DLSS Ray Reconstruction to those of AMD's FSR Ray Regeneration, and back to one picture. After d4r's fsr_rr_prepare.hlsl and
// fsr_rr_compose.hlsl (Copyright 2026 countervolts and the d4r contributors, GPL-3.0-only), whose split of the light into two parts by their albedo is
// from Zach Hembree's OptiScaler branch ffx-denoise-experimental and burak113's continuation of it (GPL-3.0). This mod's own: parts of textures and
// motion vectors of any size for every input, vectors with the jitter in them, depth and motion for the upscaler, what the game marks, points that aren't
// numbers.
//
// tools/BuildHudShaders.py compiles them when the mod is built

namespace rr
{

constexpr char kRrPrepareHlsl[] = R"RR(
Texture2D<float4> InColor : register(t0);
Texture2D<float> InDepth : register(t1);
Texture2D<float2> InMotion : register(t2);
Texture2D<float4> InNormals : register(t3);
Texture2D<float> InRoughness : register(t4);
Texture2D<float4> InDiffuseAlbedo : register(t5);
Texture2D<float4> InSpecularAlbedo : register(t6);
Texture2D<float4> InSpecularHit : register(t7);
Texture2D<float4> InDiffuseHit : register(t8);
Texture2D<float4> InBeforeParticles : register(t9);
Texture2D<float> InMarked : register(t10);

RWTexture2D<float> OutLinearDepth : register(u0);
RWTexture2D<float4> OutMotion : register(u1);
RWTexture2D<float4> OutNormals : register(u2);
RWTexture2D<float4> OutDiffuseAlbedo : register(u3);
RWTexture2D<float4> OutSpecularAlbedo : register(u4);
RWTexture2D<float4> OutDiffuse : register(u5);
RWTexture2D<float4> OutSpecular : register(u6);
RWTexture2D<float4> OutRest : register(u7);
RWTexture2D<float> OutDepth : register(u8);

cbuffer Constants : register(b0)
{
	row_major float4x4 clipToView;
	row_major float4x4 viewToPreviousView;
	row_major float4x4 viewToClip;
	float4 size;
	float4 motion;
	float4 depthIs;
	float4 split;
	uint2 motionSize;
	uint flags;
	uint unused;
	uint4 base[3];
};

static const float kMost = 65000.0;

int3 At(uint input, int2 p)
{
	const uint b = base[input >> 2][input & 3];
	return int3(p + int2(b & 0xFFFF, b >> 16), 0);
}
// Not a number, or less than 0: 0
float3 Light(float3 v) { return float3(v.x >= 0.0 ? min(v.x, kMost) : 0.0, v.y >= 0.0 ? min(v.y, kMost) : 0.0, v.z >= 0.0 ? min(v.z, kMost) : 0.0); }
// Not a number, or without an end. By its bits: the compiler may take it that there is no such thing
bool Broken(float3 v) { return any((asuint(v) & 0x7F800000) == 0x7F800000); }

float3 Stored(int2 p) { return (flags & 128u) ? InBeforeParticles.Load(At(9, p)).rgb : InColor.Load(At(0, p)).rgb; }
// A broken point has the mean of the sound ones beside it. In the denoiser's history it would spread
float3 Mended(float3 v, bool before, int2 p)
{
	if (!Broken(v))
		return Light(v);
	float3 sum = 0.0;
	float sound = 0.0;
	for (int y = -1; y <= 1; ++y)
		for (int x = -1; x <= 1; ++x)
		{
			const int2 q = clamp(p + int2(x, y), 0, int2(size.xy) - 1);
			const float3 beside = before ? Stored(q) : InColor.Load(At(0, q)).rgb;
			if (!Broken(beside))
			{
				sum += Light(beside);
				sound += 1.0;
			}
		}
	return sum / max(sound, 1.0);
}

float MarkedAt(int2 p) { return saturate(InMarked.Load(At(10, p)) * split.w); }
float3 White(int2 p) { return min(saturate(InDiffuseAlbedo.Load(At(5, p)).rgb) + saturate(InSpecularAlbedo.Load(At(6, p)).rgb), 1.0); }
static const int2 kAround[8] = { int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1), int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1) };
// What is marked (rain, sparks, a texture that moves) is in front of a surface. This is how the surface would look without it: in the light of the
// nearest places around that are less than half as marked, up to 16 pixels away. Farther inside of something large: as it is
float3 Behind(int2 p, float3 is, float marked)
{
	float3 light = 0.0;
	float seen = 0.0;
	for (int away = 1; away <= 16 && seen == 0.0; away *= 2)
		for (uint i = 0; i < 8; ++i)
		{
			const int2 q = p + kAround[i] * away;
			if (all(q >= 0) && all(q < int2(size.xy)))
			{
				const float3 v = Stored(q), white = White(q);
				if (!Broken(v) && MarkedAt(q) < marked * 0.5 && dot(white, 1.0) > 3e-3)
				{
					light += Light(v) / max(white, split.y);
					seen += 1.0;
				}
			}
		}
	return seen > 0.0 ? Light(light / max(seen, 1.0) * White(p)) : is;
}

// AMD's NormalToOctahedronUv
float2 Octahedron(float3 n)
{
	n /= abs(n.x) + abs(n.y) + abs(n.z);
	const float2 side = float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
	return (n.z < 0.0 ? (1.0 - abs(n.yx)) * side : n.xy) * 0.5 + 0.5;
}

[numthreads(8, 8, 1)]
void PrepareCS(uint3 id : SV_DispatchThreadID)
{
	const int2 p = int2(id.xy);
	if (any(p >= int2(size.xy)))
		return;
	const float2 uv = (float2(p) + 0.5) * size.zw;
	const float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

	const float depth = InDepth.Load(At(1, p));
	float3 position;
	float hardware = depth;
	bool sky;
	if (flags & 1u)
	{
		const float4 v = mul(float4(ndc, depth, 1.0), clipToView);
		position = v.xyz / v.w;
		sky = depth == depthIs.y || !(abs(v.w) > 0.0);
	}
	else
	{
		const float4 v = mul(float4(ndc, 0.5, 1.0), clipToView);
		const float3 ray = v.xyz / v.w;
		position = ray * (depth * depthIs.x / ray.z);
		sky = !(depth > 0.0) || depth >= depthIs.z;
		const float4 clip = mul(float4(position, 1.0), viewToClip);
		hardware = sky ? depthIs.y : clip.z / clip.w;
	}
	OutDepth[p] = hardware;

	// Of twice the size, the middle of a pixel is on the edge between two: in whole numbers it's always the same one of them
	const float2 way = InMotion.Load(At(2, int2((id.xy * 2 + 1) * motionSize / (uint2(size.xy) * 2))));
	const float2 moved = (Broken(way.xyx) ? float2(0.0, 0.0) : way * motion.xy) + motion.zw;

	const float3 color = Mended(InColor.Load(At(0, p)).rgb, false, p);
	float3 before = (flags & 128u) ? Mended(Stored(p), true, p) : color;
	const float marked = MarkedAt(p);
	if (marked > 0.0)
		before = lerp(before, Behind(p, before, marked), marked);
	const float3 particles = color - before; // smoke takes light away

	float3 diffuseAlbedo = saturate(InDiffuseAlbedo.Load(At(5, p)).rgb);
	const float3 specularAlbedo = saturate(InSpecularAlbedo.Load(At(6, p)).rgb);
	diffuseAlbedo = max(diffuseAlbedo - max(diffuseAlbedo + specularAlbedo - 1.0, 0.0), 0.0);
	sky = sky || !(dot(diffuseAlbedo + specularAlbedo, 1.0) > 3e-3) || any(isnan(position)) || any(isinf(position));

	const float4 stored = InNormals.Load(At(3, p));
	const float3 normal = (flags & 64u) ? stored.xyz * 2.0 - 1.0 : stored.xyz;
	const float lengthOf = dot(normal, normal);
	sky = sky || !(lengthOf > 1e-8) || isinf(lengthOf) || (flags & 256u); // no normal is no surface

	if (sky)
	{
		// Behind everything the denoiser leaves the light as it is, and there is none in the two parts
		OutLinearDepth[p] = depthIs.z * 10.0 * depthIs.x;
		OutMotion[p] = float4(moved, 0.0, 0.0);
		OutNormals[p] = float4(0.5, 0.5, 1.0, 0.0);
		OutDiffuseAlbedo[p] = 0.0;
		OutSpecularAlbedo[p] = 0.0;
		OutDiffuse[p] = 0.0;
		OutSpecular[p] = 0.0;
		OutRest[p] = float4(color, 0.0);
		return;
	}

	OutLinearDepth[p] = position.z;
	// How much nearer or farther it was goes by the camera: what an object did isn't known
	const float4 previous = mul(float4(position, 1.0), viewToPreviousView);
	OutMotion[p] = float4(moved, clamp(previous.z / previous.w - position.z, -kMost, kMost), 0.0);
	const float roughness = saturate((flags & 2u) ? stored.w : InRoughness.Load(At(4, p)));
	OutNormals[p] = float4(Octahedron(normalize(normal)), roughness, 0.0);
	OutDiffuseAlbedo[p] = float4(diffuseAlbedo, 0.0);
	OutSpecularAlbedo[p] = float4(specularAlbedo, 0.0);

	// Light goes to the two parts as their albedos have it, each divided by its own. What a dark albedo didn't shape (fog, what is behind an edge)
	// would become a huge number: nothing is divided by less than split.y, and what is left over goes round the denoiser
	const float3 specularLight = before * (specularAlbedo / max(diffuseAlbedo + specularAlbedo, 1e-4));
	const float through = 1.0 - saturate(split.x);
	const float3 diffuse = Light((before - specularLight) / max(diffuseAlbedo, split.y)) * through;
	const float3 specular = Light(specularLight / max(specularAlbedo, split.y)) * through;

	float specularHit = 0.0, diffuseHit = 0.0;
	if (flags & 4u)
	{
		const float4 hit = InSpecularHit.Load(At(7, p));
		specularHit = Light((flags & 8u) ? hit.www : hit.xxx).x;
	}
	if (flags & 16u)
	{
		const float4 hit = InDiffuseHit.Load(At(8, p));
		diffuseHit = Light((flags & 32u) ? hit.www : hit.xxx).x;
	}
	else if (flags & 512u) // estimated (RrSwitches.h)
		diffuseHit = (flags & 1024u) ? specularHit : min(abs(position.z), kMost);
	OutDiffuse[p] = float4(diffuse, diffuseHit);
	OutSpecular[p] = float4(specular, specularHit);
	OutRest[p] = float4(before - diffuse * diffuseAlbedo - specular * specularAlbedo + particles, 0.0);
}
)RR";

constexpr char kRrComposeHlsl[] = R"RR(
Texture2D<float4> Diffuse : register(t0);
Texture2D<float4> Specular : register(t1);
Texture2D<float4> DiffuseAlbedo : register(t2);
Texture2D<float4> SpecularAlbedo : register(t3);
Texture2D<float4> Rest : register(t4);
Texture2D<float4> NoisyDiffuse : register(t5);
Texture2D<float4> NoisySpecular : register(t6);
RWTexture2D<float4> Out : register(u0);
RWByteAddressBuffer Count : register(u1); // the points that the denoiser broke, of all pictures

cbuffer Constants : register(b0)
{
	float4 matrices[12];
	float4 size;
	float4 motion;
	float4 depthIs;
	float4 split;
};

// Not a number, or without an end. By its bits: the compiler may take it that there is no such thing
bool Broken(float3 v) { return any((asuint(v) & 0x7F800000) == 0x7F800000); }

[numthreads(8, 8, 1)]
void ComposeCS(uint3 id : SV_DispatchThreadID)
{
	const int2 p = int2(id.xy);
	if (any(p >= int2(size.xy)))
		return;
	float3 diffuse = Diffuse.Load(int3(p, 0)).rgb, specular = Specular.Load(int3(p, 0)).rgb;
	const bool2 broken = bool2(Broken(diffuse), Broken(specular));
	if (any(broken))
	{
		// The light as it was before the denoiser
		if (broken.x)
			diffuse = NoisyDiffuse.Load(int3(p, 0)).rgb;
		if (broken.y)
			specular = NoisySpecular.Load(int3(p, 0)).rgb;
		Count.InterlockedAdd(0, 1);
	}
	diffuse *= DiffuseAlbedo.Load(int3(p, 0)).rgb;
	specular *= SpecularAlbedo.Load(int3(p, 0)).rgb;
	if (split.z > 0.0)
	{
		// The denoiser can carry the large number of a thin dark object over its edge, where another albedo makes a bright fringe of it. So a part
		// has no more light than the most that it had around here before
		const float3 weights = float3(0.2126, 0.7152, 0.0722);
		float2 most = 0.0;
		for (int y = -1; y <= 1; ++y)
			for (int x = -1; x <= 1; ++x)
			{
				const int3 q = int3(clamp(p + int2(x, y), 0, int2(size.xy) - 1), 0);
				most = max(most, float2(dot(NoisyDiffuse.Load(q).rgb * DiffuseAlbedo.Load(q).rgb, weights), dot(NoisySpecular.Load(q).rgb * SpecularAlbedo.Load(q).rgb, weights)));
			}
		most *= split.z;
		const float2 now = float2(dot(diffuse, weights), dot(specular, weights));
		if (now.x > most.x)
			diffuse *= most.x / now.x;
		if (now.y > most.y)
			specular *= most.y / now.y;
	}
	Out[p] = float4(clamp(diffuse + specular + Rest.Load(int3(p, 0)).rgb, 0.0, 65000.0), 1.0);
}
)RR";

constexpr char kRrEvenHlsl[] = R"RR(
Texture2D<float4> InColor : register(t0);
Texture2D<float> InDepth : register(t1);
Texture2D<float2> InMotion : register(t2);
Texture2D<float4> InNormals : register(t3);
Texture2D<float> InRoughness : register(t4);
Texture2D<float4> InDiffuse : register(t5);
Texture2D<float4> InSpecular : register(t6);
Texture2D<uint4> Cells : register(t7);  // the light's mean, how far off it can be, nearness, direction | which pixel << 24 | valid << 27
Texture2D<uint4> Before : register(t8); // the light that is held, the scale, nearness, direction | frames << 24 | brighter or darker << 30
Texture2D<uint4> Now : register(t9);

RWTexture2D<uint4> OutCells : register(u0);
RWTexture2D<uint4> OutNow : register(u1);
RWTexture2D<float4> Out : register(u2);

cbuffer Constants : register(b0)
{
	uint2 size;
	uint flags;
	float exposure;
	float2 toPixels;
	uint2 unused;
	uint4 base[2];
};

static const int2 kPlaces[5] = { int2(4, 4), int2(2, 2), int2(6, 2), int2(2, 6), int2(6, 6) };
static const float kFrames = 14.0;

int3 At(uint input, int2 p)
{
	const uint b = base[input >> 2][input & 3];
	return int3(p + int2(b & 0xFFFF, b >> 16), 0);
}
// Not a number, or less than 0: 0
float Bright(float3 v)
{
	v = float3(v.x >= 0.0 ? min(v.x, 65000.0) : 0.0, v.y >= 0.0 ? min(v.y, 65000.0) : 0.0, v.z >= 0.0 ? min(v.z, 65000.0) : 0.0);
	return dot(v, float3(0.2126, 0.7152, 0.0722));
}

struct Surface
{
	float nearness; // 1 / distance, times something that is the same everywhere
	float3 normal;
	float light;    // without the albedo
	bool counts;    // neither sky, nor shining by itself, nor a clear reflection
};
Surface Look(int2 p)
{
	Surface s;
	const float d = InDepth.Load(At(1, p));
	s.nearness = flags & 2 ? (flags & 4 ? d : 1.0 - d) : (d > 0.0 ? 1.0 / d : 0.0);
	const float4 n = InNormals.Load(At(3, p));
	const float l = dot(n.xyz, n.xyz);
	s.normal = (flags & 8) && l > 1e-6 ? n.xyz / sqrt(l) : float3(0.0, 0.0, 1.0);
	const float rough = flags & 16 ? n.w : flags & 32 ? InRoughness.Load(At(4, p)) : 1.0;
	const float diffuse = Bright(InDiffuse.Load(At(5, p)).rgb), specular = Bright(InSpecular.Load(At(6, p)).rgb);
	s.counts = s.nearness > 1e-6 && diffuse + specular >= 0.02 && !(rough < 0.2 && specular > diffuse);
	s.light = Bright(InColor.Load(At(0, p)).rgb) * exposure / max(diffuse + specular, 0.02);
	return s;
}
bool Same(float nearness, float3 normal, float otherNearness, float3 otherNormal, float most)
{
	return abs(nearness - otherNearness) <= most * max(nearness, otherNearness) && dot(normal, otherNormal) > 0.9;
}

uint Pack(float3 n)
{
	n /= abs(n.x) + abs(n.y) + abs(n.z);
	const float2 o = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
	const uint2 u = uint2(round(saturate(o * 0.5 + 0.5) * 4095.0));
	return u.x | u.y << 12;
}
float3 Unpack(uint u)
{
	const float2 o = float2(u & 4095, (u >> 12) & 4095) / 4095.0 * 2.0 - 1.0;
	float3 n = float3(o, 1.0 - abs(o.x) - abs(o.y));
	if (n.z < 0.0)
		n.xy = (1.0 - abs(n.yx)) * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
	return normalize(n);
}
bool Inside(int2 p, int2 within) { return all(p >= 0) && all(p < within); }

// The light of each cell, on the surface that its middle is on
[numthreads(8, 8, 1)]
void CellsCS(uint3 id : SV_DispatchThreadID)
{
	const int2 corner = int2(id.xy) * 8;
	if (any(corner >= int2(size)))
		return;
	Surface middle = Look(min(corner + kPlaces[0], int2(size) - 1));
	uint which = 0;
	[loop] for (uint i = 1; i < 5 && !middle.counts; ++i)
	{
		middle = Look(min(corner + kPlaces[i], int2(size) - 1));
		which = i;
	}
	float sum = 0.0, squares = 0.0, count = 0.0;
	if (middle.counts)
	{
		[loop] for (uint k = 0; k < 64; ++k)
		{
			const int2 p = corner + int2(k & 7, k >> 3);
			if (any(p >= int2(size)))
				continue;
			const Surface s = Look(p);
			if (!s.counts || !Same(s.nearness, s.normal, middle.nearness, middle.normal, 0.1))
				continue;
			sum += s.light;
			squares += s.light * s.light;
			count += 1.0;
		}
	}
	if (count < 8.0)
	{
		OutCells[id.xy] = 0;
		return;
	}
	const float mean = sum / count;
	OutCells[id.xy] = uint4(asuint(mean), asuint(sqrt(max(squares / count - mean * mean, 0.0) / count)), asuint(middle.nearness), Pack(middle.normal) | which << 24 | 1u << 27);
}

// What each cell had before, and by how much it has to be scaled to have it again
[numthreads(8, 8, 1)]
void HoldCS(uint3 id : SV_DispatchThreadID)
{
	const int2 cells = int2((size + 7) / 8), cell = int2(id.xy);
	if (any(cell >= cells))
		return;
	const uint4 c = Cells.Load(int3(cell, 0));
	if (!(c.w >> 27))
	{
		OutNow[cell] = 0;
		return;
	}
	const float mean = asfloat(c.x), nearness = asfloat(c.z);
	const float3 normal = Unpack(c.w);
	float held = mean, frames = 0.0;
	uint turned = 0;
	const float2 moved = InMotion.Load(At(2, min(cell * 8 + kPlaces[(c.w >> 24) & 7], int2(size) - 1))) * toPixels / 8.0;
	if (!(flags & 1) && dot(moved, moved) < 1e8)
	{
		const float2 at = float2(cell) + moved;
		const int2 first = int2(floor(at));
		const float2 part = at - float2(first);
		float light = 0.0, count = 0.0, weights = 0.0;
		[unroll] for (uint i = 0; i < 4; ++i)
		{
			const int2 to = int2(i & 1, i >> 1), p = first + to;
			const uint4 b = Inside(p, cells) ? Before.Load(int3(p, 0)) : 0;
			const uint n = (b.w >> 24) & 63;
			if (!n || !Same(nearness, normal, asfloat(b.z), Unpack(b.w), 0.25))
				continue;
			const float w = (to.x ? part.x : 1.0 - part.x) * (to.y ? part.y : 1.0 - part.y);
			light += w * asfloat(b.x);
			count += w * n;
			weights += w;
		}
		if (weights > 0.05)
		{
			held = light / weights;
			// Between two cells the light is mixed anew in each frame, and its edges with it: not for as long then
			const float2 between = part * (1.0 - part);
			frames = min(count / weights, lerp(kFrames, 4.0, saturate(4.0 * max(between.x, between.y))) - 1.0);
			// Noise is as often above as below, and is less in 25 cells. Light that has changed is not
			const int2 shift = int2(round(moved));
			float now = 0.0, was = 0.0, off = 0.0, change = 0.0, apart = 0.0, counted = 0.0;
			[loop] for (int k = 0; k < 25; ++k)
			{
				const int2 p = cell + int2(k % 5, k / 5) - 2;
				if (!Inside(p, cells) || !Inside(p + shift, cells))
					continue;
				const uint4 a = Cells.Load(int3(p, 0)), b = Before.Load(int3(p + shift, 0));
				if (!(a.w >> 27) || !((b.w >> 24) & 63))
					continue;
				const float3 direction = Unpack(a.w);
				if (!Same(asfloat(a.z), direction, nearness, normal, 0.25) || !Same(asfloat(a.z), direction, asfloat(b.z), Unpack(b.w), 0.25))
					continue;
				now += asfloat(a.x);
				was += asfloat(b.x);
				off += asfloat(a.y) * asfloat(a.y);
				const float by = asfloat(a.x) / max(asfloat(b.x), 1e-6) - 1.0;
				change += by;
				apart += by * by;
				counted += 1.0;
			}
			// A shadow that isn't deep stays below a quarter, and would be left behind on the ground for as long as the light is held. So less is enough
			// where the cells agree with each other: noise puts them apart
			if (abs(now - was) > 3.0 * sqrt(off) + 0.25 * was ||
				(counted >= 9.0 && abs(change) > 2.5 * sqrt(max(apart - change * change / counted, 0.0)) + 0.05 * counted))
				turned = now > was ? 1 : 2;
			const int2 nearest = cell + shift;
			if (turned && Inside(nearest, cells) && Before.Load(int3(nearest, 0)).w >> 30 == turned)
				frames = 0.0;
		}
	}
	frames = min(floor(frames + 0.5) + 1.0, kFrames);
	held = lerp(held, mean, 1.0 / frames);
	OutNow[cell] = uint4(asuint(held), asuint(mean > 1e-8 ? clamp(held / mean, 0.4, 2.5) : 1.0), c.z, (c.w & 0xFFFFFF) | uint(frames) << 24 | turned << 30);
}

// The picture, each pixel scaled by the cells round it that are on its surface
[numthreads(8, 8, 1)]
void EvenCS(uint3 id : SV_DispatchThreadID)
{
	const int2 p = int2(id.xy);
	if (any(p >= int2(size)))
		return;
	float4 color = InColor.Load(At(0, p));
	const Surface s = Look(p);
	if (s.counts)
	{
		const int2 cells = int2((size + 7) / 8);
		const float2 at = (float2(p) + 0.5) / 8.0 - 0.5;
		const int2 first = int2(floor(at));
		const float2 part = at - float2(first);
		float sum = 0.0, weights = 0.0;
		[unroll] for (uint i = 0; i < 4; ++i)
		{
			const int2 to = int2(i & 1, i >> 1), c = first + to;
			const uint4 n = Inside(c, cells) ? Now.Load(int3(c, 0)) : 0;
			if (!((n.w >> 24) & 63) || !Same(s.nearness, s.normal, asfloat(n.z), Unpack(n.w), 0.1))
				continue;
			const float w = (to.x ? part.x : 1.0 - part.x) * (to.y ? part.y : 1.0 - part.y);
			sum += w * asfloat(n.y);
			weights += w;
		}
		if (weights > 0.01)
			color.rgb *= min(sum / weights, 65000.0 / max(max(color.r, color.g), max(color.b, 26000.0)));
	}
	Out[p] = color;
}
)RR";

} // namespace rr
