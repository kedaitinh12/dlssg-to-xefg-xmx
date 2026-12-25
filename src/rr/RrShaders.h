#pragma once
// SPDX-License-Identifier: GPL-3.0-only
//
// From the inputs of DLSS Ray Reconstruction to those of AMD's FSR Ray Regeneration, and back to one picture. After d4r's fsr_rr_prepare.hlsl and
// fsr_rr_compose.hlsl (Copyright 2026 countervolts and the d4r contributors, GPL-3.0-only), whose split of the light into two parts by their albedo is
// from Zach Hembree's OptiScaler branch ffx-denoise-experimental and burak113's continuation of it (GPL-3.0). This mod's own: parts of textures and
// motion vectors of any size for every input, vectors with the jitter in them, depth and motion for the upscaler.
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
	const float2 moved = InMotion.Load(At(2, int2((id.xy * 2 + 1) * motionSize / (uint2(size.xy) * 2)))) * motion.xy + motion.zw;

	const float3 color = Light(InColor.Load(At(0, p)).rgb);
	const float3 before = (flags & 128u) ? Light(InBeforeParticles.Load(At(9, p)).rgb) : color;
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

cbuffer Constants : register(b0)
{
	float4 matrices[12];
	float4 size;
	float4 motion;
	float4 depthIs;
	float4 split;
};

[numthreads(8, 8, 1)]
void ComposeCS(uint3 id : SV_DispatchThreadID)
{
	const int2 p = int2(id.xy);
	if (any(p >= int2(size.xy)))
		return;
	float3 diffuse = Diffuse.Load(int3(p, 0)).rgb * DiffuseAlbedo.Load(int3(p, 0)).rgb;
	float3 specular = Specular.Load(int3(p, 0)).rgb * SpecularAlbedo.Load(int3(p, 0)).rgb;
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

} // namespace rr
