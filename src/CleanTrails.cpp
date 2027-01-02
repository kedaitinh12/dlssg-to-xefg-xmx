// SPDX-License-Identifier: GPL-3.0-or-later
#include "CleanTrails.h"

#include "CleanTrailsPolicy.h"
#include "D3DCompilerLoader.h"
#include "HudShaderCache.h"
#include "HudTierPass.h"
#include "Log.h"
#include "MfgPort/OpticalD3d12Policy.h"
#include "StackRoom.h"
#include "Util.h"

#include <d3dcompiler.h>

#include <algorithm>
#include <iterator>
#include <memory>
#include <utility>

namespace
{
	using Microsoft::WRL::ComPtr;

	constexpr char kCleanTrailsHlsl[] = R"(
cbuffer Constants : register(b0)
{
	int2 size;
	int2 vectorBase, vectorSize, depthBase; // of the later real frame's
	float2 vectorScale;                     // of a vector, in pixels of the picture
	int2 vectorBaseThen, vectorSizeThen, depthBaseThen; // of the earlier one's
	float2 vectorScaleThen;
	float2 nearness; // x + y * depth is 1 / distance, in some unit
	float time;      // of a generated frame between the two
	int tile;        // pixels
	uint parts;      // 1: there are pictures without interface, 2: and the earlier one's vectors. To look at: 4: what is mended in color, 8: only the right half
};
Texture2D<float4> shown : register(t0), before : register(t1), alone : register(t2), aloneThen : register(t3), vectors : register(t4), vectorsThen : register(t5);
Texture2D<float> depths : register(t6), depthsThen : register(t7);
RWByteAddressBuffer words : register(u0);
RWTexture2D<float4> made : register(u1); // a generated frame
SamplerState between : register(s0);

static const float Same = 1.15; // surfaces whose distances differ by less aren't told apart
static const float Least = 2.0; // pixels between the ways of two surfaces, for a trail to be seen
static const int Reach = 3;     // tiles around something that moves that its trail may be in
static const uint None = 0xffffffff;
static const uint Wrong = 0xfffffffe; // in place of a texel: the game's vectors don't fit the pictures here
static const int Aside = 4;           // of the sixteen looks at a place, those that fit worst don't count: a part of it can be interface

int2 Tiles() { return (size + tile - 1) / tile; }
// For each tile: the farthest and the nearest thing in it, and for each one again: what is around it (Spread)
uint Place(int2 at, uint part) { return (uint(at.y * Tiles().x + at.x) + part * uint(Tiles().x * Tiles().y)) * 16; }
bool In(float2 p) { return all(p >= 0.0) && all(p < float2(size)); }
bool Alike(float3 a, float3 b) { return all(abs(a - b) <= 0.006 * max(1.0, max(a, b))); }

int2 Texel(float2 p) { return clamp(int2(floor(p * vectorSize / size)), 0, vectorSize - 1); }
int2 TexelThen(float2 p) { return clamp(int2(floor(p * vectorSizeThen / size)), 0, vectorSizeThen - 1); }
float Away(int2 t) { return 1.0 / max(nearness.x + nearness.y * depths.Load(int3(depthBase + t, 0)), 1e-7); }
float AwayThen(int2 t) { return 1.0 / max(nearness.x + nearness.y * depthsThen.Load(int3(depthBaseThen + t, 0)), 1e-7); }
// From a pixel to where it was a frame earlier
float2 Way(int2 t) { return vectors.Load(int3(vectorBase + t, 0)).xy * vectorScale; }
float2 WayThen(int2 t) { return vectorsThen.Load(int3(vectorBaseThen + t, 0)).xy * vectorScaleThen; }

// The nearest around a place, by a texel: a vector and a depth at a rim needn't be of the same surface
float Nearest(int2 t)
{
	float z = Away(t);
	z = min(z, min(Away(clamp(t + int2(1, 0), 0, vectorSize - 1)), Away(clamp(t - int2(1, 0), 0, vectorSize - 1))));
	return min(z, min(Away(clamp(t + int2(0, 1), 0, vectorSize - 1)), Away(clamp(t - int2(0, 1), 0, vectorSize - 1))));
}
float NearestThen(int2 t)
{
	float z = AwayThen(t);
	z = min(z, min(AwayThen(clamp(t + int2(1, 0), 0, vectorSizeThen - 1)), AwayThen(clamp(t - int2(1, 0), 0, vectorSizeThen - 1))));
	return min(z, min(AwayThen(clamp(t + int2(0, 1), 0, vectorSizeThen - 1)), AwayThen(clamp(t - int2(0, 1), 0, vectorSizeThen - 1))));
}

// Behind the tiles: how many places the vectors were held against the pictures at, and how many didn't fit
uint Votes() { return Place(int2(0, 0), 2); }
// Interface, where there is no picture without it
bool Still(int2 p) { return Alike(shown.Load(int3(p, 0)).rgb, before.Load(int3(p, 0)).rgb); }
float Light(float3 c) { const float l = dot(max(c, 0.0), float3(0.3, 0.6, 0.1)); return l / (0.3 + l); }

// Whether the game's vector at a texel leads to what is there, by the two pictures: a game's vectors can leave something out, or the camera's own motion.
// What is taken by such a vector is from the wrong place, and XeFG's blend is better. How light both are doesn't count. What was hidden can't be told: it fits
// It goes by how alike the two change from look to look, not by how far apart they are: under a see-through panel the scene is the same, only weaker
bool Fits(int2 t, inout uint2 votes)
{
	const bool moves = max(abs(Way(t).x), abs(Way(t).y)) >= 1.0;
	const float2 p = (t + 0.5) * size / vectorSize, q = p + Way(t);
	const float z = Away(t);
	float a[16], b[16], weight[16], all = 0.0, aside = 0.0, bside = 0.0;
	int i;
	[unroll] for (i = 0; i < 16; i++)
	{
		const float2 off = (float2(i % 4, i / 4) - 1.5) * (tile * 0.5), here = p + off, there = q + off;
		weight[i] = 0.0;
		a[i] = b[i] = 0.0;
		[branch] if (In(here) && In(there))
		{
			const float now = Away(Texel(here)), then = AwayThen(TexelThen(there));
			if (max(max(now, then), z) <= min(min(now, then), z) * Same)
			{
				if ((parts & 1) != 0)
				{
					weight[i] = 1.0;
					a[i] = Light(alone.Load(int3(int2(here), 0)).rgb);
					b[i] = Light(aloneThen.SampleLevel(between, there / size, 0.0).rgb);
				}
				else if (!moves || !(Still(int2(here)) || Still(int2(there))))
				{
					weight[i] = 1.0;
					a[i] = Light(shown.Load(int3(int2(here), 0)).rgb);
					b[i] = Light(before.SampleLevel(between, there / size, 0.0).rgb);
				}
			}
		}
		all += weight[i];
	}
	if (all < 8.0)
		return true;
	[loop] for (int left = 0; left < Aside && all > 8.0; left++)
	{
		int worst = 0;
		float most = -1.0;
		[unroll] for (i = 0; i < 16; i++)
		{
			const float off = abs(a[i] - b[i]);
			if (weight[i] > 0.0 && off > most)
			{
				most = off;
				worst = i;
			}
		}
		[unroll] for (i = 0; i < 16; i++)
			if (i == worst)
				weight[i] = 0.0;
		all -= 1.0;
	}
	[unroll] for (i = 0; i < 16; i++)
	{
		aside += weight[i] * a[i];
		bside += weight[i] * b[i];
	}
	aside /= all;
	bside /= all;
	float both = 0.0, detail = 0.0;
	float2 each = 0.0;
	[unroll] for (i = 0; i < 16; i++)
	{
		const float one = weight[i] * (a[i] - aside), other = weight[i] * (b[i] - bside);
		both += one * other;
		each += float2(one * one, other * other);
		detail += 0.5 * (abs(one) + abs(other));
	}
	if (detail < 0.01 * all) // too plain to say anything
		return true;
	const bool fits = both >= 0.3 * sqrt(each.x * each.y);
	votes += uint2(1, fits ? 0 : 1);
	return fits;
}

// A thread for each tile: at most 8 x 8 of its texels
[numthreads(8, 8, 1)]
void TrailTilesCS(uint3 id : SV_DispatchThreadID)
{
	const int2 at = int2(id.xy);
	if (any(at >= Tiles()))
		return;
	if (all(at == 0))
		words.Store2(Votes(), uint2(0, 0));
	const float2 texels = float2(vectorSize) / size;
	const int2 from = clamp(int2(floor(at * tile * texels + 0.5)), 0, vectorSize - 1);
	const int2 to = clamp(int2(floor((at + 1) * tile * texels + 0.5)), from + 1, vectorSize);
	const int2 stride = (to - from + 7) / 8;
	float farthest = -1.0, nearest = 1e30;
	uint2 which = 0;
	[loop] for (int y = from.y; y < to.y; y += stride.y)
		[loop] for (int x = from.x; x < to.x; x += stride.x)
		{
			const float z = Away(int2(x, y));
			const uint here = uint(x) | uint(y) << 16;
			if (z > farthest)
			{
				farthest = z;
				which.x = here;
			}
			if (z < nearest)
			{
				nearest = z;
				which.y = here;
			}
		}
	words.Store4(Place(at, 0), uint4(which, asuint(farthest), asuint(nearest)));
}

// The nearest thing within reach of a tile, and what is behind it: the closest that there is
[numthreads(8, 8, 1)]
void TrailSpreadCS(uint3 id : SV_DispatchThreadID)
{
	const int2 at = int2(id.xy);
	if (any(at >= Tiles()))
		return;
	float nearest = 1e30, farther = 0.0;
	uint2 which = None;
	int i;
	[loop] for (i = 0; i < (2 * Reach + 1) * (2 * Reach + 1); i++)
	{
		const int2 p = at + int2(i % (2 * Reach + 1), i / (2 * Reach + 1)) - Reach;
		if (any(p < 0) || any(p >= Tiles()))
			continue;
		const uint4 t = words.Load4(Place(p, 0));
		if (asfloat(t.w) < nearest)
		{
			nearest = asfloat(t.w);
			which.y = t.y;
		}
	}
	int closest = 1 << 20;
	[loop] for (i = 0; i < (2 * Reach + 1) * (2 * Reach + 1); i++)
	{
		const int2 off = int2(i % (2 * Reach + 1), i / (2 * Reach + 1)) - Reach, p = at + off;
		if (any(p < 0) || any(p >= Tiles()) || dot(off, off) >= closest)
			continue;
		const uint4 t = words.Load4(Place(p, 0));
		if (asfloat(t.z) > nearest * Same)
		{
			closest = dot(off, off);
			farther = asfloat(t.z);
			which.x = t.x;
		}
	}
	if (which.x != None)
	{
		const float2 apart = abs(Way(int2(which.x & 0xffff, which.x >> 16)) - Way(int2(which.y & 0xffff, which.y >> 16)));
		if (max(apart.x, apart.y) < Least)
			which.x = None;
	}
	uint2 votes = 0;
	if (which.x != None)
	{
		if (!Fits(int2(which.x & 0xffff, which.x >> 16), votes))
			which.x = Wrong;
	}
	else
	{
		// At the picture's edge what is there came in, or goes out: the place beside it is in both
		float2 middle = (at + 0.5) * tile;
		const float2 inside = min(middle, size - middle), way = Way(Texel(middle));
		if (min(inside.x, inside.y) <= size.y * 0.25 && max(abs(way.x), abs(way.y)) >= 1.0)
		{
			if (!In(middle + way))
				middle -= way;
			if (In(middle) && !Fits(Texel(middle), votes))
				which.x = Wrong;
		}
	}
	if (votes.x != 0)
	{
		uint was;
		words.InterlockedAdd(Votes(), votes.x, was);
		words.InterlockedAdd(Votes() + 4, votes.y, was);
	}
	words.Store4(Place(at, 1), uint4(which, asuint(farther), asuint(nearest)));
}

static const float3 Trail = float3(0.7, 0.05, 0.05), Edge = float3(0.05, 0.2, 0.7), Left = float3(0.6, 0.5, 0.05);
float4 Marked(float4 color, float3 by) { return (parts & 4) != 0 ? float4(lerp(color.rgb, by, 0.5), color.a) : color; }

[numthreads(8, 8, 1)]
void TrailFillCS(uint3 id : SV_DispatchThreadID)
{
	const int2 at = int2(id.xy);
	if (any(at >= size))
		return;
	if ((parts & 8) != 0 && at.x <= size.x / 2)
	{
		if (at.x >= size.x / 2 - 1)
			made[at] = float4(0.7, 0.7, 0.7, 1.0);
		return;
	}
	const float2 p = at + 0.5;
	const uint4 around = words.Load4(Place(int2(id.xy / uint(tile)), 1));
	// Where they don't fit, or nowhere if they don't at half of the places
	const uint2 votes = words.Load2(Votes());
	if (around.x == Wrong || (votes.x >= 16 && votes.y * 2 > votes.x))
	{
		if ((parts & 4) != 0 && around.x == Wrong)
			made[at] = Marked(lerp(before.Load(int3(at, 0)), shown.Load(int3(at, 0)), time), Left);
		return;
	}
	const bool trail = around.x != None;
	float2 way, from = p; // of what is there if it isn't the nearest thing, and where that is seen
	float away;
	if (trail)
	{
		// Is it the nearest thing, by its own way, in one of the two? That's XeFG's, which is good at what both have
		const float limit = asfloat(around.w) * Same;
		const float2 its = Way(int2(around.y & 0xffff, around.y >> 16)), later = p - its * (1.0 - time), earlier = p + its * time;
		if ((In(later) && Nearest(Texel(later)) < limit) || (In(earlier) && NearestThen(TexelThen(earlier)) < limit))
			return;
		const int2 t = int2(around.x & 0xffff, around.x >> 16);
		way = Way(t);
		away = asfloat(around.z);
		from = (t + 0.5) * size / vectorSize;
	}
	else
	{
		const float2 inside = min(p, size - p);
		if (min(inside.x, inside.y) > size.y * 0.25)
			return;
		way = Way(Texel(p));
		away = Away(Texel(p));
	}
	float2 later = p - way * (1.0 - time), earlier = p + way * time;
	const bool inLater = In(later), inEarlier = In(earlier);
	bool takeLater = inLater;
	if (inLater == inEarlier)
	{
		if (!inLater || !trail)
			return;
		const float now = Away(Texel(later)), then = AwayThen(TexelThen(earlier));
		if (max(now, then) <= min(now, then) * Same)
			return; // both have it
		takeLater = now > then;
	}
	// Where it is there exactly: by the vectors at that place, as those of a road aren't the same everywhere
	int i;
	if (takeLater)
	{
		[unroll] for (i = 0; i < 2; i++)
		{
			const int2 t = Texel(later);
			if (Away(t) >= away * 0.7)
				later = p - Way(t) * (1.0 - time);
		}
	}
	else if ((parts & 2) != 0)
	{
		// The earlier frame's vectors are of the frame before it: how they change from place to place is much the same
		const int2 t0 = TexelThen(from + way);
		const float2 there = WayThen(t0);
		const float awayThere = AwayThen(t0);
		[unroll] for (i = 0; i < 2; i++)
		{
			const int2 t = TexelThen(earlier);
			const float z = AwayThen(t);
			if (max(z, awayThere) <= min(z, awayThere) * 2.0)
				earlier = p + (way + WayThen(t) - there) * time;
		}
	}
	const float2 source = takeLater ? later : earlier;
	if (!In(source))
		return;
	const int2 s = int2(source);
	const float4 here = shown.Load(int3(at, 0)), hereThen = before.Load(int3(at, 0));
	const float4 there = takeLater ? shown.Load(int3(s, 0)) : before.Load(int3(s, 0));
	[branch] if ((parts & 1) != 0)
	{
		// Neither onto the interface nor from it
		if (!Alike(here.rgb, alone.Load(int3(at, 0)).rgb) || !Alike(hereThen.rgb, aloneThen.Load(int3(at, 0)).rgb) ||
			!Alike(there.rgb, takeLater ? alone.Load(int3(s, 0)).rgb : aloneThen.Load(int3(s, 0)).rgb))
			return;
	}
	else
	{
		// What stays as it is in both is interface, or as plain as a clear sky: right as it is either way
		if (Alike(here.rgb, hereThen.rgb))
		{
			made[at] = Marked(lerp(hereThen, here, time), trail ? Trail : Edge);
			return;
		}
		// And where it would come from: only if it's plain, and not from an interface that the picture's edge has
		if (Alike(there.rgb, takeLater ? before.Load(int3(s, 0)).rgb : shown.Load(int3(s, 0)).rgb))
		{
			if (!trail)
				return;
			[unroll] for (i = 0; i < 4; i++)
			{
				const int2 q = clamp(s + int2(i == 0 ? 2 : i == 1 ? -2 : 0, i == 2 ? 2 : i == 3 ? -2 : 0), 0, size - 1);
				if (!Alike(there.rgb, takeLater ? shown.Load(int3(q, 0)).rgb : before.Load(int3(q, 0)).rgb))
					return;
			}
		}
	}
	made[at] = Marked(takeLater ? shown.SampleLevel(between, source / size, 0.0) : before.SampleLevel(between, source / size, 0.0), trail ? Trail : Edge);
}
)";

	enum Pass : uint32_t { kTiles, kSpread, kFill };
	struct Source { const char* text; size_t length; const char* entry; };
	constexpr Source kSources[] = {
		{ kCleanTrailsHlsl, sizeof(kCleanTrailsHlsl) - 1, "TrailTilesCS" },
		{ kCleanTrailsHlsl, sizeof(kCleanTrailsHlsl) - 1, "TrailSpreadCS" },
		{ kCleanTrailsHlsl, sizeof(kCleanTrailsHlsl) - 1, "TrailFillCS" },
	};

	using Constants = CleanTrailsPolicy::Constants;
	constexpr uint32_t kConstants = sizeof(Constants) / 4u;

	CleanTrailsPolicy::Side SideOf(const CleanTrails::Side& side, uint32_t width, uint32_t height) noexcept
	{
		return CleanTrailsPolicy::SideOf(side.vectorBase, side.vectorSize, side.depthBase, side.vectorScale, width, height);
	}

	Constants ConstantsOf(const CleanTrails::Input& in, float time) noexcept
	{
		return CleanTrailsPolicy::Make(in.width, in.height, SideOf(in.now, in.width, in.height), SideOf(in.before, in.width, in.height), in.inverted, in.nearPlane,
			in.farPlane, (in.now.alone && in.before.alone ? CleanTrailsPolicy::kWhole : 0u) | (in.before.vectors ? CleanTrailsPolicy::kVectorsThen : 0u) |
			CleanTrailsPolicy::ShownParts(in.show), time);
	}

	DXGI_FORMAT VectorView(DXGI_FORMAT format) noexcept
	{
		switch (format)
		{
		case DXGI_FORMAT_R16G16_TYPELESS:
		case DXGI_FORMAT_R16G16_FLOAT: return DXGI_FORMAT_R16G16_FLOAT;
		case DXGI_FORMAT_R32G32_TYPELESS:
		case DXGI_FORMAT_R32G32_FLOAT: return DXGI_FORMAT_R32G32_FLOAT;
		case DXGI_FORMAT_R16G16B16A16_TYPELESS:
		case DXGI_FORMAT_R16G16B16A16_FLOAT: return DXGI_FORMAT_R16G16B16A16_FLOAT;
		case DXGI_FORMAT_R32G32B32A32_TYPELESS:
		case DXGI_FORMAT_R32G32B32A32_FLOAT: return DXGI_FORMAT_R32G32B32A32_FLOAT;
		default: return DXGI_FORMAT_UNKNOWN;
		}
	}

	DXGI_FORMAT PictureView(DXGI_FORMAT format) noexcept
	{
		return static_cast<DXGI_FORMAT>(OpticalD3d12Policy::HudPictureCopyFormat(static_cast<uint32_t>(format)));
	}

	void Transit(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) noexcept
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition = { resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after };
		list->ResourceBarrier(1u, &b);
	}

	void Written(ID3D12GraphicsCommandList* list, ID3D12Resource* resource) noexcept
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		b.UAV.pResource = resource;
		list->ResourceBarrier(1u, &b);
	}

	// The GPU may still be using it
	template <class T>
	void LetGo(ComPtr<T>& object)
	{
		if (object)
			DeferredDestroy::Add(std::make_shared<ComPtr<T>>(std::move(object)));
		object.Reset();
	}
} // namespace

std::atomic<CleanTrails::State> CleanTrails::state{ CleanTrails::State::Waiting };

void CleanTrails::Reset() noexcept
{
	try
	{
		LetGo(words_);
		LetGo(heap_);
		for (auto& pipeline : pipelines_)
			LetGo(pipeline);
		LetGo(root_);
	}
	catch (...)
	{
	}
	device_.Reset();
	last_ = {};
	width_ = height_ = 0u;
	failed_ = false;
}

bool CleanTrails::EnsurePasses()
{
	if (heap_)
		return true;
	D3D12_DESCRIPTOR_RANGE ranges[2]{};
	ranges[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kRead, 0u, 0u, 0u };
	ranges[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1u, 1u, 0u, kRead };
	D3D12_ROOT_PARAMETER p[3]{};
	p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	p[0].Constants = { 0u, 0u, kConstants };
	p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	p[1].DescriptorTable = { 2u, ranges };
	p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
	p[2].Descriptor = { 0u, 0u };
	D3D12_STATIC_SAMPLER_DESC smooth{};
	smooth.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
	smooth.AddressU = smooth.AddressV = smooth.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
	smooth.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
	smooth.MaxLOD = D3D12_FLOAT32_MAX;
	D3D12_ROOT_SIGNATURE_DESC rd{};
	rd.NumParameters = 3u;
	rd.pParameters = p;
	rd.NumStaticSamplers = 1u;
	rd.pStaticSamplers = &smooth;
	ComPtr<ID3DBlob> blob, error;
	if (FAILED(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) ||
		FAILED(device_->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(root_.ReleaseAndGetAddressOf()))))
		return false;
	static_assert(std::size(kSources) == kPasses);
	for (uint32_t i = 0u; i < kPasses; ++i)
	{
		const auto& pass = kSources[i];
		ComPtr<ID3DBlob> code;
		D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
		pd.pRootSignature = root_.Get();
		const auto hit = hud_shaders::FindPrecompiledHudShader(pass.text, pass.length, pass.entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3);
		pd.CS = { hit.bytes, hit.size };
		if (!hit.bytes)
		{
			const auto compile = LoadSystemD3DCompile();
			if (!compile || FAILED(compile(pass.text, pass.length, "CleanTrails.hlsl", nullptr, nullptr, pass.entry, "cs_5_0",
				D3DCOMPILE_OPTIMIZATION_LEVEL3, 0u, &code, &error)))
			{
				badEntry_ = pass.entry;
				return false;
			}
			pd.CS = { code->GetBufferPointer(), code->GetBufferSize() };
		}
		if (badResult_ = stack_room::ComputePipeline(device_, &pd, IID_PPV_ARGS(pipelines_[i].ReleaseAndGetAddressOf())); FAILED(badResult_))
		{
			badEntry_ = pass.entry;
			return false;
		}
	}
	D3D12_DESCRIPTOR_HEAP_DESC hd{};
	hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
	hd.NumDescriptors = kSets * kViews;
	hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
	step_ = device_->GetDescriptorHandleIncrementSize(hd.Type);
	return SUCCEEDED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap_)));
}

bool CleanTrails::EnsureWords(uint32_t width, uint32_t height)
{
	if (words_ && width_ == width && height_ == height)
		return true;
	LetGo(words_);
	D3D12_HEAP_PROPERTIES heap{};
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC desc{};
	desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
	desc.Width = CleanTrailsPolicy::BufferBytes(width, height);
	desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1u;
	desc.SampleDesc.Count = 1u;
	desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
	desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	if (badResult_ = device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&words_)); FAILED(badResult_))
		return false;
	width_ = width;
	height_ = height;
	return true;
}

// How the passes see what they read, in the order that the shader has it. False: something can't be read
bool CleanTrails::Formats(const Input& in, DXGI_FORMAT (&formats)[kRead]) noexcept
{
	const auto of = [](ID3D12Resource* resource) { return resource->GetDesc().Format; };
	const bool whole = in.now.alone && in.before.alone;
	formats[0] = PictureView(of(in.now.picture));
	formats[1] = PictureView(of(in.before.picture));
	formats[2] = whole ? PictureView(of(in.now.alone)) : formats[0];
	formats[3] = whole ? PictureView(of(in.before.alone)) : formats[0];
	formats[4] = VectorView(of(in.now.vectors));
	formats[5] = in.before.vectors ? VectorView(of(in.before.vectors)) : formats[4];
	formats[6] = HudTierPass::MvEdgeFixDepthSrvFormat(of(in.now.depth));
	formats[7] = HudTierPass::MvEdgeFixDepthSrvFormat(of(in.before.depth));
	return formats[0] == formats[1] && std::none_of(std::begin(formats), std::end(formats), [](DXGI_FORMAT f) { return f == DXGI_FORMAT_UNKNOWN; });
}

// Everything that a pass needs but its pipeline. frame: a generated one, or none
void CleanTrails::Bind(ID3D12GraphicsCommandList* list, ID3D12Resource* frame, float time) noexcept
{
	auto cpu = heap_->GetCPUDescriptorHandleForHeapStart();
	auto gpu = heap_->GetGPUDescriptorHandleForHeapStart();
	const uint32_t at = (sets_++ % kSets) * kViews;
	cpu.ptr += static_cast<SIZE_T>(at) * step_;
	gpu.ptr += static_cast<UINT64>(at) * step_;
	const Constants constants = ConstantsOf(last_, time);
	const bool whole = (constants.parts & CleanTrailsPolicy::kWhole) != 0u;
	ID3D12Resource* const read[kRead] = { last_.now.picture, last_.before.picture, whole ? last_.now.alone : nullptr, whole ? last_.before.alone : nullptr,
		last_.now.vectors, last_.before.vectors, last_.now.depth, last_.before.depth };
	for (uint32_t i = 0u; i < kRead; ++i)
	{
		D3D12_SHADER_RESOURCE_VIEW_DESC view{};
		view.Format = lastViews_[i];
		view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		view.Texture2D.MipLevels = 1u;
		device_->CreateShaderResourceView(read[i], &view, cpu);
		cpu.ptr += step_;
	}
	D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
	view.Format = lastViews_[0];
	view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
	device_->CreateUnorderedAccessView(frame, nullptr, &view, cpu);
	ID3D12DescriptorHeap* heaps[] = { heap_.Get() };
	list->SetDescriptorHeaps(1u, heaps);
	list->SetComputeRootSignature(root_.Get());
	list->SetComputeRoot32BitConstants(0u, kConstants, &constants, 0u);
	list->SetComputeRootDescriptorTable(1u, gpu);
	list->SetComputeRootUnorderedAccessView(2u, words_->GetGPUVirtualAddress());
}

bool CleanTrails::Record(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Input& in) noexcept
{
	try
	{
		last_ = {};
		if (!device || !list || !in.width || !in.height || !in.now.vectors)
			return false;
		for (const auto* side : { &in.now, &in.before })
		{
			if (!side->picture || !side->depth || !side->vectorSize[0] || !side->vectorSize[1] || side->vectorScale[0] == 0.0f || side->vectorScale[1] == 0.0f)
				return false;
			const auto desc = side->picture->GetDesc();
			if (desc.Width != in.width || desc.Height != in.height || side->vectorSize[0] > 0xffffu || side->vectorSize[1] > 0xffffu)
				return false;
		}
		if (device_ && device_.Get() != device)
			Reset();
		device_ = device;
		if (failed_)
			return false;
		DXGI_FORMAT formats[kRead]{};
		if (!Formats(in, formats) || !HudTierPass::IsUavCompatibleFormat(formats[0]))
		{
			if (state.exchange(State::Unreadable, std::memory_order_relaxed) != State::Unreadable)
			{
				const auto of = [](ID3D12Resource* resource) { return resource ? static_cast<uint32_t>(resource->GetDesc().Format) : 0u; };
				Log::Info("clean_trails \"state\":\"unreadable\",\"picture\":\"{} {}\",\"hudless\":\"{} {}\",\"vectors\":\"{} {}\",\"depth\":\"{} {}\"", of(in.now.picture), of(in.before.picture), of(in.now.alone),
					of(in.before.alone), of(in.now.vectors), of(in.before.vectors), of(in.now.depth), of(in.before.depth));
			}
			return false;
		}
		if (const char* const what = !EnsurePasses() ? "passes" : !EnsureWords(in.width, in.height) ? "buffer" : nullptr)
		{
			LetGo(heap_);
			failed_ = true;
			state.store(State::Failed, std::memory_order_relaxed);
			Log::Warn("clean_trails \"state\":\"failed\",\"what\":\"{}\",\"entry\":\"{}\",\"hr\":\"{:08X}\"", what, badEntry_ ? badEntry_ : "", static_cast<uint32_t>(badResult_));
			return false;
		}
		last_ = in;
		std::copy(std::begin(formats), std::end(formats), lastViews_);

		Transit(list, words_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		Bind(list, nullptr, 0.0f);
		const uint32_t tile = CleanTrailsPolicy::TileOf(in.height) * 8u;
		for (const Pass pass : { kTiles, kSpread })
		{
			list->SetPipelineState(pipelines_[pass].Get());
			list->Dispatch((in.width + tile - 1u) / tile, (in.height + tile - 1u) / tile, 1u);
			if (pass == kTiles)
				Written(list, words_.Get());
		}
		Transit(list, words_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
		if (state.exchange(State::On, std::memory_order_relaxed) != State::On)
		{
			const Constants c = ConstantsOf(in, 0.0f);
			Log::Info("clean_trails \"state\":\"on\",\"size\":\"{}x{}\",\"vectors\":\"{}x{}\",\"scale\":\"{:.3f} {:.3f}\",\"inverted\":{},\"nearness\":\"{:.6f} {:.0f}\",\"tile\":{},\"hudless\":{}",
				in.width, in.height, c.now.vectorSize[0], c.now.vectorSize[1], c.now.vectorScale[0], c.now.vectorScale[1], in.inverted, c.nearness[0], c.nearness[1], c.tile, (c.parts & CleanTrailsPolicy::kWhole) != 0u);
		}
		return true;
	}
	catch (...) // out of memory
	{
		last_ = {};
		failed_ = true;
		state.store(State::Failed, std::memory_order_relaxed);
		return false;
	}
}

void CleanTrails::Fill(ID3D12GraphicsCommandList* list, ID3D12Resource* frame, float time) noexcept
{
	if (failed_ || !heap_ || !words_ || !list || !frame || !last_.now.picture || !(time > 0.0f) || !(time < 1.0f))
		return;
	const auto desc = frame->GetDesc();
	if (desc.Width != last_.width || desc.Height != last_.height || !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) || PictureView(desc.Format) != lastViews_[0])
		return;
	Written(list, frame);
	Transit(list, words_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	Bind(list, frame, time);
	list->SetPipelineState(pipelines_[kFill].Get());
	list->Dispatch((last_.width + 7u) / 8u, (last_.height + 7u) / 8u, 1u);
	Transit(list, words_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
	Written(list, frame);
}
