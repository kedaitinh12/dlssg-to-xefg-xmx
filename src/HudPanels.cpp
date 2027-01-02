// SPDX-License-Identifier: GPL-3.0-or-later
#include "HudPanels.h"

#include "D3DCompilerLoader.h"
#include "HudShaderCache.h"
#include "HudTierPass.h"
#include "Log.h"
#include "MfgPort/OpticalD3d12Policy.h"
#include "StackRoom.h"
#include "Util.h"

#include <d3dcompiler.h>

#include <cstddef>
#include <iterator>
#include <memory>
#include <utility>

namespace
{
	using Microsoft::WRL::ComPtr;

	constexpr char kHudPanelsHlsl[] = R"(
cbuffer Constants : register(b0)
{
	int2 size, vectorBase, vectorSize, depthBase;
	float2 vectorScale; // of a vector, in pixels of the picture
	float nearest;      // the depth of what is in front of everything
	float time;         // of a generated frame between the two
};
Texture2D<float4> shown : register(t0), before : register(t1), vectors : register(t2);
Texture2D<float> depths : register(t3);
RWByteAddressBuffer words : register(u0);
RWTexture2D<float2> vectorsOut : register(u1);
RWTexture2D<float> depthsOut : register(u2);
RWTexture2D<float4> made : register(u3); // a generated frame

static const int Reach = 40, Side = 2 * Reach + 1; // how far something goes in a frame, at most
static const uint Bins = uint(Side * Side), Kept = 8, Room = 128;
// In words: how many cells say each way, how surely, the ways that are taken, counts for the log, and the tiles
static const uint Chosen = 2 * Bins, Counts = Chosen + Kept, Found = Counts + 6;
static const uint Fewest = 4;  // cells of 16 x 16 pixels that go one way, for a panel
static const int Far = 48;     // tiles that a plain part of a panel may be wide
static const uint Marks = 6;   // pixels that stay, in 3 x 3 tiles, for a mark

float3 Now(int2 p) { return shown.Load(int3(p, 0)).rgb; }
float3 Then(int2 p) { return before.Load(int3(p, 0)).rgb; }
float Sum(float3 c) { return c.r + c.g + c.b; }
// The same but for a last digit
bool Same(float3 a, float3 b) { return all(abs(a - b) <= 0.006 * max(1.0, max(a, b))); }
int2 Tiles() { return (size + 7) / 8; }
int2 Way(uint bin) { return int2(int(bin) % Side, int(bin) / Side) - Reach; }
// To where the game says that a pixel was
float2 Told(int2 p) { return vectors.Load(int3(vectorBase + clamp(p * vectorSize / size, 0, vectorSize - 1), 0)).xy * vectorScale; }

// 8 x 8 pixels. 0: plain. 1: they stand still, or go more or less as the game says. 2: neither
uint Look(int2 at)
{
	float low = 1e9, high = -1e9, off = 0.0, spread = 0.0, mean = 0.0;
	bool still = true;
	int i;
	for (i = 0; i < 64; i++)
		mean += Sum(Now(at + int2(i & 7, i >> 3))) / 64.0;
	const int2 way = int2(round(clamp(Told(at + 4), -4096.0, 4096.0)));
	for (i = 0; i < 64; i++)
	{
		const int2 p = at + int2(i & 7, i >> 3);
		const float3 here = Now(p);
		const float light = Sum(here);
		low = min(low, light);
		high = max(high, light);
		spread += abs(light - mean);
		still = still && Same(here, Then(p));
		off += Sum(abs(here - Then(clamp(p + way, 0, size - 1))));
	}
	if (high - low < 0.08 * max(1.0, high))
		return 0;
	return still || off < 0.3 * spread + 0.4 ? 1 : 2;
}

// Which ways a cell may have come, all of them: lines and dots are the same in many places
[numthreads(8, 8, 1)]
void SlideSeekCS(uint3 id : SV_DispatchThreadID)
{
	const int2 at = int2(id.xy) * 16;
	if (any(at + 8 > size) || Look(at) != 2)
		return;
	uint was;
	words.InterlockedAdd((Counts + 2) * 4, 1, was); // nothing explains it
	// The two pixels that few others look like
	int dark = 0, bright = 0, i;
	float low = 1e9, high = -1e9;
	for (i = 0; i < 64; i++)
	{
		const float light = Sum(Now(at + int2(i & 7, i >> 3)));
		if (light < low) { low = light; dark = i; }
		if (light > high) { high = light; bright = i; }
	}
	const int2 first = at + int2(dark & 7, dark >> 3), second = at + int2(bright & 7, bright >> 3);
	const float3 one = Now(first), other = Now(second);
	// Counted first, then said: how surely depends on how many there are
	uint count = 0;
	for (uint turn = 0; turn < 2; turn++)
	{
		if (turn == 1)
		{
			if (count == 0 || count > Room)
				return;
			words.InterlockedAdd((Counts + 3) * 4, 1, was); // and it was somewhere else
		}
		[loop] for (int y = max(-Reach, -at.y); y <= min(Reach, size.y - 8 - at.y); y++)
			[loop] for (int x = max(-Reach, -at.x); x <= min(Reach, size.x - 8 - at.x); x++)
			{
				const int2 way = int2(x, y);
				[branch] if (Same(one, Then(first + way)) && Same(other, Then(second + way)))
				{
					bool same = true;
					[loop] for (i = 0; i < 64 && same; i++)
						same = Same(Now(at + int2(i & 7, i >> 3)), Then(at + int2(i & 7, i >> 3) + way));
					[branch] if (same && turn == 0)
						count++;
					else if (same)
					{
						// What else around has come that way tells it from the others: they put something of the scene in place of the panel's edge
						uint more = 8;
						[loop] for (i = 0; i < 64; i++)
						{
							const int2 p = clamp(at - 12 + int2(i & 7, i >> 3) * 4, 0, size - 1);
							more += Same(Now(p), Then(clamp(p + way, 0, size - 1))) ? 1 : 0;
						}
						const uint bin = uint((y + Reach) * Side + x + Reach);
						words.InterlockedAdd(bin * 4, 1, was);
						words.InterlockedAdd((Bins + bin) * 4, 16384 * more / (72 * max(count, 1)), was);
					}
				}
			}
	}
}

// The ways that most is said for, one after the other. Each thread has a row
groupshared uint rowSure[81], rowBin[81]; // Side
[numthreads(81, 1, 1)]
void SlidePickCS(uint3 id : SV_DispatchThreadID)
{
	const uint row = id.x * uint(Side);
	uint sure = 0xffffffff, taken = 0, i, k;
	[unroll] for (k = 0; k < Kept; k++)
	{
		// The first of what comes after the last one
		uint most = 0, which = 0;
		[loop] for (i = 0; i < uint(Side); i++)
		{
			const uint bin = row + i, is = words.Load((Bins + bin) * 4);
			if (is > most && (is < sure || (is == sure && bin + 1 > taken)) && words.Load(bin * 4) >= Fewest)
			{
				most = is;
				which = bin + 1;
			}
		}
		rowSure[id.x] = most;
		rowBin[id.x] = which;
		GroupMemoryBarrierWithGroupSync();
		most = 0;
		which = 0;
		[loop] for (i = 0; i < uint(Side); i++)
			if (rowSure[i] > most)
			{
				most = rowSure[i];
				which = rowBin[i];
			}
		sure = most;
		taken = which;
		if (id.x == 0)
			words.Store((Chosen + k) * 4, which);
		GroupMemoryBarrierWithGroupSync();
	}
	uint was;
	[loop] for (i = 0; i < uint(Side); i++)
	{
		words.InterlockedMax((Counts + 4) * 4, words.Load((row + i) * 4), was);
		words.Store((row + i) * 4, 0);
		words.Store((Bins + row + i) * 4, 0);
	}
	if (id.x == 0)
	{
		words.Store(Counts * 4, words.Load((Counts + 2) * 4));
		words.Store((Counts + 1) * 4, words.Load((Counts + 3) * 4));
		words.Store((Counts + 2) * 4, 0);
		words.Store((Counts + 3) * 4, 0);
		words.Store((Counts + 5) * 4, 0);
	}
}

// A mark that stays where it is while the scene behind it goes on: too thin for a tile. XeFG mostly keeps it by itself, but not while a panel slides
bool Stays(int2 p)
{
	const int2 way = int2(round(clamp(Told(p), -4096.0, 4096.0)));
	if (all(abs(way) < 2))
		return false;
	const float3 here = Now(p);
	float off = 1e9;
	for (int i = 0; i < 9; i++)
		off = min(off, Sum(abs(here - Then(clamp(p + way + int2(i % 3, i / 3) - 1, 0, size - 1)))));
	if (off < 0.4 * max(1.0, Sum(here) / 3.0) || Sum(abs(here - Then(p))) > 0.1 * off)
		return false;
	// A pattern that slides is the same here and there, too
	bool slides = false;
	for (uint k = 0; k < Kept && !slides; k++)
	{
		const uint bin = words.Load((Chosen + k) * 4);
		slides = bin != 0 && Same(here, Then(clamp(p + Way(bin - 1), 0, size - 1)));
	}
	return !slides;
}

// For each tile the ways that it may have come, from the ninth bit on, one of them if nothing else can be, and above both how many pixels stay
[numthreads(8, 8, 1)]
void SlideMatchCS(uint3 id : SV_DispatchThreadID)
{
	const int2 tiles = Tiles(), at = int2(id.xy) * 8;
	if (any(int2(id.xy) >= tiles))
		return;
	uint can = 0, first = 0;
	if (all(at + 8 <= size))
		for (uint k = 0; k < Kept; k++)
		{
			const uint bin = words.Load((Chosen + k) * 4);
			if (bin == 0)
				break;
			const int2 way = Way(bin - 1);
			bool same = all(at + way >= 0) && all(at + way + 8 <= size);
			[loop] for (int i = 0; i < 64 && same; i++)
				same = Same(Now(at + int2(i & 7, i >> 3)), Then(at + int2(i & 7, i >> 3) + way));
			if (same)
			{
				can |= 256u << k;
				if (first == 0)
					first = k + 1;
			}
		}
	[branch] if (can != 0 && Look(at) == 2)
		can |= first;
	uint stay = 0;
	[branch] if (can == 0 && words.Load(Chosen * 4) != 0)
		[loop] for (int j = 0; j < 64; j++)
		{
			const int2 p = at + int2(j & 7, j >> 3);
			stay += all(p < size) && Stays(p) ? 1 : 0;
		}
	uint was;
	if (stay != 0)
		words.InterlockedAdd((Counts + 5) * 4, stay, was);
	can |= stay << 16;
	words.Store((Found + id.y * uint(tiles.x) + id.x) * 4, can);
}

uint Tile(int2 at) { const int2 tiles = Tiles(); return any(at < 0) || any(at >= tiles) ? 0 : words.Load((Found + uint(at.y * tiles.x + at.x)) * 4); }
// Whether the plain part of a panel ends at more of that panel, this way
bool Ends(int2 at, int2 go, uint k)
{
	[loop] for (int i = 1; i <= Far; i++)
	{
		const uint there = Tile(at + go * i);
		if ((there & 255) == k + 1)
			return true;
		if ((there & (256u << k)) == 0)
			return false;
	}
	return false;
}
// What is plain says nothing by itself. Between two parts of a panel it is that panel
[numthreads(8, 8, 1)]
void SlideJoinCS(uint3 id : SV_DispatchThreadID)
{
	const int2 tiles = Tiles(), at = int2(id.xy);
	if (any(at >= tiles))
		return;
	const uint here = Tile(at);
	uint is = here & 255;
	for (uint k = 0; k < Kept && is == 0 && here != 0; k++)
		if ((here & (256u << k)) != 0 && ((Ends(at, int2(-1, 0), k) && Ends(at, int2(1, 0), k)) || (Ends(at, int2(0, -1), k) && Ends(at, int2(0, 1), k))))
			is = k + 1;
	words.Store((Found + uint(tiles.x * tiles.y) + id.y * uint(tiles.x) + id.x) * 4, is);
}

uint Joined(int2 at) { const int2 tiles = Tiles(); return any(at < 0) || any(at >= tiles) ? 0 : words.Load((Found + uint(tiles.x * tiles.y + at.y * tiles.x + at.x)) * 4); }
// How far off the 3 x 3 pixels around are, in thousandths, and how many aren't the same
float2 Off(int2 p, int2 way)
{
	float2 off = 0.0;
	for (int i = 0; i < 9; i++)
	{
		const int2 q = clamp(p + int2(i % 3, i / 3) - 1, 0, size - 1);
		const float3 a = Now(q), b = Then(clamp(q + way, 0, size - 1));
		off += float2(Sum(abs(a - b)), Same(a, b) ? 0.0 : 1.0);
	}
	return off;
}
[numthreads(8, 8, 1)]
void SlideWriteCS(uint3 id : SV_DispatchThreadID)
{
	const int2 at = int2(id.xy);
	if (any(at >= vectorSize))
		return;
	const int2 p = min((2 * at + 1) * size / (2 * vectorSize), size - 1), tile = p / 8;
	float2 vec = vectors.Load(int3(vectorBase + at, 0)).xy;
	float depth = depths.Load(int3(depthBase + at, 0));
	uint is = Joined(tile);
	// The edge of a panel goes through tiles
	[branch] if (is == 0)
	{
		float least = Off(p, int2(round(clamp(vec * vectorScale, -4096.0, 4096.0)))).x + 0.01;
		for (int i = 0; i < 9; i++)
		{
			const uint other = Joined(tile + int2(i % 3, i / 3) - 1);
			if (other == 0 || other == is)
				continue;
			const int2 way = Way(words.Load((Chosen + other - 1) * 4) - 1);
			const float2 off = Off(p, way);
			if (off.y <= 3.0 && off.x <= least && Same(Now(p), Then(clamp(p + way, 0, size - 1))))
			{
				least = off.x;
				is = other;
			}
		}
	}
	if (is != 0)
	{
		vec = float2(Way(words.Load((Chosen + is - 1) * 4) - 1)) / vectorScale;
		depth = nearest;
	}
	vectorsOut[vectorBase + at] = vec;
	depthsOut[depthBase + at] = depth;
}

// Into each generated frame, where XeFG tore it: what stays there is in both real ones. To tell XeFG that it stays took what is around it along
[numthreads(8, 8, 1)]
void SlideStampCS(uint3 id : SV_DispatchThreadID)
{
	const int2 at = int2(id.xy);
	if (any(at >= size) || words.Load(Chosen * 4) == 0)
		return;
	uint around = 0;
	for (int i = 0; i < 9; i++)
		around += Tile(at / 8 + int2(i % 3, i / 3) - 1) >> 16;
	[branch] if (around >= Marks && Stays(at))
		made[at] = lerp(before.Load(int3(at, 0)), shown.Load(int3(at, 0)), time);
}
)";

	enum Pass : uint32_t { kSeek, kPick, kMatch, kJoin, kWrite, kStamp };
	struct Source { const char* text; size_t length; const char* entry; };
	constexpr Source kSources[] = {
		{ kHudPanelsHlsl, sizeof(kHudPanelsHlsl) - 1, "SlideSeekCS" },
		{ kHudPanelsHlsl, sizeof(kHudPanelsHlsl) - 1, "SlidePickCS" },
		{ kHudPanelsHlsl, sizeof(kHudPanelsHlsl) - 1, "SlideMatchCS" },
		{ kHudPanelsHlsl, sizeof(kHudPanelsHlsl) - 1, "SlideJoinCS" },
		{ kHudPanelsHlsl, sizeof(kHudPanelsHlsl) - 1, "SlideWriteCS" },
		{ kHudPanelsHlsl, sizeof(kHudPanelsHlsl) - 1, "SlideStampCS" },
	};

	constexpr D3D12_RESOURCE_STATES kInput = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr uint32_t kReach = 40u, kSide = 2u * kReach + 1u, kChosen = 2u * kSide * kSide, kKept = 8u, kCounts = 6u; // as the shader has them

	// As the shader takes them
	struct Constants
	{
		uint32_t size[2], vectorBase[2], vectorSize[2], depthBase[2];
		float vectorScale[2];
		float nearest;
		float time;
	};
	constexpr uint32_t kConstants = sizeof(Constants) / 4u;
	static_assert(kConstants == 12u);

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

	Constants ConstantsOf(const HudPanels::Input& in, float time) noexcept
	{
		return { { in.width, in.height }, { in.vectorBase[0], in.vectorBase[1] }, { in.vectorSize[0], in.vectorSize[1] }, { in.depthBase[0], in.depthBase[1] },
			{ in.vectorScale[0] * static_cast<float>(in.width) / static_cast<float>(in.vectorSize[0]),
			  in.vectorScale[1] * static_cast<float>(in.height) / static_cast<float>(in.vectorSize[1]) },
			in.inverted ? 0.98f : 0.02f, time };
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

	ComPtr<ID3D12Resource> MakeBuffer(ID3D12Device* device, uint64_t bytes, bool readback) noexcept
	{
		ComPtr<ID3D12Resource> buffer;
		D3D12_HEAP_PROPERTIES heap{};
		heap.Type = readback ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_DEFAULT;
		D3D12_RESOURCE_DESC desc{};
		desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		desc.Width = bytes;
		desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1u;
		desc.SampleDesc.Count = 1u;
		desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		desc.Flags = readback ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
			readback ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&buffer))))
			return nullptr;
		return buffer;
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

std::atomic<uint64_t> HudPanels::frames{ 0u };
std::atomic<HudPanels::State> HudPanels::state{ HudPanels::State::Waiting };

void HudPanels::Reset() noexcept
{
	try
	{
		LetGo(words_);
		LetGo(back_);
		for (auto* textures : { vectors_, depths_ })
			for (uint32_t i = 0u; i < kMade; ++i)
				LetGo(textures[i]);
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
	found_ = nullptr;
	width_ = height_ = 0u;
	failed_ = false;
}

bool HudPanels::EnsurePasses()
{
	if (heap_)
		return true;
	D3D12_DESCRIPTOR_RANGE ranges[2]{};
	ranges[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4u, 0u, 0u, 0u };
	ranges[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 3u, 1u, 0u, 4u };
	D3D12_ROOT_PARAMETER p[3]{};
	p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	p[0].Constants = { 0u, 0u, kConstants };
	p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	p[1].DescriptorTable = { 2u, ranges };
	p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
	p[2].Descriptor = { 0u, 0u };
	D3D12_ROOT_SIGNATURE_DESC rd{};
	rd.NumParameters = 3u;
	rd.pParameters = p;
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
			if (!compile || FAILED(compile(pass.text, pass.length, "HudPanels.hlsl", nullptr, nullptr, pass.entry, "cs_5_0",
				D3DCOMPILE_OPTIMIZATION_LEVEL3, 0u, &code, &error)))
				return false;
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

bool HudPanels::EnsureBuffers(uint32_t width, uint32_t height)
{
	if (found_ && width_ == width && height_ == height)
		return true;
	LetGo(words_);
	LetGo(back_);
	found_ = nullptr;
	const uint64_t tiles = uint64_t{ (width + 7u) / 8u } * ((height + 7u) / 8u);
	words_ = MakeBuffer(device_.Get(), (kChosen + kKept + kCounts + 2u * tiles) * 4u, false); // zeros
	back_ = MakeBuffer(device_.Get(), (kKept + kCounts) * 4u, true);
	void* mapped = nullptr;
	if (!words_ || !back_ || FAILED(back_->Map(0u, nullptr, &mapped)))
		return false;
	found_ = static_cast<const volatile uint32_t*>(mapped);
	width_ = width;
	height_ = height;
	return true;
}

// Of the same size as the game's, so that everything is at the same place
bool HudPanels::EnsureTexture(ComPtr<ID3D12Resource>& texture, ID3D12Resource* like, DXGI_FORMAT format)
{
	const auto wanted = like->GetDesc();
	if (texture)
	{
		const auto is = texture->GetDesc();
		if (is.Width == wanted.Width && is.Height == wanted.Height && is.Format == format)
			return true;
		LetGo(texture);
	}
	D3D12_HEAP_PROPERTIES heap{};
	heap.Type = D3D12_HEAP_TYPE_DEFAULT;
	D3D12_RESOURCE_DESC desc{};
	desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	desc.Width = wanted.Width;
	desc.Height = wanted.Height;
	desc.DepthOrArraySize = desc.MipLevels = 1u;
	desc.Format = format;
	desc.SampleDesc.Count = 1u;
	desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	return SUCCEEDED(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, kInput, nullptr, IID_PPV_ARGS(&texture)));
}

// A set of the descriptors that the passes have, the last ones written: vectors, a depth and a generated frame, or none
D3D12_GPU_DESCRIPTOR_HANDLE HudPanels::Views(const Input& in, DXGI_FORMAT shown, DXGI_FORMAT vectors, DXGI_FORMAT depth, ID3D12Resource* madeVectors, DXGI_FORMAT madeFormat,
	ID3D12Resource* madeDepth, ID3D12Resource* frame) noexcept
{
	auto cpu = heap_->GetCPUDescriptorHandleForHeapStart();
	auto gpu = heap_->GetGPUDescriptorHandleForHeapStart();
	const uint32_t at = (sets_++ % kSets) * kViews;
	cpu.ptr += static_cast<SIZE_T>(at) * step_;
	gpu.ptr += static_cast<UINT64>(at) * step_;
	const std::pair<ID3D12Resource*, DXGI_FORMAT> read[] = { { in.shown, shown }, { in.shownBefore, shown }, { in.vectors, vectors }, { in.depth, depth } };
	for (const auto& [resource, format] : read)
	{
		D3D12_SHADER_RESOURCE_VIEW_DESC view{};
		view.Format = format;
		view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
		view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
		view.Texture2D.MipLevels = 1u;
		device_->CreateShaderResourceView(resource, &view, cpu);
		cpu.ptr += step_;
	}
	const std::pair<ID3D12Resource*, DXGI_FORMAT> written[] = { { madeVectors, madeFormat }, { madeDepth, DXGI_FORMAT_R32_FLOAT }, { frame, frame ? shown : DXGI_FORMAT_R32_FLOAT } };
	for (const auto& [resource, format] : written)
	{
		D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
		view.Format = format;
		view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
		device_->CreateUnorderedAccessView(resource, nullptr, &view, cpu);
		cpu.ptr += step_;
	}
	return gpu;
}

HudPanels::Output HudPanels::Record(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Input& in) noexcept
{
	try
	{
		if (!device || !list || !in.shown || !in.shownBefore || !in.vectors || !in.depth || !in.width || !in.height || !in.vectorSize[0] || !in.vectorSize[1] ||
			in.vectorScale[0] == 0.0f || in.vectorScale[1] == 0.0f)
			return {};
		if (device_ && device_.Get() != device)
			Reset();
		device_ = device;
		const auto shownFormat = static_cast<DXGI_FORMAT>(OpticalD3d12Policy::HudPictureCopyFormat(static_cast<uint32_t>(in.shown->GetDesc().Format)));
		const auto beforeFormat = static_cast<DXGI_FORMAT>(OpticalD3d12Policy::HudPictureCopyFormat(static_cast<uint32_t>(in.shownBefore->GetDesc().Format)));
		const DXGI_FORMAT vectorFormat = VectorView(in.vectors->GetDesc().Format), depthFormat = HudTierPass::MvEdgeFixDepthSrvFormat(in.depth->GetDesc().Format);
		if (failed_)
			return {};
		if (shownFormat == DXGI_FORMAT_UNKNOWN || beforeFormat != shownFormat || vectorFormat == DXGI_FORMAT_UNKNOWN || depthFormat == DXGI_FORMAT_UNKNOWN)
		{
			if (state.exchange(State::Unreadable, std::memory_order_relaxed) != State::Unreadable)
				Log::Info("hud_panels \"state\":\"unreadable\",\"picture\":{},\"before\":{},\"vectors\":{},\"depth\":{}", static_cast<uint32_t>(in.shown->GetDesc().Format),
					static_cast<uint32_t>(in.shownBefore->GetDesc().Format), static_cast<uint32_t>(in.vectors->GetDesc().Format), static_cast<uint32_t>(in.depth->GetDesc().Format));
			return {};
		}
		const DXGI_FORMAT madeFormat = vectorFormat == DXGI_FORMAT_R32G32_FLOAT || vectorFormat == DXGI_FORMAT_R32G32B32A32_FLOAT ? DXGI_FORMAT_R32G32_FLOAT : DXGI_FORMAT_R16G16_FLOAT;
		auto& vectors = vectors_[made_ % kMade];
		auto& depth = depths_[made_ % kMade];
		++made_;
		if (const char* const what = !EnsurePasses() ? "passes" : !EnsureBuffers(in.width, in.height) ? "buffers" :
			!EnsureTexture(vectors, in.vectors, madeFormat) ? "vectors" : !EnsureTexture(depth, in.depth, DXGI_FORMAT_R32_FLOAT) ? "depth" : nullptr)
		{
			LetGo(heap_);
			failed_ = true;
			state.store(State::Failed, std::memory_order_relaxed);
			Log::Warn("hud_panels \"state\":\"failed\",\"what\":\"{}\",\"entry\":\"{}\",\"hr\":\"{:08X}\"", what, badEntry_ ? badEntry_ : "", static_cast<uint32_t>(badResult_));
			return {};
		}

		const Constants constants = ConstantsOf(in, 0.0f);
		const auto gpu = Views(in, shownFormat, vectorFormat, depthFormat, vectors.Get(), madeFormat, depth.Get(), nullptr);

		Transit(list, vectors.Get(), kInput, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		Transit(list, depth.Get(), kInput, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		Transit(list, words_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		ID3D12DescriptorHeap* heaps[] = { heap_.Get() };
		list->SetDescriptorHeaps(1u, heaps);
		list->SetComputeRootSignature(root_.Get());
		list->SetComputeRoot32BitConstants(0u, kConstants, &constants, 0u);
		list->SetComputeRootDescriptorTable(1u, gpu);
		list->SetComputeRootUnorderedAccessView(2u, words_->GetGPUVirtualAddress());
		const auto run = [&](Pass pass, uint32_t x, uint32_t y) {
			list->SetPipelineState(pipelines_[pass].Get());
			list->Dispatch(x, y, 1u);
			if (pass != kWrite)
				Written(list, words_.Get());
		};
		const auto groups = [](uint32_t pixels, uint32_t each) { return (pixels + each * 8u - 1u) / (each * 8u); };
		run(kSeek, groups(in.width, 16u), groups(in.height, 16u));
		run(kPick, 1u, 1u);
		run(kMatch, groups(in.width, 8u), groups(in.height, 8u));
		run(kJoin, groups(in.width, 8u), groups(in.height, 8u));
		run(kWrite, groups(in.vectorSize[0], 1u), groups(in.vectorSize[1], 1u));
		Transit(list, vectors.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kInput);
		Transit(list, depth.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kInput);
		Transit(list, words_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
		list->CopyBufferRegion(back_.Get(), 0u, words_.Get(), kChosen * 4ull, (kKept + kCounts) * 4u);
		Transit(list, words_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);

		last_ = in;
		lastViews_[0] = shownFormat;
		lastViews_[1] = vectorFormat;
		lastViews_[2] = depthFormat;
		if (state.exchange(State::Looking, std::memory_order_relaxed) != State::Looking)
			Log::Info("hud_panels \"state\":\"looking\",\"size\":\"{}x{}\",\"vectors\":\"{}x{}\",\"scale\":\"{:.3f} {:.3f}\",\"inverted\":{}", in.width, in.height, in.vectorSize[0],
				in.vectorSize[1], constants.vectorScale[0], constants.vectorScale[1], in.inverted);
		if (++looked_ == 64u)
			Log::Info("hud_panels \"cells\":{},\"alike\":{},\"most\":{},\"way\":{},\"stay\":{}", static_cast<uint32_t>(found_[kKept]),
				static_cast<uint32_t>(found_[kKept + 1u]), static_cast<uint32_t>(found_[kKept + 4u]), static_cast<uint32_t>(found_[0]), static_cast<uint32_t>(found_[kKept + 5u]));
		// Of a frame that the GPU has got to by now
		if (const uint32_t way = found_[0]; way != 0u && way <= kSide * kSide)
		{
			frames.fetch_add(1u, std::memory_order_relaxed);
			if (told_ < 5u)
			{
				++told_;
				Log::Info("hud_panels \"state\":\"found\",\"x\":{},\"y\":{}", static_cast<int32_t>(kReach) - static_cast<int32_t>((way - 1u) % kSide),
					static_cast<int32_t>(kReach) - static_cast<int32_t>((way - 1u) / kSide));
			}
		}
		return { vectors, depth };
	}
	catch (...) // out of memory
	{
		failed_ = true;
		state.store(State::Failed, std::memory_order_relaxed);
		return {};
	}
}

void HudPanels::Stamp(ID3D12GraphicsCommandList* list, ID3D12Resource* frame, float time) noexcept
{
	if (failed_ || !heap_ || !words_ || !list || !frame || !last_.shown || !(time > 0.0f) || !(time < 1.0f))
		return;
	const auto desc = frame->GetDesc();
	if (desc.Width != last_.width || desc.Height != last_.height || !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
		static_cast<DXGI_FORMAT>(OpticalD3d12Policy::HudPictureCopyFormat(static_cast<uint32_t>(desc.Format))) != lastViews_[0] || !HudTierPass::IsUavCompatibleFormat(lastViews_[0]))
		return;
	const Constants constants = ConstantsOf(last_, time);
	const auto gpu = Views(last_, lastViews_[0], lastViews_[1], lastViews_[2], nullptr, DXGI_FORMAT_R16G16_FLOAT, nullptr, frame);
	Written(list, frame);
	Transit(list, words_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	ID3D12DescriptorHeap* heaps[] = { heap_.Get() };
	list->SetDescriptorHeaps(1u, heaps);
	list->SetComputeRootSignature(root_.Get());
	list->SetComputeRoot32BitConstants(0u, kConstants, &constants, 0u);
	list->SetComputeRootDescriptorTable(1u, gpu);
	list->SetComputeRootUnorderedAccessView(2u, words_->GetGPUVirtualAddress());
	list->SetPipelineState(pipelines_[kStamp].Get());
	list->Dispatch((last_.width + 7u) / 8u, (last_.height + 7u) / 8u, 1u);
	Transit(list, words_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
	Written(list, frame);
}
