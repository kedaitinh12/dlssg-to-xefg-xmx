// SPDX-License-Identifier: GPL-3.0-or-later
// After FrameGenerator::MakeBare and src/shaders/UiBare.hlsl of dlssg-to-xefg by FakeMichau, commit 6ecb166, GPL-3.0
#include "HudByAlpha.h"

#include "D3DCompilerLoader.h"
#include "HudShaderCache.h"
#include "Log.h"
#include "MfgPort/OpticalD3d12Policy.h"
#include "StackRoom.h"
#include "Util.h"

#include <d3dcompiler.h>

#include <iterator>
#include <memory>
#include <utility>

namespace
{
	using Microsoft::WRL::ComPtr;

	constexpr char kHudByAlphaHlsl[] = R"(
// Where the interface is: the alpha says how much of a pixel it covers. Some engines have 0 where there's none and others a half, and all have 1
// under all of it. base is the alpha that most of the frame has (HudAlphaBase, by AlphaCountCS's numbers).
//
// What is behind it: what the picture of the frame before has at the place that the pixel's motion vector points to. The scene goes on behind the
// interface, so what is under it now was beside it before, or under it with something from even earlier. Where that place is off the screen, or
// there's no frame before, it's what the frame shows next to the interface: a guess, and still better than the interface itself.
//
// Not all that the alpha covers is interface. It may hold the scene's own too, at the size that the game renders at, in the top left of the frame,
// and a name over a character goes along with the scene. So a cell of 8 x 8 pixels tells, whenever the scene moves behind it, whether what is
// covered in it stays in its place or goes where the vectors say, and scores keeps that from frame to frame. A cell isn't believed next to one
// whose cover went, and is believed near ones whose cover stayed: what moves on its own, as a compass does, has nothing to tell by, and counts when
// it's with the rest of the interface. How near: Reach cells in the top left of the frame, as far as the size that the game renders at. Far cells
// in the rest of the frame, if no cover went anywhere near.
//
// A cell reads what the others were in the frame before, which no cell writes now: the same frames give the same picture.
//
// Only what is all but opaque counts, with the pixels on its edge. Under a panel that lets the scene through the picture would have to be exact to
// take the panel off, and it isn't.
//
// The picture's alpha is as DeltaHudMade.hlsl's: 1 where it's known what is behind, 1/3 where it isn't, under an edge that lets some of it through,
// and 0 nor under something opaque. What isn't known has to differ from what is seen, for who goes by the picture to take it for interface
Texture2D<float4> shown : register(t0);

float Most(float3 v) { return max(max(v.x, v.y), v.z); }

// AlphaCountCS: the alphas of every fourth pixel per axis, counted by their 8 bits
cbuffer Constants : register(b0)
{
	uint2 size;         // of the frames
	uint2 vectorBase;   // the motion vectors' region in their texture
	uint2 vectorSize;
	float2 vectorScale; // a vector in pixels of the frames, from a pixel to where it was in the frame before
	uint2 rendered;     // the size that the game renders the scene at
	float base;         // the alpha of a pixel without interface
	uint history;       // there is a frame before, with a picture made here
	uint frame;         // counts the pictures, from 1
};

RWByteAddressBuffer words : register(u1); // the counts, or the scores

[numthreads(8, 8, 1)]
void AlphaCountCS(uint3 id : SV_DispatchThreadID)
{
	const uint2 p = id.xy * 4 + 2;
	if (any(p >= size))
		return;
	uint before;
	words.InterlockedAdd(uint(saturate(shown.Load(int3(p, 0)).a) * 255.0 + 0.5) << 2, 1, before); // saturate also turns NaN into 0
}

Texture2D<float4> before : register(t1);     // the frame before
Texture2D<float4> bareBefore : register(t2); // and its picture
Texture2D<float2> vectors : register(t3);
RWTexture2D<unorm float4> bare : register(u0);
SamplerState linearClamp : register(s0);

static const float Over = 1.0 / 3.0;   // that the scene isn't known, under an edge
static const float Opaque = 0.8;       // of a pixel covered: the 3 of two bits, not their 2
static const float Moving = 4.0;       // pixels a frame, from where on a cell tells whether it goes with the scene
static const int Step = 4, Steps = 24; // how far a guess looks for the scene, in pixels and times that
static const int Stayed = 2;           // the score of a cell whose cover is interface for sure
static const int Went = -2;            // and of one whose cover goes with the scene: twice in a row, as what moves on its own may go about the
                                       // scene's way for a frame
static const int Reach = 5;            // how many cells from one of those a cell is believed
static const int Far = 24;             // and how many outside of what the game renders the scene in

groupshared uint covers, told, stills, moveds;
groupshared bool believed;

// How much of a pixel the interface covers, by its alpha. Half a code of 8 bits isn't any
float Cover(float alpha)
{
	return alpha > base + 0.002 ? saturate((alpha - base) / (1.0 - base)) : 0.0;
}

bool Finite(float2 v) { return all((asuint(v) & 0x7F800000) != 0x7F800000); }

// What the frame shows next to the interface that a pixel is in: the nearest along a way, a step further in to be off its edge
bool Beside(int2 p, float2 way, out float3 color)
{
	color = 0;
	for (int k = 1; k <= Steps; k++)
	{
		const int2 at = p + int2(round(way * float(k * Step)));
		if (any(at < 0) || any(at >= int2(size)))
			return false;
		if (Cover(shown.Load(int3(at, 0)).a) <= Opaque)
		{
			const int2 further = clamp(p + int2(round(way * float((k + 1) * Step))), 0, int2(size) - 1);
			const float4 inner = shown.Load(int3(further, 0));
			color = Cover(inner.a) <= Opaque ? inner.rgb : shown.Load(int3(at, 0)).rgb;
			return true;
		}
	}
	return false;
}

[numthreads(8, 8, 1)]
void AlphaPictureCS(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
	if (index == 0)
	{
		covers = 0;
		told = 0;
		stills = 0;
		moveds = 0;
	}
	GroupMemoryBarrierWithGroupSync();

	const int2 p = int2(min(id.xy, size - 1));
	const float4 here = shown.Load(int3(p, 0));
	const float cover = Cover(here.a);
	bool covered = cover > Opaque;
	float2 motion = 0;
	bool known = false;

	[branch] if (cover > 0.0)
	{
		// The edge of something opaque is interface too, what only dims the scene isn't
		if (!covered)
			[unroll] for (int i = 0; i < 9; i++)
				covered = covered || Cover(shown.Load(int3(clamp(p + int2(i % 3, i / 3) - 1, 0, int2(size) - 1), 0)).a) > Opaque;
		if (covered)
			InterlockedAdd(covers, 1);

		motion = vectors.Load(int3(vectorBase + min(uint2((float2(p) + 0.5) * float2(vectorSize) / float2(size)), vectorSize - 1), 0));
		known = history && Finite(motion);
		motion = known ? motion * vectorScale : 0.0;
		const float2 from = float2(p) + 0.5 + motion;
		known = known && all(from >= 0.5) && all(from <= float2(size) - 0.5);

		// Whether what is covered stays, as interface does, or goes with the scene
		[branch] if (known && cover > Opaque && dot(motion, motion) >= Moving * Moving)
		{
			const float still = Most(abs(here.rgb - before.Load(int3(p, 0)).rgb));
			const float moved = Most(abs(here.rgb - before.SampleLevel(linearClamp, from / float2(size), 0).rgb));
			InterlockedAdd(told, 1);
			InterlockedAdd(stills, uint(still * 1024.0));
			InterlockedAdd(moveds, uint(moved * 1024.0));
		}
	}
	GroupMemoryBarrierWithGroupSync();

	if (index == 0)
	{
		const int2 cells = int2((size + 7) / 8);
		const uint count = uint(cells.x * cells.y), now = (frame & 1) * count, then = count - now;
		const uint cell = uint(cells.x * group.y + group.x);
		int score = int(words.Load((then + cell) << 2));
		if (told >= 4)
		{
			if (10 * moveds < 7 * stills && stills > told * 20)
				score = max(score - 1, -6);
			else if (2 * stills < moveds && moveds > told * 20)
				score = min(score + 1, 6);
		}
		else if (!covers) // what is gone leaves nothing to tell by
			score -= sign(score);
		words.Store((now + cell) << 2, uint(score));

		// At the edge of a place that goes with the scene too little may tell, and in a dark one nothing does
		bool none = true, noneNear = true, some = false;
		[branch] if (covers)
			for (int y = -Reach; y <= Reach; y++)
				for (int x = -Reach; x <= Reach; x++)
				{
					const int2 other = clamp(int2(group.xy) + int2(x, y), 0, cells - 1);
					const int theirs = all(other == int2(group.xy)) ? score : int(words.Load((then + uint(cells.x * other.y + other.x)) << 2));
					none = none && (theirs > Went || abs(x) > 1 || abs(y) > 1);
					noneNear = noneNear && theirs > Went;
					some = some || theirs >= Stayed;
				}
		// A game that renders at the frames' size has no rest of the frame. Every other cell: interface whose cover stayed is more than one
		[branch] if (covers && none && noneNear && !some && any(group.xy * 8 >= rendered + 8))
			for (int j = -Far; j <= Far; j += 2)
				for (int i = -Far; i <= Far; i += 2)
				{
					const int2 other = clamp(int2(group.xy) + int2(i, j), 0, cells - 1);
					some = some || int(words.Load((then + uint(cells.x * other.y + other.x)) << 2)) >= Stayed;
				}
		// There a thing is the network's whole, if some of its cover went: it moves that well, and half of it believed is worse than none
		believed = covers && (all(group.xy * 8 < rendered + 8) ? none : noneNear) && some;
	}
	GroupMemoryBarrierWithGroupSync();

	if (any(id.xy >= size))
		return;

	float4 result = float4(here.rgb, 1.0);
	[branch] if (covered && believed)
	{
		const float unknown = cover <= Opaque ? Over : 0.0;
		[branch] if (known)
		{
			const float2 at = (float2(p) + 0.5 + motion) / float2(size);
			// What was covered there and isn't taken off is the interface itself, from before its cell was believed
			const bool4 kept = abs(before.GatherRed(linearClamp, at) - bareBefore.GatherRed(linearClamp, at)) < 0.003 &&
				abs(before.GatherGreen(linearClamp, at) - bareBefore.GatherGreen(linearClamp, at)) < 0.003;
			const float4 alphas = before.GatherAlpha(linearClamp, at);
			const bool4 covering = bool4(Cover(alphas.x) > Opaque, Cover(alphas.y) > Opaque, Cover(alphas.z) > Opaque, Cover(alphas.w) > Opaque);
			const bool guessed = any(bareBefore.GatherAlpha(linearClamp, at) < 0.5) || any(kept && covering);
			result = float4(bareBefore.SampleLevel(linearClamp, at, 0).rgb, guessed ? unknown : 1.0);
		}
		else
		{
			// Where the scene goes to: what is there was here, more or less
			const float far = length(motion);
			const float2 way = far >= 1.0 ? -motion / far : float2(1.0, 0.0);
			float3 beside;
			const bool found = cover > Opaque && (Beside(p, way, beside) || Beside(p, -way, beside));
			result = float4(found ? beside : here.rgb, unknown);
		}
		if (result.a < 0.2 && Most(abs(result.rgb - here.rgb)) < 0.02)
			result.rgb = here.rgb > 0.5 ? here.rgb - 0.02 : here.rgb + 0.02;
	}
	bare[p] = result;
}
)";

	enum Pass : uint32_t { kCount, kPicture };
	struct Source { const char* text; size_t length; const char* entry; };
	constexpr Source kPasses[] = {
		{ kHudByAlphaHlsl, sizeof(kHudByAlphaHlsl) - 1, "AlphaCountCS" },
		{ kHudByAlphaHlsl, sizeof(kHudByAlphaHlsl) - 1, "AlphaPictureCS" },
	};

	constexpr D3D12_RESOURCE_STATES kInput = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr DXGI_FORMAT kFormat = DXGI_FORMAT_R10G10B10A2_UNORM; // whatever the shown one has: its colors by far, and two bits of alpha

	// As the shader takes them
	struct Constants
	{
		uint32_t size[2], vectorBase[2], vectorSize[2];
		float vectorScale[2];
		uint32_t rendered[2];
		float base;
		uint32_t history, frame;
	};
	constexpr uint32_t kConstants = sizeof(Constants) / 4u;
	static_assert(kConstants == 13u);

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

std::atomic<int32_t> HudByAlpha::base{ -2 };

void HudByAlpha::Reset() noexcept
{
	try
	{
		LetGo(counts_);
		LetGo(back_);
		LetGo(scores_);
		for (auto& picture : pictures_)
			LetGo(picture);
		LetGo(heap_);
		for (auto& pipeline : pipelines_)
			LetGo(pipeline);
		LetGo(root_);
	}
	catch (...)
	{
	}
	device_.Reset();
	counted_ = nullptr;
	alpha_ = {};
	width_ = height_ = frame_ = 0u;
	failed_ = fresh_ = false;
	base.store(-2, std::memory_order_relaxed);
}

bool HudByAlpha::EnsurePasses()
{
	if (heap_)
		return true;
	D3D12_DESCRIPTOR_RANGE ranges[2]{};
	ranges[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4u, 0u, 0u, 0u };
	ranges[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1u, 0u, 0u, 4u };
	D3D12_ROOT_PARAMETER p[3]{};
	p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	p[0].Constants = { 0u, 0u, kConstants };
	p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	p[1].DescriptorTable = { 2u, ranges };
	p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
	p[2].Descriptor = { 1u, 0u };
	D3D12_STATIC_SAMPLER_DESC sampler{};
	sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
	sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
	sampler.MaxLOD = D3D12_FLOAT32_MAX;
	D3D12_ROOT_SIGNATURE_DESC rd{};
	rd.NumParameters = 3u;
	rd.pParameters = p;
	rd.NumStaticSamplers = 1u;
	rd.pStaticSamplers = &sampler;
	ComPtr<ID3DBlob> blob, error;
	if (FAILED(D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error)) ||
		FAILED(device_->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(root_.ReleaseAndGetAddressOf()))))
		return false;
	for (uint32_t i = 0u; i < std::size(kPasses); ++i)
	{
		const auto& pass = kPasses[i];
		ComPtr<ID3DBlob> code;
		D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
		pd.pRootSignature = root_.Get();
		const auto hit = hud_shaders::FindPrecompiledHudShader(pass.text, pass.length, pass.entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3);
		pd.CS = { hit.bytes, hit.size };
		if (!hit.bytes)
		{
			const auto compile = LoadSystemD3DCompile();
			if (!compile || FAILED(compile(pass.text, pass.length, "HudByAlpha.hlsl", nullptr, nullptr, pass.entry, "cs_5_0",
				D3DCOMPILE_OPTIMIZATION_LEVEL3, 0u, &code, &error)))
				return false;
			pd.CS = { code->GetBufferPointer(), code->GetBufferSize() };
		}
		if (FAILED(stack_room::ComputePipeline(device_, &pd, IID_PPV_ARGS(pipelines_[i].ReleaseAndGetAddressOf()))))
			return false;
	}
	D3D12_DESCRIPTOR_HEAP_DESC hd{};
	hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
	hd.NumDescriptors = kSets * kViews;
	hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
	step_ = device_->GetDescriptorHandleIncrementSize(hd.Type);
	return SUCCEEDED(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap_)));
}

bool HudByAlpha::EnsureBuffers(uint32_t width, uint32_t height)
{
	if (counted_ && width_ == width && height_ == height)
		return true;
	LetGo(counts_);
	LetGo(back_);
	LetGo(scores_);
	for (auto& picture : pictures_)
		LetGo(picture);
	counted_ = nullptr;
	alpha_ = {};
	base.store(-1, std::memory_order_relaxed);
	counts_ = MakeBuffer(device_.Get(), 256u * 4u, false);
	back_ = MakeBuffer(device_.Get(), 256u * 4u, true);
	scores_ = MakeBuffer(device_.Get(), uint64_t{ (width + 7u) / 8u } * ((height + 7u) / 8u) * 2u * 4u, false); // this frame's and the one before's by turns
	void* mapped = nullptr;
	if (!counts_ || !back_ || !scores_ || FAILED(back_->Map(0u, nullptr, &mapped)))
		return false;
	counted_ = static_cast<const volatile uint32_t*>(mapped);
	width_ = width;
	height_ = height;
	fresh_ = true;
	return true;
}

Microsoft::WRL::ComPtr<ID3D12Resource> HudByAlpha::Record(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Input& in, bool& recorded) noexcept
{
	recorded = false;
	try
	{
		if (!device || !list || !in.shown || !in.vectors || !in.width || !in.height || !in.vectorSize[0] || !in.vectorSize[1])
			return nullptr;
		if (device_ && device_.Get() != device)
			Reset();
		device_ = device;
		const auto shownFormat = static_cast<DXGI_FORMAT>(OpticalD3d12Policy::HudPictureCopyFormat(static_cast<uint32_t>(in.shown->GetDesc().Format)));
		const DXGI_FORMAT vectorFormat = VectorView(in.vectors->GetDesc().Format);
		if (failed_ || vectorFormat == DXGI_FORMAT_UNKNOWN || shownFormat == DXGI_FORMAT_UNKNOWN)
			return nullptr;
		if (!EnsurePasses() || !EnsureBuffers(in.width, in.height))
		{
			LetGo(heap_);
			failed_ = true;
			Log::Warn("Cleaner UI: what finds the HUD by the frame's alpha couldn't be created, so it isn't used");
			return nullptr;
		}

		Constants constants{ { in.width, in.height }, { in.vectorBase[0], in.vectorBase[1] }, { in.vectorSize[0], in.vectorSize[1] },
			{ in.vectorScale[0] * static_cast<float>(in.width) / static_cast<float>(in.vectorSize[0]),
			  in.vectorScale[1] * static_cast<float>(in.height) / static_cast<float>(in.vectorSize[1]) },
			{ in.rendered[0], in.rendered[1] }, 0.0f, 0u, 0u };
		const auto dispatch = [&](Pass pass, ID3D12Resource* const (&read)[4], ID3D12Resource* picture, ID3D12Resource* words, uint32_t x, uint32_t y)
		{
			auto cpu = heap_->GetCPUDescriptorHandleForHeapStart();
			auto gpu = heap_->GetGPUDescriptorHandleForHeapStart();
			const uint32_t at = (sets_++ % kSets) * kViews;
			cpu.ptr += static_cast<SIZE_T>(at) * step_;
			gpu.ptr += static_cast<UINT64>(at) * step_;
			for (uint32_t i = 0u; i < 4u; ++i)
			{
				D3D12_SHADER_RESOURCE_VIEW_DESC view{};
				view.Format = i == 3u ? vectorFormat : read[i] && i == 2u ? kFormat : shownFormat;
				view.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
				view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
				view.Texture2D.MipLevels = 1u;
				device_->CreateShaderResourceView(read[i], &view, cpu); // none reads as 0
				cpu.ptr += step_;
			}
			D3D12_UNORDERED_ACCESS_VIEW_DESC written{};
			written.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
			written.Format = kFormat;
			device_->CreateUnorderedAccessView(picture, nullptr, &written, cpu);
			ID3D12DescriptorHeap* heaps[] = { heap_.Get() };
			list->SetDescriptorHeaps(1u, heaps);
			list->SetComputeRootSignature(root_.Get());
			list->SetPipelineState(pipelines_[pass].Get());
			list->SetComputeRoot32BitConstants(0u, kConstants, &constants, 0u);
			list->SetComputeRootDescriptorTable(1u, gpu);
			list->SetComputeRootUnorderedAccessView(2u, words->GetGPUVirtualAddress());
			list->Dispatch(x, y, 1u);
		};

		// Every frame's alphas are counted, also while they don't tell. The CPU reads what the GPU has got to by now
		recorded = true;
		Transit(list, counts_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		dispatch(kCount, { in.shown, nullptr, nullptr, in.vectors }, nullptr, counts_.Get(), ((in.width + 3u) / 4u + 7u) / 8u, ((in.height + 3u) / 4u + 7u) / 8u);
		Transit(list, counts_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
		list->CopyBufferRegion(back_.Get(), 0u, counts_.Get(), 0u, 256u * 4u);
		Transit(list, counts_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
		if (alpha_.Look(counted_))
		{
			fresh_ = true;
			base.store(alpha_.Base(), std::memory_order_relaxed);
			if (told_++ < 8u)
			{
				if (alpha_.Base() < 0)
					Log::Info("Cleaner UI: the game gives no picture without HUD, and the frame's alpha doesn't tell where the HUD is");
				else
					Log::Info("Cleaner UI: the game gives no picture without HUD, so the HUD is looked for by the frame's alpha ({} of 255 where there's none, more on "
						"{:.1f} % of the frame)", alpha_.Base(), alpha_.Share() * 100.0f);
			}
		}
		if (alpha_.Base() < 0)
			return nullptr;

		auto& picture = pictures_[made_++ % kPictures];
		if (!picture)
		{
			D3D12_HEAP_PROPERTIES heap{};
			heap.Type = D3D12_HEAP_TYPE_DEFAULT;
			D3D12_RESOURCE_DESC desc{};
			desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
			desc.Width = in.width;
			desc.Height = in.height;
			desc.DepthOrArraySize = desc.MipLevels = 1u;
			desc.Format = kFormat;
			desc.SampleDesc.Count = 1u;
			desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
			if (FAILED(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, kInput, nullptr, IID_PPV_ARGS(&picture))))
			{
				failed_ = true;
				Log::Warn("Cleaner UI: no memory for a picture without HUD by the frame's alpha, so it isn't used");
				return nullptr;
			}
		}
		// A picture made with another alpha has other things for interface
		constants.history = in.shownBefore && in.before && in.before != picture.Get() && !std::exchange(fresh_, false) ? 1u : 0u;
		constants.base = static_cast<float>(alpha_.Base()) / 255.0f;
		constants.frame = ++frame_;
		Transit(list, picture.Get(), kInput, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		dispatch(kPicture, { in.shown, constants.history ? in.shownBefore : nullptr, constants.history ? in.before : nullptr, in.vectors }, picture.Get(), scores_.Get(),
			(in.width + 7u) / 8u, (in.height + 7u) / 8u);
		Written(list, scores_.Get());
		Transit(list, picture.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kInput);
		return picture;
	}
	catch (...) // out of memory
	{
		failed_ = true;
		return nullptr;
	}
}
