// SPDX-License-Identifier: GPL-3.0-or-later
#include "SceneCut.h"

#include "D3DCompilerLoader.h"
#include "HudShaderCache.h"
#include "HudTierPass.h"
#include "Log.h"
#include "MfgPort/OpticalD3d12Policy.h"
#include "StackRoom.h"
#include "Util.h"

#include <d3dcompiler.h>

#include <bit>
#include <iterator>
#include <memory>
#include <utility>

namespace
{
	using Microsoft::WRL::ComPtr;

	// The cells, the share of them that has to change and by how much are SceneCutPolicy's, which is used with its author's permission
	constexpr char kSceneCutHlsl[] = R"(
cbuffer Constants : register(b0)
{
	int2 size, vectorBase, vectorSize;
	float2 vectorScale; // of a vector, in pixels of the picture
	uint light;         // the picture has the light itself, which goes beyond 1, not what a screen is told
};
Texture2D<float4> shown : register(t0), before : register(t1), vectors : register(t2);
RWByteAddressBuffer words : register(u0);
RWTexture2D<float4> made : register(u1); // a generated frame
SamplerState smooth : register(s0);

static const uint2 Cells = uint2(128, 72), Groups = Cells / 8;
static const uint Taps = 4; // of a cell, each way
// In words: the arguments of the last pass, how well the last pair that could tell fitted, then this one, for the log, and how many cuts there were
static const uint Kept = 3, Fits = 4, Changed = 5, Cuts = 6, Sums = 8, Each = 8;

float Luma(Texture2D<float4> of, float2 at)
{
	const float l = max(dot(of.SampleLevel(smooth, at, 0).rgb, float3(0.2126, 0.7152, 0.0722)), 0);
	return light != 0 ? sqrt(l / (1 + l)) : l;
}

groupshared float4 some[64], more[64];

// What there is in each cell, what was there before, and what was where the vectors lead
[numthreads(8, 8, 1)]
void SceneCutCellsCS(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
	const float2 at = (float2(id.xy) + 0.5) / float2(Cells);
	const float2 way = vectors.Load(int3(vectorBase + min(int2(at * float2(vectorSize)), vectorSize - 1), 0)).xy * vectorScale / float2(size);
	const float2 from = at + way;
	float now = 0, was = 0, came = 0;
	for (uint i = 0; i < Taps * Taps; i++)
	{
		const float2 to = ((float2(i % Taps, i / Taps) + 0.5) / float(Taps) - 0.5) / float2(Cells);
		now += Luma(shown, at + to);
		was += Luma(before, at + to);
		came += Luma(before, from + to);
	}
	now /= float(Taps * Taps);
	was /= float(Taps * Taps);
	came /= float(Taps * Taps);
	// The black bars of a film would fit in any case, and so would an interface
	const bool counts = max(now, was) >= 0.01, changed = counts && abs(now - was) > 0.04, there = changed && all(from > 0) && all(from < 1);
	some[index] = float4(counts, changed, there, there ? now : 0);
	more[index] = there ? float4(came, now * now, came * came, now * came) : 0;
	GroupMemoryBarrierWithGroupSync();
	if (index != 0)
		return;
	float4 a = 0, b = 0;
	for (uint j = 0; j < 64; j++)
	{
		a += some[j];
		b += more[j];
	}
	const uint to = (Sums + (group.y * Groups.x + group.x) * Each) * 4;
	words.Store4(to, asuint(a));
	words.Store4(to + 16, asuint(b));
}

[numthreads(1, 1, 1)]
void SceneCutJudgeCS()
{
	float4 a = 0, b = 0;
	for (uint i = 0; i < Groups.x * Groups.y; i++)
	{
		a += asfloat(words.Load4((Sums + i * Each) * 4));
		b += asfloat(words.Load4((Sums + i * Each) * 4 + 16));
	}
	const float whole = float(Cells.x * Cells.y), n = max(a.z, 1), share = a.y / max(a.x, 1);
	const float2 mean = float2(a.w, b.x) / n, spread = max(b.yz / n - mean * mean, 0);
	const float fits = (b.w / n - mean.x * mean.y) / sqrt((spread.x + 1e-6) * (spread.y + 1e-6));
	const float kept = asfloat(words.Load(Kept * 4));
	// Too little of the scene is in both after the fastest turns, or it stands still
	const bool tells = a.x >= 0.1 * whole && a.z >= 0.1 * whole;
	const bool cut = tells && share > 0.6 && fits < 0.5 && kept > 0.6 && kept - fits > 0.25;
	if (tells && all(spread > 1e-5)) // one that is black, or white, says nothing of the vectors
		words.Store(Kept * 4, asuint(fits));
	words.Store(Fits * 4, asuint(tells ? fits : 1));
	words.Store(Changed * 4, asuint(share));
	words.Store(Cuts * 4, words.Load(Cuts * 4) + uint(cut));
	words.Store3(0, cut ? uint3(uint2(size + 7) / 8, 1) : uint3(0, 0, 0)); // the third is what Tell hands on
}

[numthreads(8, 8, 1)]
void SceneCutStampCS(uint3 id : SV_DispatchThreadID)
{
	if (all(int2(id.xy) < size))
		made[id.xy] = shown.Load(int3(id.xy, 0));
}
)";

	enum Pass : uint32_t { kCells, kJudge, kStamp };
	struct Source { const char* text; size_t length; const char* entry; };
	constexpr Source kSources[] = {
		{ kSceneCutHlsl, sizeof(kSceneCutHlsl) - 1, "SceneCutCellsCS" },
		{ kSceneCutHlsl, sizeof(kSceneCutHlsl) - 1, "SceneCutJudgeCS" },
		{ kSceneCutHlsl, sizeof(kSceneCutHlsl) - 1, "SceneCutStampCS" },
	};

	constexpr D3D12_RESOURCE_STATES kInput = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr uint32_t kGroups[2] = { 16u, 9u }, kFits = 4u, kChanged = 5u, kCuts = 6u, kSums = 8u, kEach = 8u; // as the shader has them

	// As the shader takes them
	struct Constants
	{
		uint32_t size[2], vectorBase[2], vectorSize[2];
		float vectorScale[2];
		uint32_t light;
	};
	constexpr uint32_t kConstants = sizeof(Constants) / 4u;
	static_assert(kConstants == 9u);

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

	// The picture's, whose values the cells are averages of
	DXGI_FORMAT PictureView(ID3D12Resource* picture) noexcept
	{
		const auto format = static_cast<DXGI_FORMAT>(OpticalD3d12Policy::HudPictureCopyFormat(static_cast<uint32_t>(picture->GetDesc().Format)));
		switch (format)
		{
		case DXGI_FORMAT_R16G16B16A16_FLOAT:
		case DXGI_FORMAT_R16G16B16A16_UNORM:
		case DXGI_FORMAT_R11G11B10_FLOAT:
		case DXGI_FORMAT_R10G10B10A2_UNORM:
		case DXGI_FORMAT_R8G8B8A8_UNORM:
		case DXGI_FORMAT_B8G8R8A8_UNORM:
		case DXGI_FORMAT_B8G8R8X8_UNORM: return format;
		case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
		default: return DXGI_FORMAT_UNKNOWN;
		}
	}

	Constants ConstantsOf(const SceneCut::Input& in, DXGI_FORMAT shown) noexcept
	{
		return { { in.width, in.height }, { in.vectorBase[0], in.vectorBase[1] }, { in.vectorSize[0], in.vectorSize[1] },
			{ in.vectorScale[0] * static_cast<float>(in.width) / static_cast<float>(in.vectorSize[0]),
			  in.vectorScale[1] * static_cast<float>(in.height) / static_cast<float>(in.vectorSize[1]) },
			shown == DXGI_FORMAT_R16G16B16A16_FLOAT || shown == DXGI_FORMAT_R11G11B10_FLOAT ? 1u : 0u };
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

std::atomic<uint64_t> SceneCut::cuts{ 0u };
std::atomic<SceneCut::State> SceneCut::state{ SceneCut::State::Waiting };

void SceneCut::Reset() noexcept
{
	try
	{
		LetGo(words_);
		LetGo(back_);
		LetGo(heap_);
		for (auto& pipeline : pipelines_)
			LetGo(pipeline);
		LetGo(dispatch_);
		LetGo(root_);
	}
	catch (...)
	{
	}
	device_.Reset();
	last_ = {};
	found_ = nullptr;
	told_ = 0u;
	failed_ = false;
}

bool SceneCut::EnsurePasses()
{
	if (heap_)
		return true;
	D3D12_DESCRIPTOR_RANGE ranges[2]{};
	ranges[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3u, 0u, 0u, 0u };
	ranges[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1u, 1u, 0u, 3u };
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
	D3D12_ROOT_SIGNATURE_DESC rd{};
	rd.NumParameters = 3u;
	rd.pParameters = p;
	rd.NumStaticSamplers = 1u;
	rd.pStaticSamplers = &smooth;
	ComPtr<ID3DBlob> blob, error;
	if (badResult_ = D3D12SerializeRootSignature(&rd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &error); FAILED(badResult_))
		return false;
	if (badResult_ = device_->CreateRootSignature(0u, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(root_.ReleaseAndGetAddressOf())); FAILED(badResult_))
		return false;
	D3D12_INDIRECT_ARGUMENT_DESC argument{};
	argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
	D3D12_COMMAND_SIGNATURE_DESC sd{};
	sd.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
	sd.NumArgumentDescs = 1u;
	sd.pArgumentDescs = &argument;
	if (badResult_ = device_->CreateCommandSignature(&sd, nullptr, IID_PPV_ARGS(dispatch_.ReleaseAndGetAddressOf())); FAILED(badResult_))
		return false;
	static_assert(std::size(kSources) == kPasses);
	for (uint32_t i = 0u; i < kPasses; ++i)
	{
		const auto& pass = kSources[i];
		badEntry_ = pass.entry;
		ComPtr<ID3DBlob> code;
		D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
		pd.pRootSignature = root_.Get();
		const auto hit = hud_shaders::FindPrecompiledHudShader(pass.text, pass.length, pass.entry, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3);
		pd.CS = { hit.bytes, hit.size };
		if (!hit.bytes)
		{
			const auto compile = LoadSystemD3DCompile();
			if (!compile || FAILED(compile(pass.text, pass.length, "SceneCut.hlsl", nullptr, nullptr, pass.entry, "cs_5_0",
				D3DCOMPILE_OPTIMIZATION_LEVEL3, 0u, &code, &error)))
				return false;
			pd.CS = { code->GetBufferPointer(), code->GetBufferSize() };
		}
		if (badResult_ = stack_room::ComputePipeline(device_, &pd, IID_PPV_ARGS(pipelines_[i].ReleaseAndGetAddressOf())); FAILED(badResult_))
			return false;
	}
	badEntry_ = nullptr;
	words_ = MakeBuffer(device_.Get(), (kSums + kGroups[0] * kGroups[1] * kEach) * 4u, false); // zeros
	back_ = MakeBuffer(device_.Get(), kSums * 4u, true);
	void* mapped = nullptr;
	if (!words_ || !back_ || FAILED(back_->Map(0u, nullptr, &mapped)))
		return false;
	found_ = static_cast<const volatile uint32_t*>(mapped);
	D3D12_DESCRIPTOR_HEAP_DESC hd{};
	hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
	hd.NumDescriptors = kSets * kViews;
	hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
	step_ = device_->GetDescriptorHandleIncrementSize(hd.Type);
	badResult_ = device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap_));
	return SUCCEEDED(badResult_);
}

// A set of the descriptors that the passes have, for last_ and a generated frame, or none
D3D12_GPU_DESCRIPTOR_HANDLE SceneCut::Views(ID3D12Resource* frame) noexcept
{
	auto cpu = heap_->GetCPUDescriptorHandleForHeapStart();
	auto gpu = heap_->GetGPUDescriptorHandleForHeapStart();
	const uint32_t at = (sets_++ % kSets) * kViews;
	cpu.ptr += static_cast<SIZE_T>(at) * step_;
	gpu.ptr += static_cast<UINT64>(at) * step_;
	const std::pair<ID3D12Resource*, DXGI_FORMAT> read[] = { { last_.shown, lastViews_[0] }, { last_.shownBefore, lastViews_[0] }, { last_.vectors, lastViews_[1] } };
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
	D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
	view.Format = frame ? lastViews_[0] : DXGI_FORMAT_R32_FLOAT;
	view.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
	device_->CreateUnorderedAccessView(frame, nullptr, &view, cpu);
	return gpu;
}

bool SceneCut::Record(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Input& in) noexcept
{
	last_ = {};
	try
	{
		if (!device || !list || !in.shown || !in.shownBefore || !in.vectors || !in.width || !in.height || !in.vectorSize[0] || !in.vectorSize[1] ||
			in.vectorScale[0] == 0.0f || in.vectorScale[1] == 0.0f)
			return false;
		if (device_ && device_.Get() != device)
			Reset();
		device_ = device;
		if (failed_)
			return false;
		const DXGI_FORMAT shownFormat = PictureView(in.shown), vectorFormat = VectorView(in.vectors->GetDesc().Format);
		if (shownFormat == DXGI_FORMAT_UNKNOWN || PictureView(in.shownBefore) != shownFormat || vectorFormat == DXGI_FORMAT_UNKNOWN)
		{
			if (state.exchange(State::Unreadable, std::memory_order_relaxed) != State::Unreadable)
				Log::Info("scene_cut \"state\":\"unreadable\",\"picture\":{},\"before\":{},\"vectors\":{}", static_cast<uint32_t>(in.shown->GetDesc().Format),
					static_cast<uint32_t>(in.shownBefore->GetDesc().Format), static_cast<uint32_t>(in.vectors->GetDesc().Format));
			return false;
		}
		if (!EnsurePasses())
		{
			LetGo(heap_);
			failed_ = true;
			state.store(State::Failed, std::memory_order_relaxed);
			Log::Warn("scene_cut \"state\":\"failed\",\"entry\":\"{}\",\"hr\":\"{:08X}\"", badEntry_ ? badEntry_ : "", static_cast<uint32_t>(badResult_));
			return false;
		}

		last_ = in;
		lastViews_[0] = shownFormat;
		lastViews_[1] = vectorFormat;
		const Constants constants = ConstantsOf(in, shownFormat);
		const auto gpu = Views(nullptr);
		Transit(list, words_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		ID3D12DescriptorHeap* heaps[] = { heap_.Get() };
		list->SetDescriptorHeaps(1u, heaps);
		list->SetComputeRootSignature(root_.Get());
		list->SetComputeRoot32BitConstants(0u, kConstants, &constants, 0u);
		list->SetComputeRootDescriptorTable(1u, gpu);
		list->SetComputeRootUnorderedAccessView(2u, words_->GetGPUVirtualAddress());
		list->SetPipelineState(pipelines_[kCells].Get());
		list->Dispatch(kGroups[0], kGroups[1], 1u);
		Written(list, words_.Get());
		list->SetPipelineState(pipelines_[kJudge].Get());
		list->Dispatch(1u, 1u, 1u);
		Transit(list, words_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
		list->CopyBufferRegion(back_.Get(), 0u, words_.Get(), 0u, kSums * 4u);
		Transit(list, words_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);

		if (state.exchange(State::Looking, std::memory_order_relaxed) != State::Looking)
			Log::Info("scene_cut \"state\":\"looking\",\"size\":\"{}x{}\",\"vectors\":\"{}x{}\",\"scale\":\"{:.3f} {:.3f}\",\"format\":{}", in.width, in.height,
				in.vectorSize[0], in.vectorSize[1], constants.vectorScale[0], constants.vectorScale[1], static_cast<uint32_t>(shownFormat));
		// Of a frame that the GPU has got to by now
		if (const uint32_t seen = found_[kCuts]; seen != told_)
		{
			cuts.fetch_add(seen - told_, std::memory_order_relaxed);
			if (told_ < 8u)
				Log::Info("scene_cut \"state\":\"cut\",\"count\":{},\"fits\":{:.2f},\"changed\":{:.2f}", seen, std::bit_cast<float>(static_cast<uint32_t>(found_[kFits])),
					std::bit_cast<float>(static_cast<uint32_t>(found_[kChanged])));
			told_ = seen;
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

void SceneCut::Stamp(ID3D12GraphicsCommandList* list, ID3D12Resource* frame) noexcept
{
	if (failed_ || !heap_ || !words_ || !list || !frame || !last_.shown)
		return;
	const auto desc = frame->GetDesc();
	if (desc.Width != last_.width || desc.Height != last_.height || !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
		PictureView(frame) != lastViews_[0] || !HudTierPass::IsUavCompatibleFormat(lastViews_[0]))
		return;
	const Constants constants = ConstantsOf(last_, lastViews_[0]);
	const auto gpu = Views(frame);
	Written(list, frame);
	Transit(list, words_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
	ID3D12DescriptorHeap* heaps[] = { heap_.Get() };
	list->SetDescriptorHeaps(1u, heaps);
	list->SetComputeRootSignature(root_.Get());
	list->SetComputeRoot32BitConstants(0u, kConstants, &constants, 0u);
	list->SetComputeRootDescriptorTable(1u, gpu);
	list->SetPipelineState(pipelines_[kStamp].Get());
	list->ExecuteIndirect(dispatch_.Get(), 1u, words_.Get(), 0u, nullptr, 0u); // no groups at all without a cut
	Transit(list, words_.Get(), D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON);
	Written(list, frame);
}

bool SceneCut::Tell(ID3D12GraphicsCommandList* list, ID3D12Resource* buffer) noexcept
{
	if (failed_ || !words_ || !list || !buffer || !last_.shown)
		return false;
	Transit(list, words_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
	list->CopyBufferRegion(buffer, 0u, words_.Get(), 2u * sizeof(uint32_t), sizeof(uint32_t));
	Transit(list, words_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
	return true;
}
