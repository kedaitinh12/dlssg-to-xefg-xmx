// SPDX-License-Identifier: GPL-3.0-or-later
// Follows upstream dlssg-to-xefg's FrameGenerator::DistortInputs (FakeMichau, commit c2ee449, GPL-3.0). What is around it is this mod's.
#include "LensInputs.h"

#include "Log.h"
#include "MfgPort/Distort.h"
#include "StackRoom.h"
#include "Util.h"

#include <Windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <utility>

namespace
{
	// As in FrameGenerator.cpp: what the game's resources are in at an evaluation
	constexpr auto InputState = D3D12_RESOURCE_STATE_COPY_DEST;
	constexpr auto Read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr auto Written = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
	constexpr char kField[] = "DLSSG.BidirectionalDistortionField";

	DXGI_FORMAT DepthView(DXGI_FORMAT format) noexcept
	{
		switch (format)
		{
		case DXGI_FORMAT_R32_TYPELESS:
		case DXGI_FORMAT_D32_FLOAT:
		case DXGI_FORMAT_R32_FLOAT:
			return DXGI_FORMAT_R32_FLOAT;
		case DXGI_FORMAT_R32_UINT: // the bits of floats
			return DXGI_FORMAT_R32_UINT;
		case DXGI_FORMAT_R16_TYPELESS:
		case DXGI_FORMAT_D16_UNORM:
		case DXGI_FORMAT_R16_UNORM:
			return DXGI_FORMAT_R16_UNORM;
		case DXGI_FORMAT_R24G8_TYPELESS:
		case DXGI_FORMAT_D24_UNORM_S8_UINT:
			return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
		case DXGI_FORMAT_R32G8X24_TYPELESS:
		case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
			return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
		default:
			return DXGI_FORMAT_UNKNOWN;
		}
	}

	DXGI_FORMAT VectorView(DXGI_FORMAT format) noexcept
	{
		switch (format)
		{
		case DXGI_FORMAT_R16G16_TYPELESS:
			return DXGI_FORMAT_R16G16_FLOAT;
		case DXGI_FORMAT_R32G32_TYPELESS:
			return DXGI_FORMAT_R32G32_FLOAT;
		case DXGI_FORMAT_R16G16B16A16_TYPELESS:
			return DXGI_FORMAT_R16G16B16A16_FLOAT;
		case DXGI_FORMAT_R32G32B32A32_TYPELESS:
			return DXGI_FORMAT_R32G32B32A32_FLOAT;
		case DXGI_FORMAT_R16G16_FLOAT:
		case DXGI_FORMAT_R32G32_FLOAT:
		case DXGI_FORMAT_R16G16B16A16_FLOAT:
		case DXGI_FORMAT_R32G32B32A32_FLOAT:
			return format;
		default:
			return DXGI_FORMAT_UNKNOWN;
		}
	}

	// A field comes in formats of less precision too
	DXGI_FORMAT FieldView(DXGI_FORMAT format) noexcept
	{
		switch (format)
		{
		case DXGI_FORMAT_R16G16B16A16_UNORM:
		case DXGI_FORMAT_R16G16B16A16_SNORM:
		case DXGI_FORMAT_R16G16_UNORM:
		case DXGI_FORMAT_R16G16_SNORM:
		case DXGI_FORMAT_R10G10B10A2_UNORM:
		case DXGI_FORMAT_R8G8B8A8_UNORM:
		case DXGI_FORMAT_R8G8B8A8_SNORM:
		case DXGI_FORMAT_R8G8_UNORM:
		case DXGI_FORMAT_R8G8_SNORM:
			return format;
		case DXGI_FORMAT_R10G10B10A2_TYPELESS:
			return DXGI_FORMAT_R10G10B10A2_UNORM;
		case DXGI_FORMAT_R8G8B8A8_TYPELESS:
			return DXGI_FORMAT_R8G8B8A8_UNORM;
		case DXGI_FORMAT_R8G8_TYPELESS:
			return DXGI_FORMAT_R8G8_UNORM;
		default:
			return VectorView(format);
		}
	}

	bool Readable(const D3D12_RESOURCE_DESC& desc) noexcept
	{
		return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1 && !(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
	}

	struct Region
	{
		uint32_t x = 0, y = 0, width = 0, height = 0;
	};

	// The part of a texture that counts, or all of it where the game says nothing that fits in it
	Region RegionOf(const NGXParameter& game, const char* const (&names)[4], const D3D12_RESOURCE_DESC& desc)
	{
		const Region r{ game.GetOr<uint32_t>(names[0], 0u), game.GetOr<uint32_t>(names[1], 0u), game.GetOr<uint32_t>(names[2], 0u), game.GetOr<uint32_t>(names[3], 0u) };
		const uint32_t width = static_cast<uint32_t>(desc.Width), height = desc.Height;
		if (r.width == 0u || r.height == 0u || r.x >= width || r.y >= height)
			return { 0u, 0u, width, height };
		return { r.x, r.y, (std::min)(r.width, width - r.x), (std::min)(r.height, height - r.y) };
	}

	constexpr const char* kDepthRegion[4] = { "DLSSG.DepthSubrectBaseX", "DLSSG.DepthSubrectBaseY", "DLSSG.DepthSubrectWidth", "DLSSG.DepthSubrectHeight" };
	constexpr const char* kVectorRegion[4] = { "DLSSG.MVecsSubrectBaseX", "DLSSG.MVecsSubrectBaseY", "DLSSG.MVecsSubrectWidth", "DLSSG.MVecsSubrectHeight" };
	constexpr const char* kFieldRegion[4] = { "DLSSG.BidirectionalDistortionFieldSubrectBaseX", "DLSSG.BidirectionalDistortionFieldSubrectBaseY",
		"DLSSG.BidirectionalDistortionFieldSubrectWidth", "DLSSG.BidirectionalDistortionFieldSubrectHeight" };

	float ScaleOf(const NGXParameter& game, const char* name)
	{
		const float scale = game.GetOr(name, 1.0f);
		return std::isfinite(scale) && scale != 0.0f ? scale : 1.0f;
	}
} // namespace

bool LensInputs::Allowed() noexcept
{
	static const bool off = []
		{
			char value[8]{};
			return GetEnvironmentVariableA("XEFG_LENS_FIELD", value, sizeof(value)) == 1 && value[0] == '0';
		}();
	return !off;
}

bool LensInputs::Needs(const NGXParameter& game) noexcept
{
	return Allowed() && game.GetOr<ID3D12Resource*>(kField, nullptr) != nullptr;
}

ID3D12Resource* LensInputs::Parameters::Own(const char* name) const noexcept
{
	return !name ? nullptr : std::strcmp(name, "DLSSG.Depth") == 0 ? depth : std::strcmp(name, "DLSSG.MVecs") == 0 ? vectors : nullptr;
}

NGXResult LensInputs::Parameters::Get(const char* name, ID3D12Resource** value) const
{
	ID3D12Resource* const own = value ? Own(name) : nullptr;
	if (!own)
		return game->Get(name, value);
	*value = own;
	return NGX_SUCCESS;
}

NGXResult LensInputs::Parameters::Get(const char* name, void** value) const
{
	ID3D12Resource* const own = value ? Own(name) : nullptr;
	if (!own)
		return game->Get(name, value);
	*value = own;
	return NGX_SUCCESS;
}

NGXResult LensInputs::Parameters::Get(const char* name, float* value) const
{
	if (!value || !name || (std::strcmp(name, "DLSSG.MvecScaleX") != 0 && std::strcmp(name, "DLSSG.MvecScaleY") != 0))
		return game->Get(name, value);
	*value = 1.0f;
	return NGX_SUCCESS;
}

NGXResult LensInputs::Parameters::Get(const char* name, unsigned int* value) const
{
	if (value && name)
		for (const auto* names : { &kDepthRegion, &kVectorRegion })
			for (const char* const region : *names)
				if (std::strcmp(name, region) == 0)
				{
					*value = 0u; // all of the texture
					return NGX_SUCCESS;
				}
	return game->Get(name, value);
}

// Lists under way may still use it
void LensInputs::Retire(ComPtr<ID3D12Resource>& texture)
{
	if (texture)
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(texture)));
	texture.Reset();
}

void LensInputs::Drop()
{
	Retire(depth);
	Retire(vectors);
	parameters = {};
	valid = captured = false;
}

LensInputs::~LensInputs()
{
	Drop();
	for (auto& pass : passes)
	{
		if (pass.heap)
			DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12DescriptorHeap>>(std::move(pass.heap)));
		if (pass.pipeline)
			DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12PipelineState>>(std::move(pass.pipeline)));
	}
}

bool LensInputs::CreatePass(Pass& pass, bool integers)
{
	pass.failed = true;
	D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
	if (integers)
		desc.CS = { ::DistortUint, sizeof(::DistortUint) };
	else
		desc.CS = { ::Distort, sizeof(::Distort) };
	const D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, Sets * Views, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };
	HRESULT hr = device->CreateRootSignature(0, desc.CS.pShaderBytecode, desc.CS.BytecodeLength, IID_PPV_ARGS(&pass.rootSignature));
	desc.pRootSignature = pass.rootSignature.Get();
	if (SUCCEEDED(hr))
		hr = device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&pass.heap));
	if (SUCCEEDED(hr))
		hr = stack_room::ComputePipeline(device, &desc, IID_PPV_ARGS(&pass.pipeline));
	pass.failed = FAILED(hr);
	if (pass.failed)
		Log::Warn("Lens distortion: the pass couldn't be created ({:#010x}), XeFG gets the depth and the motion vectors as they are", static_cast<uint32_t>(hr));
	return !pass.failed;
}

bool LensInputs::Ensure(ComPtr<ID3D12Resource>& texture, uint32_t width, uint32_t height, DXGI_FORMAT format, const wchar_t* name)
{
	if (texture)
	{
		const D3D12_RESOURCE_DESC has = texture->GetDesc();
		if (has.Width == width && has.Height == height && has.Format == format)
			return true;
		Retire(texture);
	}
	const D3D12_HEAP_PROPERTIES where{ D3D12_HEAP_TYPE_DEFAULT };
	const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, format, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN,
		D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
	if (FAILED(device->CreateCommittedResource(&where, D3D12_HEAP_FLAG_NONE, &desc, InputState, nullptr, IID_PPV_ARGS(&texture))))
		return false;
	texture->SetName(name);
	return true;
}

bool LensInputs::Distort(ID3D12GraphicsCommandList* list, const NGXParameter& game, ID3D12Resource* field, ID3D12Resource* gameDepth, ID3D12Resource* gameVectors)
{
	const D3D12_RESOURCE_DESC depthDesc = gameDepth->GetDesc(), vectorDesc = gameVectors->GetDesc(), fieldDesc = field->GetDesc();
	const DXGI_FORMAT depthFormat = DepthView(depthDesc.Format), vectorFormat = VectorView(vectorDesc.Format), fieldFormat = FieldView(fieldDesc.Format);
	const Region from = RegionOf(game, kDepthRegion, depthDesc), of = RegionOf(game, kVectorRegion, vectorDesc), by = RegionOf(game, kFieldRegion, fieldDesc);

	static std::atomic_flag said = ATOMIC_FLAG_INIT;
	if (!said.test_and_set())
		Log::Info("Lens distortion: the game gives a field of {}x{} (format {}), for a depth of {}x{} and motion vectors of {}x{}", by.width, by.height,
			static_cast<uint32_t>(fieldDesc.Format), from.width, from.height, of.width, of.height);

	if (!Readable(depthDesc) || !Readable(vectorDesc) || !Readable(fieldDesc) || depthFormat == DXGI_FORMAT_UNKNOWN || vectorFormat == DXGI_FORMAT_UNKNOWN ||
		fieldFormat == DXGI_FORMAT_UNKNOWN)
	{
		static std::atomic_flag warned = ATOMIC_FLAG_INIT;
		if (!warned.test_and_set())
			Log::Warn("Lens distortion: a shader can't read the field (format {}, flags {:#x}), the depth ({}, {:#x}) or the motion vectors ({}, {:#x}), XeFG gets them as they are",
				static_cast<uint32_t>(fieldDesc.Format), static_cast<uint32_t>(fieldDesc.Flags), static_cast<uint32_t>(depthDesc.Format),
				static_cast<uint32_t>(depthDesc.Flags), static_cast<uint32_t>(vectorDesc.Format), static_cast<uint32_t>(vectorDesc.Flags));
		return false;
	}

	const bool integers = depthFormat == DXGI_FORMAT_R32_UINT;
	Pass& pass = passes[integers];
	if (pass.failed || (!pass.pipeline && !CreatePass(pass, integers)) ||
		!Ensure(depth, from.width, from.height, DXGI_FORMAT_R32_FLOAT, L"dlssg-to-xefg distorted depth") ||
		!Ensure(vectors, from.width, from.height, DXGI_FORMAT_R16G16_FLOAT, L"dlssg-to-xefg distorted motion vectors"))
		return false;

	const uint32_t step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (pass.next++ % Sets) * Views;
	auto cpu = pass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = pass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += SIZE_T(first) * step;
	gpu.ptr += UINT64(first) * step;
	const auto read = [&](ID3D12Resource* resource, DXGI_FORMAT format)
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC view{ format, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
			view.Texture2D.MipLevels = 1;
			device->CreateShaderResourceView(resource, &view, cpu);
			cpu.ptr += step;
		};
	const auto write = [&](ID3D12Resource* resource, DXGI_FORMAT format)
		{
			const D3D12_UNORDERED_ACCESS_VIEW_DESC view{ format, D3D12_UAV_DIMENSION_TEXTURE2D };
			device->CreateUnorderedAccessView(resource, nullptr, &view, cpu);
			cpu.ptr += step;
		};
	read(gameDepth, depthFormat);
	read(gameVectors, vectorFormat);
	read(field, fieldFormat);
	write(depth.Get(), DXGI_FORMAT_R32_FLOAT);
	write(vectors.Get(), DXGI_FORMAT_R16G16_FLOAT);

	// Formats of less precision come with a formula for what their values mean. The field is in the motion vectors' unit, the shader wants both as
	// parts of the picture
	float scale = 1.0f, bias = 0.0f;
	if (game.GetOr<uint32_t>("DLSSG.BidirectionalDistortionFieldLowPrecision.IsLowPrecision", 0u) != 0u)
	{
		scale = game.GetOr("DLSSG.BidirectionalDistortionFieldLowPrecision.Scale", 1.0f);
		bias = game.GetOr("DLSSG.BidirectionalDistortionFieldLowPrecision.Bias", 0.0f);
	}
	const float part[2] = { ScaleOf(game, "DLSSG.MvecScaleX") / static_cast<float>(of.width), ScaleOf(game, "DLSSG.MvecScaleY") / static_cast<float>(of.height) };
	const struct
	{
		Region depth, vectors, field;
		float fieldScale[2], fieldBias[2], vectorScale[2];
	} constants{ from, of, by, { scale * part[0], scale * part[1] }, { bias * part[0], bias * part[1] }, { part[0], part[1] } };
	static_assert(sizeof(constants) == 18 * 4);

	// The game may give one texture for two of them
	ID3D12Resource* const sources[3] = { gameDepth, gameVectors, field };
	ID3D12Resource* const targets[2] = { depth.Get(), vectors.Get() };
	const auto once = [&](int i) { return std::find(sources, sources + i, sources[i]) == sources + i; };
	ID3D12DescriptorHeap* heaps[] = { pass.heap.Get() };
	for (int i = 0; i < 3; ++i)
		if (once(i))
			Barrier(list, sources[i], InputState, Read);
	for (auto* target : targets)
		Barrier(list, target, InputState, Written);
	list->SetDescriptorHeaps(1, heaps);
	list->SetComputeRootSignature(pass.rootSignature.Get());
	list->SetPipelineState(pass.pipeline.Get());
	list->SetComputeRoot32BitConstants(0, sizeof(constants) / 4, &constants, 0);
	list->SetComputeRootDescriptorTable(1, gpu);
	list->Dispatch((from.width + 7u) / 8u, (from.height + 7u) / 8u, 1);
	for (int i = 0; i < 3; ++i)
		if (once(i))
			Barrier(list, sources[i], Read, InputState);
	for (auto* target : targets)
		Barrier(list, target, Written, InputState);
	return true;
}

const NGXParameter* LensInputs::Begin(ID3D12Device* d, ID3D12GraphicsCommandList* list, const NGXParameter& game)
{
	if (!device)
		device = d;
	captured = false;
	auto* const field = game.GetOr<ID3D12Resource*>(kField, nullptr);
	auto* const gameDepth = game.GetOr<ID3D12Resource*>("DLSSG.Depth", nullptr);
	auto* const gameVectors = game.GetOr<ID3D12Resource*>("DLSSG.MVecs", nullptr);
	if (!field || !gameDepth || !gameVectors)
		return nullptr;

	// Once for a real frame, on the list the generator captures on, before it does. The pair's later frames find the same two
	if (game.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1u) <= 1u || !valid)
	{
		auto* capture = static_cast<ID3D12GraphicsCommandList*>(game.GetOr<void*>("OptiScaler.DLSSG.CaptureList", nullptr));
		if (capture && capture->GetType() == D3D12_COMMAND_LIST_TYPE_COPY)
			capture = nullptr;
		valid = Distort(capture ? capture : list, game, field, gameDepth, gameVectors);
		captured = valid && capture;
	}
	if (!valid)
		return nullptr;
	parameters.game = const_cast<NGXParameter*>(&game);
	parameters.depth = depth.Get();
	parameters.vectors = vectors.Get();
	return &parameters;
}

void LensInputs::End()
{
	// The generator says whether it recorded into the capture list, and this may have when it didn't
	if (captured)
		parameters.game->Set("OptiScaler.DLSSG.CaptureListUsed", 1u);
	captured = false;
}
