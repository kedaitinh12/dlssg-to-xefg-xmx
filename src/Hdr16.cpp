// SPDX-License-Identifier: GPL-3.0-or-later
// The conversion follows upstream dlssg-to-xefg's FrameGenerator::ConvertHdr, CaptureColor and WriteOutput (FakeMichau, GPL-3.0).
#include "Hdr16.h"

#include "Log.h"
#include "MfgPort/HdrConvert.h"
#include "Plugin.h"
#include "StackRoom.h"
#include "Util.h"

#include <Windows.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iterator>
#include <memory>
#include <utility>

namespace
{
	// As in FrameGenerator.cpp: what the game's resources are in at an evaluation
	constexpr auto BackbufferState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr auto HudlessState = D3D12_RESOURCE_STATE_COPY_DEST;
	constexpr auto OutputState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

	// What a shader can read as 16-bit HDR colors. What else a game with such a back buffer hands over isn't scRGB
	DXGI_FORMAT ColorView(const D3D12_RESOURCE_DESC& desc) noexcept
	{
		if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1)
			return DXGI_FORMAT_UNKNOWN;
		switch (desc.Format)
		{
		case DXGI_FORMAT_R16G16B16A16_TYPELESS:
		case DXGI_FORMAT_R16G16B16A16_FLOAT:
			return DXGI_FORMAT_R16G16B16A16_FLOAT;
		case DXGI_FORMAT_R32G32B32A32_FLOAT:
		case DXGI_FORMAT_R11G11B10_FLOAT:
			return desc.Format;
		default:
			return DXGI_FORMAT_UNKNOWN;
		}
	}
} // namespace

bool Hdr16::Needs(ID3D12Resource* backbuffer) noexcept
{
	static const bool off = []
		{
			char value[8]{};
			return GetEnvironmentVariableA("XEFG_HDR16", value, sizeof(value)) == 1 && value[0] == '0';
		}();
	return !off && backbuffer && ColorView(backbuffer->GetDesc()) == DXGI_FORMAT_R16G16B16A16_FLOAT;
}

bool Hdr16::Parameters::Own(const char* name, ID3D12Resource*& value) const noexcept
{
	if (!name)
		return false;
	if (std::strcmp(name, "DLSSG.Backbuffer") == 0)
		value = backbuffer;
	else if (std::strcmp(name, "DLSSG.HUDLess") == 0)
		value = hudless;
	else if (std::strcmp(name, "DLSSG.OutputInterpolated") == 0)
		value = output;
	else if (std::strcmp(name, "DLSSG.OutputReal") == 0)
		value = nullptr; // written here, as the game made it
	else
		return false;
	return true;
}

NGXResult Hdr16::Parameters::Get(const char* name, ID3D12Resource** value) const
{
	ID3D12Resource* own = nullptr;
	if (!value || !Own(name, own))
		return game->Get(name, value);
	*value = own;
	return own ? NGX_SUCCESS : NGX_FAIL_INVALID_PARAMETER;
}

NGXResult Hdr16::Parameters::Get(const char* name, void** value) const
{
	ID3D12Resource* own = nullptr;
	if (!value || !Own(name, own))
		return game->Get(name, value);
	*value = own;
	return own ? NGX_SUCCESS : NGX_FAIL_INVALID_PARAMETER;
}

// Lists under way may still use it
void Hdr16::Retire(ComPtr<ID3D12Resource>& texture)
{
	if (texture)
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(texture)));
	texture.Reset();
}

void Hdr16::Drop()
{
	if (!backbuffer)
		return;
	Retire(backbuffer);
	Retire(hudless);
	Retire(writable);
	for (auto& texture : exact)
		Retire(texture);
	for (auto& texture : outputs)
		Retire(texture);
	parameters = {};
	exactValid = keepExact = false;
}

Hdr16::~Hdr16()
{
	Drop();
	if (heap)
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12DescriptorHeap>>(std::move(heap)));
	if (pipeline)
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12PipelineState>>(std::move(pipeline)));
}

// Once, the generator keeps its device
bool Hdr16::CreatePass(ID3D12Device* d)
{
	failed = true;
	device = d;

	D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
	desc.CS = { HdrConvert, sizeof(HdrConvert) };
	const D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, Sets * 2u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };
	HRESULT hr = d->CreateRootSignature(0, HdrConvert, sizeof(HdrConvert), IID_PPV_ARGS(&rootSignature));
	desc.pRootSignature = rootSignature.Get();
	if (SUCCEEDED(hr))
		hr = d->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&heap));
	if (SUCCEEDED(hr))
		hr = stack_room::ComputePipeline(d, &desc, IID_PPV_ARGS(&pipeline));
	failed = FAILED(hr);
	if (failed)
		Log::Error("16-bit HDR: the pass that converts it for XeFG couldn't be created ({:#010x})", static_cast<uint32_t>(hr));
	else
		Log::Info("16-bit HDR: XeFG gets HDR10 frames made from the game's scRGB ones, and its frames are converted back");
	return !failed;
}

bool Hdr16::Ensure(ComPtr<ID3D12Resource>& texture, const D3D12_RESOURCE_DESC& like, DXGI_FORMAT format, D3D12_RESOURCE_STATES state, const wchar_t* name)
{
	if (texture)
	{
		const D3D12_RESOURCE_DESC has = texture->GetDesc();
		if (has.Width == like.Width && has.Height == like.Height && has.Format == format)
			return true;
		Retire(texture);
	}
	const D3D12_HEAP_PROPERTIES where{ D3D12_HEAP_TYPE_DEFAULT };
	D3D12_RESOURCE_DESC desc{};
	desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
	desc.Width = like.Width;
	desc.Height = like.Height;
	desc.DepthOrArraySize = 1;
	desc.MipLevels = 1;
	desc.Format = format;
	desc.SampleDesc.Count = 1;
	desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
	desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	const HRESULT hr = device->CreateCommittedResource(&where, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&texture));
	if (FAILED(hr))
	{
		static std::atomic_flag said = ATOMIC_FLAG_INIT;
		if (!said.test_and_set())
			Log::Error("16-bit HDR: a texture of {}x{} couldn't be created ({:#010x})", like.Width, like.Height, static_cast<uint32_t>(hr));
		return false;
	}
	texture->SetName(name);
	return true;
}

// Writes source's colors into target, 16-bit HDR ones as HDR10 (toPq) or the other way around. Both are back in their states afterwards
void Hdr16::Convert(ID3D12GraphicsCommandList* list, ID3D12Resource* target, D3D12_RESOURCE_STATES targetState, ID3D12Resource* source,
	D3D12_RESOURCE_STATES sourceState, uint32_t baseX, uint32_t baseY, bool toPq)
{
	constexpr auto Read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr auto Written = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
	const D3D12_RESOURCE_DESC to = target->GetDesc(), from = source->GetDesc();
	const uint32_t step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (next++ % Sets) * 2u;
	auto cpu = heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += SIZE_T(first) * step;
	gpu.ptr += UINT64(first) * step;

	const auto typed = [](const D3D12_RESOURCE_DESC& desc) { const DXGI_FORMAT f = ColorView(desc); return f == DXGI_FORMAT_UNKNOWN ? desc.Format : f; };
	D3D12_SHADER_RESOURCE_VIEW_DESC read{};
	read.Format = typed(from);
	read.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
	read.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
	read.Texture2D.MipLevels = 1;
	device->CreateShaderResourceView(source, &read, cpu);
	cpu.ptr += step;
	D3D12_UNORDERED_ACCESS_VIEW_DESC written{};
	written.Format = typed(to);
	written.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
	device->CreateUnorderedAccessView(target, nullptr, &written, cpu);

	const uint32_t constants[5] = { static_cast<uint32_t>(to.Width), to.Height, baseX, baseY, toPq ? (Plugin::options.hudByAlpha.load(std::memory_order_relaxed) ? 2u : 1u) : 0u };
	ID3D12DescriptorHeap* heaps[] = { heap.Get() };
	Barrier(list, source, sourceState, Read);
	Barrier(list, target, targetState, Written);
	list->SetDescriptorHeaps(1, heaps);
	list->SetComputeRootSignature(rootSignature.Get());
	list->SetPipelineState(pipeline.Get());
	list->SetComputeRoot32BitConstants(0, static_cast<UINT>(std::size(constants)), constants, 0);
	list->SetComputeRootDescriptorTable(1, gpu);
	list->Dispatch((constants[0] + 7u) / 8u, (constants[1] + 7u) / 8u, 1);
	Barrier(list, source, Read, sourceState);
	Barrier(list, target, Written, targetState);
	if (targetState == Written)
	{
		D3D12_RESOURCE_BARRIER done{};
		done.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		done.UAV.pResource = target;
		list->ResourceBarrier(1, &done);
	}
}

const NGXParameter* Hdr16::Begin(ID3D12Device* d, ID3D12GraphicsCommandList* list, const NGXParameter& game)
{
	if (!device && !CreatePass(d))
		return nullptr;
	gameBackbuffer = game.GetOr<ID3D12Resource*>("DLSSG.Backbuffer", nullptr);
	gameOutput = game.GetOr<ID3D12Resource*>("DLSSG.OutputInterpolated", nullptr);
	if (failed || !gameBackbuffer || (gameOutput && ColorView(gameOutput->GetDesc()) != DXGI_FORMAT_R16G16B16A16_FLOAT))
		return nullptr;

	auto* gameHudless = game.GetOr<ID3D12Resource*>("DLSSG.HUDLess", nullptr);
	auto* const real = game.GetOr<ID3D12Resource*>("DLSSG.OutputReal", nullptr);
	auto* captureList = static_cast<ID3D12GraphicsCommandList*>(game.GetOr<void*>("OptiScaler.DLSSG.CaptureList", nullptr));
	if (captureList && captureList->GetType() == D3D12_COMMAND_LIST_TYPE_COPY)
		captureList = nullptr;
	index = std::clamp(game.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1u), 1u, MaxFrames);
	interpolates = game.GetOr<uint32_t>("DLSSG.EnableInterp", 1u) != 0u && game.GetOr<uint32_t>("DLSSG.OutputDisableInterpolation", 0u) == 0u;

	const D3D12_RESOURCE_DESC size = gameBackbuffer->GetDesc();
	constexpr DXGI_FORMAT Hdr10 = DXGI_FORMAT_R10G10B10A2_UNORM;
	const bool first = index == 1u || !backbuffer;
	if (!Ensure(backbuffer, size, Hdr10, BackbufferState, L"dlssg-to-xefg HDR10 back buffer") ||
		(gameOutput && !Ensure(outputs[index - 1u], gameOutput->GetDesc(), Hdr10, OutputState, L"dlssg-to-xefg HDR10 output")))
		return nullptr;

	if (first)
	{
		exactValid = false;
		realWritten = nullptr;
	}
	if (first && interpolates)
	{
		// On the list the generator captures on, before it does
		ID3D12GraphicsCommandList* const capture = captureList ? captureList : list;
		ID3D12Resource* source = gameBackbuffer;
		if ((real && (captureList || keepExact)) || (size.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE))
		{
			exactAt = captureList ? exactAt ^ 1u : 0u;
			if (!Ensure(exact[exactAt], size, DXGI_FORMAT_R16G16B16A16_FLOAT, BackbufferState, L"dlssg-to-xefg 16-bit back buffer"))
				return nullptr;
			Copy(capture, exact[exactAt].Get(), BackbufferState, gameBackbuffer, BackbufferState);
			exactValid = true;
			source = exact[exactAt].Get();
		}
		Convert(capture, backbuffer.Get(), BackbufferState, source, BackbufferState, game.GetOr<uint32_t>("DLSSG.BackbufferSubrectBaseX", 0u),
			game.GetOr<uint32_t>("DLSSG.BackbufferSubrectBaseY", 0u), true);

		if (gameHudless)
		{
			const D3D12_RESOURCE_DESC desc = gameHudless->GetDesc();
			if (ColorView(desc) == DXGI_FORMAT_UNKNOWN || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE))
			{
				// XeFG tells the UI by comparing the two images, in the same encoding
				static std::atomic_flag said = ATOMIC_FLAG_INIT;
				if (!said.test_and_set())
					Log::Warn("16-bit HDR: the HUDless color's format {} isn't one like the back buffer's, it is left out", static_cast<uint32_t>(desc.Format));
				gameHudless = nullptr;
			}
			else if (!Ensure(hudless, desc, Hdr10, HudlessState, L"dlssg-to-xefg HDR10 HUDless"))
				gameHudless = nullptr;
			else
				Convert(capture, hudless.Get(), HudlessState, gameHudless, HudlessState, game.GetOr<uint32_t>("DLSSG.HUDLessSubrectBaseX", 0u),
					game.GetOr<uint32_t>("DLSSG.HUDLessSubrectBaseY", 0u), true);
		}
		parameters.hudless = gameHudless ? hudless.Get() : nullptr;
	}

	// The real frame as the game made it. Once a set was captured the game may be writing the next frame into its back buffer
	if (real && real != gameBackbuffer && real != realWritten)
	{
		if (index > 1u && !exactValid)
			keepExact = true; // it wants the frame in more than one texture: from the next set on there is a copy
		Copy(list, real, OutputState, exactValid ? exact[exactAt].Get() : gameBackbuffer, BackbufferState);
		realWritten = real;
	}

	parameters.game = const_cast<NGXParameter*>(&game);
	parameters.backbuffer = backbuffer.Get();
	parameters.output = gameOutput ? outputs[index - 1u].Get() : nullptr;
	captured = first && interpolates && captureList;
	Plugin::hdr16AtMs.store(GetTickCount64(), std::memory_order_relaxed);
	return &parameters;
}

void Hdr16::End(ID3D12GraphicsCommandList* list, bool succeeded)
{
	// The generator says whether it recorded into the capture list, and this may have when it didn't
	if (captured)
		parameters.game->Set("OptiScaler.DLSSG.CaptureListUsed", 1u);
	if (!succeeded || !gameOutput)
		return;

	if (!interpolates)
	{
		Copy(list, gameOutput, OutputState, gameBackbuffer, BackbufferState);
		return;
	}
	const D3D12_RESOURCE_DESC desc = gameOutput->GetDesc();
	if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
	{
		Convert(list, gameOutput, OutputState, outputs[index - 1u].Get(), OutputState, 0u, 0u, false);
		return;
	}
	if (!Ensure(writable, desc, DXGI_FORMAT_R16G16B16A16_FLOAT, OutputState, L"dlssg-to-xefg 16-bit output"))
		return;
	Convert(list, writable.Get(), OutputState, outputs[index - 1u].Get(), OutputState, 0u, 0u, false);
	Copy(list, gameOutput, OutputState, writable.Get(), OutputState);
}
