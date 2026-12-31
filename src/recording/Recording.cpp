// SPDX-License-Identifier: GPL-3.0-or-later
#include "Recording.h"

#include "../Log.h"
#include "../Util.h"
#include "XemfgFrameRecordPack.h"

#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace
{
	using Microsoft::WRL::ComPtr;

	constexpr uint32_t Frames = 8u;
	constexpr uint32_t MostTextures = 5u;
	constexpr uint32_t Marker = 0x52454344u;
	constexpr const char* Format = "frames-record-4"; // the name that the layout's own tool looks for is another one

	// The states of an evaluate (FrameGenerator.cpp)
	constexpr auto PictureState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr auto InputState = D3D12_RESOURCE_STATE_COPY_DEST;

	constexpr const char* Numbers[] = {
		"DLSSG.MultiFrameCount", "DLSSG.MultiFrameIndex", "DLSSG.Reset", "DLSSG.EnableInterp", "DLSSG.IsRecording", "DLSSG.NotRenderingGameFrames", "DLSSG.MenuDetectionEnabled",
		"DLSSG.DepthInverted", "DLSSG.ColorBuffersHDR", "DLSSG.CameraMotionIncluded", "DLSSG.OrthoProjection", "DLSSG.MvecJittered", "DLSSG.MvecDilated", "DLSSG.MvecInvalidValue",
		"DLSSG.MvecScaleX", "DLSSG.MvecScaleY", "DLSSG.JitterOffsetX", "DLSSG.JitterOffsetY", "DLSSG.CameraNear", "DLSSG.CameraFar", "DLSSG.CameraFOV", "DLSSG.CameraAspectRatio",
		"DLSSG.CameraPinholeOffsetX", "DLSSG.CameraPinholeOffsetY", "DLSSG.CameraPosX", "DLSSG.CameraPosY", "DLSSG.CameraPosZ", "DLSSG.CameraUpX", "DLSSG.CameraUpY", "DLSSG.CameraUpZ",
		"DLSSG.CameraRightX", "DLSSG.CameraRightY", "DLSSG.CameraRightZ", "DLSSG.CameraFwdX", "DLSSG.CameraFwdY", "DLSSG.CameraFwdZ", "DLSSG.DynamicResolution", "DLSSG.RenderWidth",
		"DLSSG.RenderHeight", "DLSSG.BackbufferFrameID", "DLSSG.MinRelativeLinearDepthObjectSeparation", "DLSSG.BackbufferSubrectBaseX", "DLSSG.BackbufferSubrectBaseY",
		"DLSSG.BackbufferSubrectWidth", "DLSSG.BackbufferSubrectHeight", "DLSSG.HUDLessSubrectBaseX", "DLSSG.HUDLessSubrectBaseY", "DLSSG.HUDLessSubrectWidth", "DLSSG.HUDLessSubrectHeight",
		"DLSSG.UISubrectBaseX", "DLSSG.UISubrectBaseY", "DLSSG.UISubrectWidth", "DLSSG.UISubrectHeight", "DLSSG.DepthSubrectBaseX", "DLSSG.DepthSubrectBaseY", "DLSSG.DepthSubrectWidth",
		"DLSSG.DepthSubrectHeight", "DLSSG.MVecsSubrectBaseX", "DLSSG.MVecsSubrectBaseY", "DLSSG.MVecsSubrectWidth", "DLSSG.MVecsSubrectHeight",
	};
	constexpr const char* Matrices[] = { "DLSSG.CameraViewToClip", "DLSSG.ClipToCameraView", "DLSSG.ClipToLensClip", "DLSSG.ClipToPrevClip", "DLSSG.PrevClipToClip" };

	struct Kept
	{
		DXGI_FORMAT view;
		uint32_t channels, kinds, vulkan; // the bits of each channel (FrameRecordPack.hlsl), and the Vulkan format that these are of
		bool light = false;
	};
	constexpr uint32_t Eight = 0x08080808u, Ten = 0x020A0A0Au, Sixteen = 0x10101010u, Halves = 0x20202020u, Floats = 0x40404040u;

	// Always red first, whatever the texture's order is
	bool KeptAs(DXGI_FORMAT format, Kept& as)
	{
		switch (format)
		{
		case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: as = { DXGI_FORMAT_R8G8B8A8_UNORM, 4u, Eight, 37u }; return true;
		case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM: as = { DXGI_FORMAT_B8G8R8A8_UNORM, 4u, Eight, 37u }; return true;
		case DXGI_FORMAT_B8G8R8X8_UNORM: as = { format, 4u, Eight, 37u }; return true;
		case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: as = { format, 4u, Eight, 37u, true }; return true;
		case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM: as = { DXGI_FORMAT_R10G10B10A2_UNORM, 4u, Ten, 64u }; return true;
		case DXGI_FORMAT_R16G16B16A16_UNORM: as = { format, 4u, Sixteen, 91u }; return true;
		case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT: as = { DXGI_FORMAT_R16G16B16A16_FLOAT, 4u, Halves, 97u }; return true;
		case DXGI_FORMAT_R11G11B10_FLOAT: as = { format, 4u, Halves, 97u }; return true;
		case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: as = { DXGI_FORMAT_R32G32B32A32_FLOAT, 4u, Floats, 109u }; return true;
		case DXGI_FORMAT_R16G16_TYPELESS: case DXGI_FORMAT_R16G16_FLOAT: as = { DXGI_FORMAT_R16G16_FLOAT, 2u, Halves & 0xFFFFu, 83u }; return true;
		case DXGI_FORMAT_R16G16_UNORM: case DXGI_FORMAT_R16G16_SNORM: as = { format, 2u, Floats & 0xFFFFu, 103u }; return true;
		case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R32G32_FLOAT: as = { DXGI_FORMAT_R32G32_FLOAT, 2u, Floats & 0xFFFFu, 103u }; return true;
		case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_D32_FLOAT: case DXGI_FORMAT_R32_FLOAT: as = { DXGI_FORMAT_R32_FLOAT, 1u, Floats & 0xFFu, 126u }; return true;
		case DXGI_FORMAT_R32G8X24_TYPELESS: case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: as = { DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, 1u, Floats & 0xFFu, 126u }; return true;
		case DXGI_FORMAT_R24G8_TYPELESS: case DXGI_FORMAT_D24_UNORM_S8_UINT: as = { DXGI_FORMAT_R24_UNORM_X8_TYPELESS, 1u, Floats & 0xFFu, 126u }; return true;
		case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_D16_UNORM: case DXGI_FORMAT_R16_UNORM: as = { DXGI_FORMAT_R16_UNORM, 1u, 16u, 124u }; return true;
		default: return false;
		}
	}

	struct Texture
	{
		const char* role = nullptr;
		const char* parameter = nullptr;
		D3D12_RESOURCE_STATES state{};
		bool needed = false;
		D3D12_RESOURCE_DESC desc{};
		Kept as{};
		int against = -1; // which one of those before it is taken off
		uint32_t tables = 0u;
	};

	struct Row { uint32_t index, count, frame; std::vector<uint32_t> values; };

	// One press of the button: its own from the first frame until the files are written
	struct Take
	{
		ComPtr<ID3D12Device> device;
		ComPtr<ID3D12RootSignature> root;
		ComPtr<ID3D12PipelineState> pipeline;
		ComPtr<ID3D12DescriptorHeap> heap;
		ComPtr<ID3D12Resource> words, told; // what the card packs, a frame after the other, and how much of it each frame took
		const uint32_t* read = nullptr;
		std::vector<Texture> textures;
		std::vector<Row> rows;
		uint32_t begins = 0u, room = 0u, step = 0u, frames = 0u;
		int64_t when[Frames]{};
		bool marked = false;
	};

	std::atomic<bool> gWanted{ false }, gBusy{ false };
	std::mutex gSaysMutex;
	std::string gSays;
	std::unique_ptr<Take> gTake; // under the lock that every evaluate has

	void Say(std::string text)
	{
		Log::Info("Recording: {}", text);
		std::lock_guard lock(gSaysMutex);
		gSays = std::move(text);
	}

	void GiveUp(const char* why)
	{
		Say(std::format("nothing was recorded, {}", why));
		gTake.reset();
		gBusy = false;
	}

	ID3D12Resource* Given(const NGXParameter& params, const char* name)
	{
		ID3D12Resource* is = params.GetOr<ID3D12Resource*>(name, nullptr);
		return is ? is : static_cast<ID3D12Resource*>(params.GetOr<void*>(name, nullptr));
	}

	uint64_t FreeMemory(ID3D12Device* device)
	{
		ComPtr<IDXGIFactory4> factory;
		ComPtr<IDXGIAdapter3> adapter;
		DXGI_QUERY_VIDEO_MEMORY_INFO info{};
		if (FAILED(CreateDXGIFactory2(0u, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))) ||
			FAILED(adapter->QueryVideoMemoryInfo(0u, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
			return 1ull << 30;
		return info.Budget > info.CurrentUsage ? info.Budget - info.CurrentUsage : 0u;
	}

	ComPtr<ID3D12Resource> Buffer(ID3D12Device* device, uint64_t bytes, D3D12_HEAP_TYPE heap)
	{
		const D3D12_HEAP_PROPERTIES where{ heap };
		const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0u, bytes, 1u, 1u, 1u, DXGI_FORMAT_UNKNOWN, { 1u, 0u }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
			heap == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE };
		ComPtr<ID3D12Resource> made;
		device->CreateCommittedResource(&where, D3D12_HEAP_FLAG_NONE, &desc, heap == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON, nullptr,
			IID_PPV_ARGS(&made)); // all zero, the counts begin with that
		return made;
	}

	uint32_t Tiles(uint64_t texels) { return static_cast<uint32_t>((texels + 7u) / 8u); }
	uint32_t Groups(const Texture& t) { return (Tiles(t.desc.Width) + 31u) / 32u; }

	// What the first frame has decides what is kept of them all. nullptr where it can be
	const char* Begin(ID3D12GraphicsCommandList* list, const NGXParameter& params)
	{
		gTake = std::make_unique<Take>();
		Take& t = *gTake;
		if (FAILED(list->GetDevice(IID_PPV_ARGS(&t.device))))
			return "the command list has no device";
		const Texture all[MostTextures] = {
			{ "hudless", "DLSSG.HUDLess", InputState }, { "backbuffer", "DLSSG.Backbuffer", PictureState, true }, { "ui", "DLSSG.UI", InputState }, { "depth", "DLSSG.Depth", InputState, true },
			{ "motion", "DLSSG.MVecs", InputState, true } };
		ID3D12Resource* const picture = Given(params, "DLSSG.Backbuffer");
		t.begins = 4u;
		uint64_t most = 0u;
		for (Texture one : all)
		{
			ID3D12Resource* const is = Given(params, one.parameter);
			if (is)
				one.desc = is->GetDesc();
			const bool can = is && (is == picture) == (one.state == PictureState) && one.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && one.desc.SampleDesc.Count == 1u &&
				!(one.desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) && KeptAs(one.desc.Format, one.as);
			if (!can && one.needed)
				return is ? "one of the game's textures can't be read" : "the game gave no picture, depth or motion vectors";
			if (!can)
				continue;
			if (one.state == PictureState && !t.textures.empty())
			{
				const Texture& before = t.textures.front();
				if (before.desc.Width == one.desc.Width && before.desc.Height == one.desc.Height && before.as.kinds == one.as.kinds)
					one.against = 0;
			}
			one.tables = t.begins;
			t.begins += 2u * Groups(one) * Tiles(one.desc.Height);
			const uint64_t tiles = uint64_t(Tiles(one.desc.Width)) * Tiles(one.desc.Height);
			for (uint32_t c = 0u; c < one.as.channels; ++c)
			{
				const uint32_t kind = one.as.kinds >> (8u * c) & 255u;
				most += tiles * 2u * (kind >> 5 == 2u ? 32u : kind >> 5 == 1u ? 16u : kind);
			}
			most += tiles + uint64_t(Groups(one)) * Tiles(one.desc.Height); // how wide each tile is
			t.textures.push_back(one);
		}

		// The most a frame can take is what it takes unpacked. Half of the free memory is given at most, and more than a frame packs to it isn't likely to be
		most += t.begins;
		uint64_t each = (std::min)({ most * 4u, FreeMemory(t.device.Get()) / 2u / Frames, uint64_t(480u) << 20 }) & ~uint64_t(255u);
		for (; each > most; each = each / 2u & ~uint64_t(255u)) // a quarter of the unpacked size is still tried
			if (t.words = Buffer(t.device.Get(), each * Frames, D3D12_HEAP_TYPE_DEFAULT); t.words)
				break;
		t.told = Buffer(t.device.Get(), 256u, D3D12_HEAP_TYPE_READBACK);
		void* at = nullptr;
		if (!t.words || !t.told || FAILED(t.told->Map(0u, nullptr, &at)))
			return "there isn't enough free video memory";
		t.read = static_cast<const uint32_t*>(at);
		t.room = static_cast<uint32_t>(each / 4u);

		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
		desc.CS = { g_XemfgFrameRecordPack, sizeof(g_XemfgFrameRecordPack) };
		const D3D12_DESCRIPTOR_HEAP_DESC heap{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, Frames * MostTextures * 2u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };
		if (FAILED(t.device->CreateRootSignature(0u, desc.CS.pShaderBytecode, desc.CS.BytecodeLength, IID_PPV_ARGS(&t.root))))
			return "the pass has no root signature";
		desc.pRootSignature = t.root.Get();
		if (FAILED(t.device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&t.pipeline))) || FAILED(t.device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&t.heap))))
			return "the pass couldn't be made";
		t.step = t.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		Say("the next eight frames are being recorded");
		return nullptr;
	}

	D3D12_RESOURCE_BARRIER Change(ID3D12Resource* of, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Transition = { of, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to };
		return b;
	}

	// false where a texture isn't the first frame's kind any more
	bool Pack(Take& t, ID3D12GraphicsCommandList* list, const NGXParameter& params)
	{
		ID3D12Resource* given[MostTextures]{};
		for (size_t i = 0u; i < t.textures.size(); ++i)
		{
			given[i] = Given(params, t.textures[i].parameter);
			if (!given[i])
				return false;
			const D3D12_RESOURCE_DESC is = given[i]->GetDesc(), &was = t.textures[i].desc;
			if (is.Width != was.Width || is.Height != was.Height || is.Format != was.Format || is.Flags != was.Flags)
				return false;
			for (size_t k = 0u; k < i; ++k)
				if (given[k] == given[i])
					return false;
		}

		D3D12_RESOURCE_BARRIER in[MostTextures], out[MostTextures];
		UINT changes = 0u;
		for (size_t i = 0u; i < t.textures.size(); ++i)
			if (t.textures[i].state != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
			{
				in[changes] = Change(given[i], t.textures[i].state, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
				out[changes++] = Change(given[i], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, t.textures[i].state);
			}
		if (changes)
			list->ResourceBarrier(changes, in);

		ID3D12DescriptorHeap* const heap = t.heap.Get();
		list->SetDescriptorHeaps(1u, &heap);
		list->SetComputeRootSignature(t.root.Get());
		list->SetPipelineState(t.pipeline.Get());
		const uint64_t begin = uint64_t(t.frames) * t.room * 4u;
		list->SetComputeRootUnorderedAccessView(2u, t.words->GetGPUVirtualAddress() + begin);
		const auto view = [&](uint32_t place, ID3D12Resource* of, DXGI_FORMAT format) {
			D3D12_SHADER_RESOURCE_VIEW_DESC desc{ format, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
			desc.Texture2D.MipLevels = 1u;
			D3D12_CPU_DESCRIPTOR_HANDLE to = heap->GetCPUDescriptorHandleForHeapStart();
			to.ptr += size_t(place) * t.step;
			t.device->CreateShaderResourceView(of, &desc, to);
		};
		for (size_t i = 0u; i < t.textures.size(); ++i)
		{
			const Texture& one = t.textures[i];
			const uint32_t place = (t.frames * MostTextures + static_cast<uint32_t>(i)) * 2u;
			view(place, given[i], one.as.view);
			view(place + 1u, one.against < 0 ? nullptr : given[one.against], one.against < 0 ? DXGI_FORMAT_R8G8B8A8_UNORM : t.textures[one.against].as.view);
			D3D12_GPU_DESCRIPTOR_HANDLE table = heap->GetGPUDescriptorHandleForHeapStart();
			table.ptr += uint64_t(place) * t.step;
			const uint32_t of[9] = { static_cast<uint32_t>(one.desc.Width), one.desc.Height, one.as.channels, one.as.kinds, one.tables, t.begins, t.room, one.against < 0 ? 0u : 1u, one.as.light ? 1u : 0u };
			list->SetComputeRoot32BitConstants(0u, 9u, of, 0u);
			list->SetComputeRootDescriptorTable(1u, table);
			list->Dispatch(Groups(one), Tiles(one.desc.Height), 1u);
		}
		if (changes)
			list->ResourceBarrier(changes, out);

		const D3D12_RESOURCE_BARRIER done = Change(t.words.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
		list->ResourceBarrier(1u, &done);
		list->CopyBufferRegion(t.told.Get(), t.frames * 4u, t.words.Get(), begin, 4u);
		const D3D12_RESOURCE_BARRIER again = Change(t.words.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		list->ResourceBarrier(1u, &again);
		t.when[t.frames++] = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
		return true;
	}

	// On the list of the frame after the last one: written by the card once all before it is through, on whichever queue the game puts its lists. The last
	// one's own list can't tell. It goes on with the mod's passes after that, and what it uses has to be there until its end
	void Mark(Take& t, ID3D12GraphicsCommandList* list)
	{
		ComPtr<ID3D12GraphicsCommandList2> later;
		if (FAILED(list->QueryInterface(IID_PPV_ARGS(&later))))
			return;
		const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER mark{ t.told->GetGPUVirtualAddress() + Frames * 4u, Marker };
		const D3D12_WRITEBUFFERIMMEDIATE_MODE mode = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
		later->WriteBufferImmediate(1u, &mark, &mode);
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(t.told)); // and for this one
		t.marked = true;
	}

	void Keep(Take& t, const NGXParameter& params)
	{
		Row row{ params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1u), params.GetOr<uint32_t>("DLSSG.MultiFrameCount", 1u), t.frames - 1u, {} };
		for (const char* const name : Numbers)
		{
			unsigned int whole = 0u;
			float real = 0.0f;
			const uint32_t has = (params.Get(name, &whole) == NGX_SUCCESS ? 1u : 0u) | (params.Get(name, &real) == NGX_SUCCESS ? 2u : 0u);
			uint32_t bits;
			std::memcpy(&bits, &real, 4u);
			row.values.insert(row.values.end(), { has, has & 1u ? whole : 0u, has & 2u ? bits : 0u });
		}
		for (const char* const name : Matrices)
		{
			const void* const from = params.GetOr<void*>(name, nullptr);
			uint32_t values[17]{ from ? 1u : 0u };
			if (from)
				std::memcpy(values + 1, from, 64u);
			row.values.insert(row.values.end(), values, values + 17);
		}
		t.rows.push_back(std::move(row));
	}

	template <class T> void Put(std::string& to, const T& value) { to.append(reinterpret_cast<const char*>(&value), sizeof(value)); }

	std::string Quoted(const std::string& text)
	{
		std::string out = "\"";
		for (const char c : text)
		{
			if (c == '"' || c == '\\')
				out += '\\';
			out += static_cast<unsigned char>(c) < 32u ? ' ' : c;
		}
		return out + '"';
	}
	std::string Narrow(const std::filesystem::path& path)
	{
		const auto text = path.u8string();
		return { reinterpret_cast<const char*>(text.data()), text.size() };
	}

	// nullptr where all of it is in the folder
	const char* Write(Take& t, std::filesystem::path& folder, uint64_t& bytes)
	{
		using namespace std::chrono_literals;
		const auto until = std::chrono::steady_clock::now() + 60s;
		const volatile uint32_t* const mark = t.read + Frames;
		while (*mark != Marker)
		{
			if (FAILED(t.device->GetDeviceRemovedReason()))
				return "the graphics device was lost";
			if (std::chrono::steady_clock::now() > until)
				return "the game never ran the command lists";
			std::this_thread::sleep_for(5ms);
		}
		uint32_t whole = 0u;
		uint64_t largest = 0u;
		for (; whole < Frames && uint64_t(t.begins) + t.read[whole] <= t.room; ++whole)
			largest = (std::max)(largest, (uint64_t(t.begins) + t.read[whole]) * 4u);
		if (whole < 2u)
			return "its frames don't fit into the free video memory";

		ComPtr<ID3D12CommandQueue> queue;
		ComPtr<ID3D12CommandAllocator> allocator;
		ComPtr<ID3D12GraphicsCommandList> list;
		ComPtr<ID3D12Fence> fence;
		const D3D12_COMMAND_QUEUE_DESC desc{ D3D12_COMMAND_LIST_TYPE_COPY };
		const ComPtr<ID3D12Resource> back = Buffer(t.device.Get(), largest, D3D12_HEAP_TYPE_READBACK);
		void* at = nullptr;
		if (!back || FAILED(back->Map(0u, nullptr, &at)) || FAILED(t.device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue))) ||
			FAILED(t.device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator))) || FAILED(t.device->CreateCommandList(0u, desc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list))) ||
			FAILED(list->Close()) || FAILED(t.device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
			return "it couldn't be copied from the graphics card";

		wchar_t game[MAX_PATH]{};
		GetModuleFileNameW(nullptr, game, MAX_PATH);
		SYSTEMTIME now{};
		GetLocalTime(&now);
		const std::filesystem::path name = std::filesystem::path(game).stem();
		folder = Log::ResolveLogDir() / L"recordings" / (name.wstring() + std::format(L" {:04}-{:02}-{:02} {:02}.{:02}.{:02}", now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond));
		std::error_code error;
		std::filesystem::create_directories(folder, error);
		std::ofstream data(folder / "frames.bin", std::ios::binary);
		std::string index;
		for (uint32_t n = 0u; n < whole; ++n)
		{
			const uint32_t words = t.begins + t.read[n], size = words * 4u;
			if (FAILED(allocator->Reset()) || FAILED(list->Reset(allocator.Get(), nullptr)))
				return "it couldn't be copied from the graphics card";
			list->CopyBufferRegion(back.Get(), 0u, t.words.Get(), uint64_t(n) * t.room * 4u, size);
			ID3D12CommandList* const lists[] = { list.Get() };
			if (FAILED(list->Close()))
				return "it couldn't be copied from the graphics card";
			queue->ExecuteCommandLists(1u, lists);
			if (FAILED(queue->Signal(fence.Get(), n + 1u)) || FAILED(fence->SetEventOnCompletion(n + 1u, nullptr)) || FAILED(t.device->GetDeviceRemovedReason()))
				return "the graphics device was lost";
			std::memcpy(at, &words, 4u);

			// In one block that isn't packed any further
			std::string head;
			head.append("NRZ1", 4u);
			Put(head, uint32_t(1u));
			Put(head, uint64_t(size));
			Put(head, size);
			Put(head, int32_t(0));
			Put(head, size | 0x80000000u);
			index.append("NRI1", 4u);
			Put(index, n);
			Put(index, uint64_t(n));
			Put(index, bytes);
			Put(index, uint64_t(head.size()) + size);
			Put(index, t.when[n]);
			for (const uint32_t none : { 0u, 0u, 0u, size, 0u, 0u })
				Put(index, none);
			data.write(head.data(), static_cast<std::streamsize>(head.size()));
			data.write(static_cast<const char*>(at), size);
			bytes += head.size() + size;
		}

		std::string rows;
		for (const Row& row : t.rows)
			if (row.frame < whole)
			{
				rows.append("NRP1", 4u);
				for (const uint32_t v : { row.index, row.count, 0u })
					Put(rows, v);
				Put(rows, uint64_t(row.frame));
				Put(rows, t.when[row.frame]);
				rows.append(reinterpret_cast<const char*>(row.values.data()), row.values.size() * 4u);
			}

		std::string about = std::format("{{\n \"format\": \"{}\",\n \"coding\": 3,\n \"feature\": \"fg\",\n \"source\": \"ngx-dlssg\",\n \"game\": {},\n \"parameters\": [", Format, Quoted(Narrow(name)));
		const auto names = [&](const auto& of) {
			for (const char* const n : of)
				about += std::format("{}\"{}\"", n == of[0] ? "" : ", ", n);
		};
		names(Numbers);
		about += "],\n \"matrices\": [";
		names(Matrices);
		about += "],\n \"textures\": [";
		for (const Texture& one : t.textures)
			about += std::format("{}\n  {{ \"role\": \"{}\", \"vk_format\": {}, \"width\": {}, \"height\": {}, \"channels\": {}, \"kinds\": {}, \"reference\": {}, \"table\": {}, \"depth\": {} }}",
				&one == t.textures.data() ? "" : ",", one.role, one.as.vulkan, one.desc.Width, one.desc.Height, one.as.channels, one.as.kinds,
				one.against < 0 ? std::string("null") : std::format("\"{}\"", t.textures[one.against].role), one.tables, std::strcmp(one.role, "depth") == 0);
		about += "\n ]\n}\n";
		std::ofstream(folder / "frames.idx", std::ios::binary) << index;
		std::ofstream(folder / "params.bin", std::ios::binary) << rows;
		std::ofstream(folder / "record.json", std::ios::binary) << about;
		data.close();
		if (!data || !std::filesystem::exists(folder / "record.json", error))
			return "the files couldn't be written";
		if (whole < Frames)
			Log::Warn("Recording: {} of {} frames, the others don't fit into the free video memory", whole, Frames);
		return nullptr;
	}

	// The files are written beside the game's own threads, and the dll stays until that is through
	void Finish()
	{
		Take* const t = gTake.release();
		if (!t->marked)
		{
			delete t;
			Say("nothing was recorded, this Direct3D 12 can't tell when a command list is through");
			gBusy = false;
			return;
		}
		HMODULE self = nullptr;
		GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&Finish), &self);
		std::thread([t, self] {
			Say("the frames are being written to files");
			std::filesystem::path folder;
			uint64_t bytes = 0u;
			const char* why = "it couldn't be written";
			try
			{
				why = Write(*t, folder, bytes);
			}
			catch (...)
			{
			}
			const bool through = t->read[Frames] == Marker || FAILED(t->device->GetDeviceRemovedReason());
			Say(why ? std::format("nothing was recorded, {}", why) : std::format("recorded, {} MB in {}", (bytes + (1u << 19)) >> 20, Narrow(folder)));
			if (through)
				delete t; // else the card may still get to it
			gBusy = false;
			if (self)
				FreeLibraryAndExitThread(self, 0u);
		}).detach();
	}
}

void recording::Start()
{
	if (!gBusy.exchange(true))
	{
		Say("it begins with the next frame that the game gives");
		gWanted = true;
	}
}

bool recording::Busy() { return gBusy.load(std::memory_order_relaxed); }

std::string recording::Status()
{
	std::lock_guard lock(gSaysMutex);
	return gSays;
}

void recording::Evaluate(ID3D12GraphicsCommandList* list, const NGXParameter& params) noexcept
{
	if (!gWanted.load(std::memory_order_relaxed))
		return;
	try
	{
		const uint32_t index = params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1u);
		if (index <= 1u)
		{
			if (gTake && gTake->frames == Frames)
			{
				gWanted = false;
				Mark(*gTake, list);
				return Finish();
			}
			const char* const why = gTake ? nullptr : Begin(list, params);
			if (why || !Pack(*gTake, list, params))
			{
				gWanted = false;
				if (gTake && gTake->frames)
					gTake.release(); // the lists before may still be on their way: a few hundred MB until the game ends, once
				return GiveUp(why ? why : "the game's textures changed on the way");
			}
		}
		if (!gTake || !gTake->frames)
			return;
		Keep(*gTake, params);
	}
	catch (...)
	{
		gWanted = false;
		(void)gTake.release();
		gBusy = false;
	}
}
