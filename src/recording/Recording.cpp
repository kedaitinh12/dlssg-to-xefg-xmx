// SPDX-License-Identifier: GPL-3.0-or-later
#include "Recording.h"

#include "../Log.h"
#include "../StackRoom.h"
#include "../Util.h"
#include "../rr/RrHost.h"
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
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace
{
	using Microsoft::WRL::ComPtr;

	constexpr uint32_t Frames = 8u;
	constexpr uint32_t Marker = 0x52454344u;
	constexpr const char* Format = "frames-record-4"; // the name that the layout's own tool looks for is another one

	// The states of an evaluate (FrameGenerator.cpp)
	constexpr auto PictureState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr auto InputState = D3D12_RESOURCE_STATE_COPY_DEST;

	constexpr const char* FgNumbers[] = {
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
	constexpr const char* FgMatrices[] = { "DLSSG.CameraViewToClip", "DLSSG.ClipToCameraView", "DLSSG.ClipToLensClip", "DLSSG.ClipToPrevClip", "DLSSG.PrevClipToClip" };

	// A texture that is kept where the game gives it, under one of two names
	struct Role
	{
		const char* role;
		const char* parameter;
		D3D12_RESOURCE_STATES state;
		bool needed = false;
		const char* like = nullptr; // one before it that it hardly differs from: only the difference is kept, where they are of one kind
		const char* other = nullptr;
	};
	constexpr Role FgRoles[] = {
		{ "hudless", "DLSSG.HUDLess", InputState }, { "backbuffer", "DLSSG.Backbuffer", PictureState, true, "hudless" }, { "ui", "DLSSG.UI", InputState },
		{ "depth", "DLSSG.Depth", InputState, true }, { "motion", "DLSSG.MVecs", InputState, true } };

	// What a game gives ray reconstruction. Where the part of a texture begins that is used is said by the name in Subrect.Base (src/rr)
	constexpr auto Readable = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
	constexpr Role RrRoles[] = {
		{ "color", "Color", Readable, true }, { "depth", "Depth", Readable, true }, { "motion", "MotionVectors", Readable, true }, { "normals", "GBuffer.Normals", Readable },
		{ "roughness", "GBuffer.Roughness", Readable }, { "diffuse_albedo", "DLSS.Input.DiffuseAlbedo", Readable, false, nullptr, "GBuffer.DiffuseAlbedo" },
		{ "specular_albedo", "DLSS.Input.SpecularAlbedo", Readable, false, nullptr, "GBuffer.SpecularAlbedo" }, { "specular_hit_distance", "DLSSD.SpecularHitDistance", Readable },
		{ "specular_ray", "DLSSD.SpecularRayDirectionHitDistance", Readable }, { "diffuse_hit_distance", "DLSSD.DiffuseHitDistance", Readable },
		{ "diffuse_ray", "DLSSD.DiffuseRayDirectionHitDistance", Readable }, { "color_before_particles", "DLSSD.ColorBeforeParticles", Readable, false, "color" },
		{ "color_before_fog", "DLSSD.ColorBeforeFog", Readable, false, "color" }, { "transparency", "DLSS.TransparencyLayer", Readable },
		{ "skin", "DLSSD.ScreenSpaceSubsurfaceScatteringGuide", Readable }, { "disocclusion", "DLSS.DisocclusionMask", Readable },
		{ "marked", "DLSS.Input.Bias.Current.Color.Mask", Readable }, { "responsivity", "DLSSD.ResponsivityMask", Readable }, { "exposure", "ExposureTexture", Readable } };
	constexpr const char* RrNumbers[] = {
		"Width", "Height", "OutWidth", "OutHeight", "DLSS.Feature.Create.Flags", "DLSS.Use.HW.Depth", "DLSS.Roughness.Mode", // Made: these seven first
		"DLSS.Render.Subrect.Dimensions.Width", "DLSS.Render.Subrect.Dimensions.Height", "Reset", "Jitter.Offset.X", "Jitter.Offset.Y", "MV.Scale.X", "MV.Scale.Y",
		"DLSS.Pre.Exposure", "DLSS.Exposure.Scale", "FrameTimeDeltaInMsec", "DLSS.Denoise.Mode",
		"DLSS.Input.Color.Subrect.Base.X", "DLSS.Input.Color.Subrect.Base.Y", "DLSS.Input.Depth.Subrect.Base.X", "DLSS.Input.Depth.Subrect.Base.Y",
		"DLSS.Input.MV.Subrect.Base.X", "DLSS.Input.MV.Subrect.Base.Y", "DLSS.Input.Normals.Subrect.Base.X", "DLSS.Input.Normals.Subrect.Base.Y",
		"DLSS.Input.Roughness.Subrect.Base.X", "DLSS.Input.Roughness.Subrect.Base.Y", "DLSS.Input.DiffuseAlbedo.Subrect.Base.X", "DLSS.Input.DiffuseAlbedo.Subrect.Base.Y",
		"DLSS.Input.SpecularAlbedo.Subrect.Base.X", "DLSS.Input.SpecularAlbedo.Subrect.Base.Y", "DLSSD.SpecularHitDistance.Subrect.Base.X", "DLSSD.SpecularHitDistance.Subrect.Base.Y",
		"DLSSD.SpecularRayDirectionHitDistance.Subrect.Base.X", "DLSSD.SpecularRayDirectionHitDistance.Subrect.Base.Y", "DLSSD.DiffuseHitDistance.Subrect.Base.X",
		"DLSSD.DiffuseHitDistance.Subrect.Base.Y", "DLSSD.DiffuseRayDirectionHitDistance.Subrect.Base.X", "DLSSD.DiffuseRayDirectionHitDistance.Subrect.Base.Y",
		"DLSSD.ColorBeforeParticles.Subrect.Base.X", "DLSSD.ColorBeforeParticles.Subrect.Base.Y", "DLSS.TransparencyLayer.Subrect.Base.X", "DLSS.TransparencyLayer.Subrect.Base.Y",
		"DLSS.DisocclusionMask.Subrect.Base.X", "DLSS.DisocclusionMask.Subrect.Base.Y", "DLSS.Input.Bias.Current.Color.Subrect.Base.X", "DLSS.Input.Bias.Current.Color.Subrect.Base.Y",
		"DLSSD.ResponsivityMask.Subrect.Base.X", "DLSSD.ResponsivityMask.Subrect.Base.Y", "DLSS.Output.Subrect.Base.X", "DLSS.Output.Subrect.Base.Y",
	};
	constexpr const char* RrMatrices[] = { "WorldToViewMatrix", "ViewToClipMatrix" };

	struct Layout
	{
		const char *feature, *source;
		const wchar_t* folder; // behind the game's name
		std::span<const Role> roles;
		std::span<const char* const> numbers, matrices;
		const char* picture;   // the parameter of the texture that has a state of its own, and can't be one of the others at once
		const char* lacks;
	};
	constexpr Layout Fg{ "fg", "ngx-dlssg", L"", FgRoles, FgNumbers, FgMatrices, "DLSSG.Backbuffer", "the game gave no picture, depth or motion vectors" };
	constexpr Layout Rr{ "rr", "ngx-dlssd", L" ray reconstruction", RrRoles, RrNumbers, RrMatrices, nullptr, "the game gave no picture, depth or motion vectors" };
	constexpr uint32_t MostTextures = static_cast<uint32_t>(std::size(RrRoles));
	static_assert(std::size(FgRoles) <= MostTextures);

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
	// What only ray reconstruction is given, read as src/rr reads it. Numbers from -1 to 1 are kept as floats: a half doesn't hold each of them exactly
	bool SceneKeptAs(DXGI_FORMAT format, Kept& as)
	{
		switch (format = rr::ReadAs(format))
		{
		case DXGI_FORMAT_R8_UNORM: as = { format, 1u, 8u, 9u }; return true;
		case DXGI_FORMAT_R8G8_UNORM: as = { format, 2u, Eight & 0xFFFFu, 16u }; return true;
		case DXGI_FORMAT_R16_FLOAT: as = { format, 1u, Halves & 0xFFu, 76u }; return true;
		case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: as = { format, 4u, Halves, 97u }; return true;
		case DXGI_FORMAT_R8_SNORM: case DXGI_FORMAT_R16_SNORM: as = { format, 1u, Floats & 0xFFu, 100u }; return true;
		case DXGI_FORMAT_R8G8_SNORM: as = { format, 2u, Floats & 0xFFFFu, 103u }; return true;
		case DXGI_FORMAT_R32G32B32_FLOAT: as = { format, 3u, Floats & 0xFFFFFFu, 106u }; return true;
		case DXGI_FORMAT_R8G8B8A8_SNORM: case DXGI_FORMAT_R16G16B16A16_SNORM: as = { format, 4u, Floats, 109u }; return true;
		case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: as = { format, 1u, Floats & 0xFFu, 126u }; return true;
		default: return KeptAs(format, as);
		}
	}

	struct Texture
	{
		const char* role = nullptr;
		const char* parameter = nullptr;
		D3D12_RESOURCE_STATES state{};
		D3D12_RESOURCE_DESC desc{};
		Kept as{};
		int against = -1; // which one of those before it is taken off
		uint32_t tables = 0u;
		uint32_t given = 0u; // native Vulkan: its VkFormat
	};

	// The same for a VkFormat, and the DXGI_FORMAT that the files name for it: a depth of 24 bits comes back as a float
	bool VulkanKeptAs(uint32_t format, Kept& as, DXGI_FORMAT& dxgi)
	{
		switch (format)
		{
		case 37u: case 51u: dxgi = DXGI_FORMAT_R8G8B8A8_UNORM; break;      // R8G8B8A8, A8B8G8R8_PACK32
		case 43u: case 57u: dxgi = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB; break;
		case 44u: dxgi = DXGI_FORMAT_B8G8R8A8_UNORM; break;
		case 50u: dxgi = DXGI_FORMAT_B8G8R8A8_UNORM_SRGB; break;
		case 58u: case 64u: dxgi = DXGI_FORMAT_R10G10B10A2_UNORM; break;   // A2R10G10B10, A2B10G10R10
		case 91u: dxgi = DXGI_FORMAT_R16G16B16A16_UNORM; break;
		case 97u: dxgi = DXGI_FORMAT_R16G16B16A16_FLOAT; break;
		case 109u: dxgi = DXGI_FORMAT_R32G32B32A32_FLOAT; break;
		case 122u: dxgi = DXGI_FORMAT_R11G11B10_FLOAT; break;              // B10G11R11
		case 83u: dxgi = DXGI_FORMAT_R16G16_FLOAT; break;
		case 103u: dxgi = DXGI_FORMAT_R32G32_FLOAT; break;
		case 70u: case 124u: dxgi = DXGI_FORMAT_R16_UNORM; break;          // R16, D16
		case 100u: case 125u: case 126u: case 129u: case 130u: dxgi = DXGI_FORMAT_R32_FLOAT; break; // R32, and the depths of 24 and 32 bits
		default: return false;
		}
		return KeptAs(dxgi, as);
	}

	struct Row { uint32_t index, count, frame; std::vector<uint32_t> values; };

	// One press of the button: its own from the first frame until the files are written
	struct Take
	{
		const Layout* layout = nullptr;
		ComPtr<ID3D12Device> device;
		ComPtr<ID3D12RootSignature> root;
		ComPtr<ID3D12PipelineState> pipeline;
		ComPtr<ID3D12DescriptorHeap> heap;
		ComPtr<ID3D12Resource> words, told; // what the card packs, a frame after the other, and how much of it each frame took
		const uint32_t* read = nullptr;
		std::shared_ptr<recording::VulkanMemory> vulkan; // in place of all of that
		std::vector<Texture> textures;
		std::vector<Row> rows;
		uint32_t begins = 0u, room = 0u, step = 0u, frames = 0u;
		int64_t when[Frames]{};
		bool marked = false;
	};

	std::atomic<bool> gBusy{ false };
	std::mutex gSaysMutex;
	std::string gSays;
	struct Side
	{
		const Layout& layout;
		std::atomic<bool> wanted{ false };
		std::unique_ptr<Take> take; // under the lock that every evaluate has
	};
	Side gFg{ Fg }, gRr{ Rr };
	std::mutex gRrMutex; // each of src/rr's has a lock of its own
	std::atomic<uint64_t> gRrLast{ 0u };

	void Say(std::string text)
	{
		Log::Info("Recording: {}", text);
		std::lock_guard lock(gSaysMutex);
		gSays = std::move(text);
	}

	void GiveUp(Side& side, const char* why)
	{
		Say(std::format("nothing was recorded, {}", why));
		side.take.reset();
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
			IID_PPV_ARGS(&made));
		return made;
	}

	uint32_t Tiles(uint64_t texels) { return static_cast<uint32_t>((texels + 7u) / 8u); }
	uint32_t Groups(const Texture& t) { return (Tiles(t.desc.Width) + 31u) / 32u; }

	// A texture that is kept, after the ones before it. most: how many words it can take
	void Add(Take& t, const Role& role, Texture& one, uint64_t& most)
	{
		for (size_t i = 0u; role.like && i < t.textures.size(); ++i)
		{
			const Texture& before = t.textures[i];
			if (std::strcmp(before.role, role.like) == 0 && before.desc.Width == one.desc.Width && before.desc.Height == one.desc.Height && before.as.kinds == one.as.kinds)
				one.against = static_cast<int>(i);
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

	D3D12_RESOURCE_BARRIER Change(ID3D12Resource* of, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to)
	{
		D3D12_RESOURCE_BARRIER b{};
		b.Transition = { of, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to };
		return b;
	}

	// What the first frame has decides what is kept of them all. nullptr where it can be
	const char* Begin(Side& side, ID3D12GraphicsCommandList* list, const NGXParameter& params)
	{
		side.take = std::make_unique<Take>();
		Take& t = *side.take;
		const Layout& layout = side.layout;
		t.layout = &layout;
		if (FAILED(list->GetDevice(IID_PPV_ARGS(&t.device))))
			return "the command list has no device";
		ID3D12Resource* const picture = layout.picture ? Given(params, layout.picture) : nullptr;
		t.begins = 4u;
		uint64_t most = 0u;
		for (const Role& role : layout.roles)
		{
			Texture one{ role.role, role.parameter, role.state };
			ID3D12Resource* is = Given(params, one.parameter);
			if (!is && role.other)
				is = Given(params, one.parameter = role.other);
			if (is)
				one.desc = is->GetDesc();
			const bool can = is && (!layout.picture || (is == picture) == (std::strcmp(role.parameter, layout.picture) == 0)) && one.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
				one.desc.SampleDesc.Count == 1u && !(one.desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) && (&layout == &Rr ? SceneKeptAs : KeptAs)(one.desc.Format, one.as);
			if (!can && role.needed)
				return is ? "one of the game's textures can't be read" : layout.lacks;
			if (!can)
				continue;
			Add(t, role, one, most);
		}

		// The most a frame can take is what it takes unpacked. Half of the free memory is given at most, and more than a frame packs to it isn't likely to be
		most += t.begins;
		// Windows says that nothing is free where a game has more than it should. Up to 64 MB aren't what matters then
		const uint64_t free = FreeMemory(t.device.Get());
		uint64_t each = (std::min)({ most * 4u, (std::max)(free / 2u, uint64_t(64u) << 20) / Frames, uint64_t(480u) << 20 }) & ~uint64_t(255u);
		for (; each > most; each = each / 2u & ~uint64_t(255u)) // a quarter of the unpacked size is still tried
			if (t.words = Buffer(t.device.Get(), each * Frames, D3D12_HEAP_TYPE_DEFAULT); t.words)
				break;
		t.told = Buffer(t.device.Get(), 256u, D3D12_HEAP_TYPE_READBACK);
		void* at = nullptr;
		if (!t.words || !t.told || FAILED(t.told->Map(0u, nullptr, &at)))
			return "there isn't enough free video memory";
		t.read = static_cast<const uint32_t*>(at);
		t.room = static_cast<uint32_t>(each / 4u);
		Log::Info("Recording: {} KB for a frame, {} KB unpacked, {} textures, {} MB of video memory are free", each >> 10, most >> 8, t.textures.size(), free >> 20);

		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
		desc.CS = { g_XemfgFrameRecordPack, sizeof(g_XemfgFrameRecordPack) };
		const D3D12_DESCRIPTOR_HEAP_DESC heap{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, Frames * MostTextures * 2u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };
		if (FAILED(t.device->CreateRootSignature(0u, desc.CS.pShaderBytecode, desc.CS.BytecodeLength, IID_PPV_ARGS(&t.root))))
			return "the pass has no root signature";
		desc.pRootSignature = t.root.Get();
		if (FAILED(stack_room::ComputePipeline(t.device, &desc, IID_PPV_ARGS(&t.pipeline))) || FAILED(t.device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&t.heap))))
			return "the pass couldn't be made";
		t.step = t.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		// The counts begin with 0. A new buffer isn't always all zero: on WARP it had what was in that memory before
		ComPtr<ID3D12GraphicsCommandList2> writes;
		if (FAILED(list->QueryInterface(IID_PPV_ARGS(&writes))))
			return "this Windows is too old for it";
		D3D12_WRITEBUFFERIMMEDIATE_PARAMETER zeros[Frames]{};
		for (uint32_t n = 0u; n < Frames; ++n)
			zeros[n].Dest = t.words->GetGPUVirtualAddress() + n * each;
		writes->WriteBufferImmediate(Frames, zeros, nullptr);
		const D3D12_RESOURCE_BARRIER ready = Change(t.words.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		list->ResourceBarrier(1u, &ready);
		Say("the next eight frames are being recorded");
		return nullptr;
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
				if (given[k] == given[i] && t.layout->picture) // its state can't be changed twice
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

	// The two for native Vulkan
	const char* BeginVulkan(Side& side, recording::VulkanCard& card, const NGXParameter& params)
	{
		side.take = std::make_unique<Take>();
		Take& t = *side.take;
		t.layout = &side.layout;
		t.begins = 4u;
		uint64_t most = 0u;
		for (const Role& role : side.layout.roles)
		{
			const recording::VulkanTexture is = card.Given(params, role.parameter);
			Texture one{ role.role, role.parameter };
			if (!is.image || !VulkanKeptAs(is.format, one.as, one.desc.Format))
			{
				if (role.needed)
					return is.image ? "one of the game's textures can't be read" : side.layout.lacks;
				continue;
			}
			one.desc.Width = is.width;
			one.desc.Height = is.height;
			one.given = is.format;
			Add(t, role, one, most);
		}
		most += t.begins;
		uint64_t each = (std::min)(most * 4u, uint64_t(256u) << 20) & ~uint64_t(255u);
		for (; each > most; each = each / 2u & ~uint64_t(255u))
			if (t.vulkan = card.Make(each, Frames); t.vulkan)
				break;
		if (!t.vulkan)
			return "there isn't enough free memory";
		t.read = t.vulkan->told;
		t.room = static_cast<uint32_t>(each / 4u);
		Log::Info("Recording: {} KB for a frame, {} KB unpacked, {} textures, native Vulkan", each >> 10, most >> 8, t.textures.size());
		Say("the next eight frames are being recorded");
		return nullptr;
	}
	bool PackVulkan(Take& t, recording::VulkanCard& card, const NGXParameter& params)
	{
		recording::VulkanTexture given[MostTextures];
		for (size_t i = 0u; i < t.textures.size(); ++i)
		{
			given[i] = card.Given(params, t.textures[i].parameter);
			const D3D12_RESOURCE_DESC& was = t.textures[i].desc;
			if (!given[i].image || given[i].width != was.Width || given[i].height != was.Height || given[i].format != t.textures[i].given)
				return false;
		}
		card.Begin(*t.vulkan);
		for (size_t i = 0u; i < t.textures.size(); ++i)
		{
			const Texture& one = t.textures[i];
			const uint32_t of[9] = { given[i].width, given[i].height, one.as.channels, one.as.kinds, one.tables, t.begins, t.room, one.against < 0 ? 0u : 1u, one.as.light ? 1u : 0u };
			if (!card.Pack(*t.vulkan, given[i], one.against < 0 ? nullptr : &given[one.against], of, Groups(one), Tiles(one.desc.Height)))
				return false;
		}
		card.Keep(*t.vulkan, t.frames, uint64_t(t.room) * 4u);
		t.when[t.frames++] = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
		return true;
	}

	// made: what the first numbers are where the parameters don't have them, negative where nothing is known
	void Keep(Take& t, const NGXParameter& params, uint32_t index, std::span<const int64_t> made)
	{
		Row row{ index, t.layout == &Fg ? params.GetOr<uint32_t>("DLSSG.MultiFrameCount", 1u) : 1u, t.frames - 1u, {} };
		for (size_t i = 0u; i < t.layout->numbers.size(); ++i)
		{
			const char* const name = t.layout->numbers[i];
			unsigned int whole = 0u;
			float real = 0.0f;
			uint32_t has = (params.Get(name, &whole) == NGX_SUCCESS ? 1u : 0u) | (params.Get(name, &real) == NGX_SUCCESS ? 2u : 0u);
			if (i < made.size() && made[i] >= 0 && !(has & 1u))
			{
				whole = static_cast<unsigned int>(made[i]);
				has |= 1u;
			}
			uint32_t bits;
			std::memcpy(&bits, &real, 4u);
			row.values.insert(row.values.end(), { has, has & 1u ? whole : 0u, has & 2u ? bits : 0u });
		}
		for (const char* const name : t.layout->matrices)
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
			if (t.device && FAILED(t.device->GetDeviceRemovedReason()))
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
		{
			Log::Warn("Recording: frame {} takes {} KB of the {} KB that there are for it", whole + 1u, (uint64_t(t.begins) + t.read[whole]) >> 8, t.room >> 8);
			return "its frames don't fit into the free video memory";
		}

		ComPtr<ID3D12CommandQueue> queue;
		ComPtr<ID3D12CommandAllocator> allocator;
		ComPtr<ID3D12GraphicsCommandList> list;
		ComPtr<ID3D12Fence> fence;
		const D3D12_COMMAND_QUEUE_DESC desc{ D3D12_COMMAND_LIST_TYPE_COPY };
		const ComPtr<ID3D12Resource> back = t.device ? Buffer(t.device.Get(), largest, D3D12_HEAP_TYPE_READBACK) : nullptr;
		void* at = nullptr;
		if (t.vulkan)
			; // the command buffers have copied it
		else if (!back || FAILED(back->Map(0u, nullptr, &at)) || FAILED(t.device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue))) ||
			FAILED(t.device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator))) || FAILED(t.device->CreateCommandList(0u, desc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list))) ||
			FAILED(list->Close()) || FAILED(t.device->CreateFence(0u, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
			return "it couldn't be copied from the graphics card";

		wchar_t game[MAX_PATH]{};
		GetModuleFileNameW(nullptr, game, MAX_PATH);
		SYSTEMTIME now{};
		GetLocalTime(&now);
		const std::filesystem::path name = std::filesystem::path(game).stem();
		folder = Log::ResolveLogDir() / L"recordings" / (name.wstring() + t.layout->folder + std::format(L" {:04}-{:02}-{:02} {:02}.{:02}.{:02}", now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond));
		std::error_code error;
		std::filesystem::create_directories(folder, error);
		std::ofstream data(folder / "frames.bin", std::ios::binary);
		std::string index;
		for (uint32_t n = 0u; n < whole; ++n)
		{
			const uint32_t words = t.begins + t.read[n], size = words * 4u;
			if (t.vulkan)
				at = t.vulkan->words + size_t(n) * t.room;
			else
			{
				if (FAILED(allocator->Reset()) || FAILED(list->Reset(allocator.Get(), nullptr)))
					return "it couldn't be copied from the graphics card";
				list->CopyBufferRegion(back.Get(), 0u, t.words.Get(), uint64_t(n) * t.room * 4u, size);
				ID3D12CommandList* const lists[] = { list.Get() };
				if (FAILED(list->Close()))
					return "it couldn't be copied from the graphics card";
				queue->ExecuteCommandLists(1u, lists);
				if (FAILED(queue->Signal(fence.Get(), n + 1u)) || FAILED(fence->SetEventOnCompletion(n + 1u, nullptr)) || FAILED(t.device->GetDeviceRemovedReason()))
					return "the graphics device was lost";
			}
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

		std::string about = std::format("{{\n \"format\": \"{}\",\n \"coding\": 3,\n \"feature\": \"{}\",\n \"source\": \"{}\",\n \"game\": {},\n \"parameters\": [", Format, t.layout->feature,
			t.layout->source, Quoted(Narrow(name)));
		const auto names = [&](const auto& of) {
			for (const char* const n : of)
				about += std::format("{}\"{}\"", n == of[0] ? "" : ", ", n);
		};
		names(t.layout->numbers);
		about += "],\n \"matrices\": [";
		names(t.layout->matrices);
		about += "],\n \"textures\": [";
		for (const Texture& one : t.textures)
			about += std::format("{}\n  {{ \"role\": \"{}\", \"parameter\": \"{}\", \"vk_format\": {}, \"width\": {}, \"height\": {}, \"channels\": {}, \"kinds\": {}, \"reference\": {}, \"table\": {}, \"depth\": {}, \"dxgi_format\": {}, \"flags\": {} }}",
				&one == t.textures.data() ? "" : ",", one.role, one.parameter, one.as.vulkan, one.desc.Width, one.desc.Height, one.as.channels, one.as.kinds,
				one.against < 0 ? std::string("null") : std::format("\"{}\"", t.textures[one.against].role), one.tables, std::strcmp(one.role, "depth") == 0, static_cast<uint32_t>(one.desc.Format),
				static_cast<uint32_t>(one.desc.Flags));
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
	void Finish(Side& side)
	{
		Take* const t = side.take.release();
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
			const bool through = t->read[Frames] == Marker || (t->device && FAILED(t->device->GetDeviceRemovedReason()));
			Say(why ? std::format("nothing was recorded, {}", why) : std::format("recorded, {} MB in {}", (bytes + (1u << 19)) >> 20, Narrow(folder)));
			if (through)
				delete t; // else the card may still get to it
			gBusy = false;
			if (self)
				FreeLibraryAndExitThread(self, 0u);
		}).detach();
	}
}

void recording::Start(What what)
{
	if (!gBusy.exchange(true))
	{
		Say("it begins with the next frame that the game gives");
		(what == What::RayReconstruction ? gRr : gFg).wanted = true;
	}
}

bool recording::Busy() { return gBusy.load(std::memory_order_relaxed); }

bool recording::RayReconstructionRuns()
{
	const uint64_t last = gRrLast.load(std::memory_order_relaxed);
	return last != 0u && GetTickCount64() - last < 2000u;
}

std::string recording::Status()
{
	std::lock_guard lock(gSaysMutex);
	return gSays;
}

namespace
{
	// index: from 1 on, of the frames that are generated between two of the game's. card: native Vulkan's, in place of the list
	void Evaluate(Side& side, ID3D12GraphicsCommandList* list, const NGXParameter& params, uint32_t index, std::span<const int64_t> made, recording::VulkanCard* card = nullptr) noexcept
	{
		try
		{
			std::unique_ptr<Take>& take = side.take;
			if (index <= 1u)
			{
				if (take && take->frames == Frames)
				{
					side.wanted = false;
					if (card)
						card->Mark(*take->vulkan, Frames, Marker);
					else
						Mark(*take, list);
					take->marked = take->marked || card;
					return Finish(side);
				}
				const char* const why = take ? nullptr : card ? BeginVulkan(side, *card, params) : Begin(side, list, params);
				if (why || !(card ? PackVulkan(*take, *card, params) : Pack(*take, list, params)))
				{
					side.wanted = false;
					if (take && take->frames)
						(void)take.release(); // the lists before may still be on their way: a few hundred MB until the game ends, once
					return GiveUp(side, why ? why : "the game's textures changed on the way");
				}
			}
			if (!take || !take->frames)
				return;
			Keep(*take, params, index, made);
		}
		catch (...)
		{
			side.wanted = false;
			(void)side.take.release();
			gBusy = false;
		}
	}
}

void recording::Evaluate(ID3D12GraphicsCommandList* list, const NGXParameter& params) noexcept
{
	if (gFg.wanted.load(std::memory_order_relaxed))
		::Evaluate(gFg, list, params, params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1u), {});
}

void recording::EvaluateVulkan(VulkanCard& card, const NGXParameter& params) noexcept
{
	if (gFg.wanted.load(std::memory_order_relaxed))
		::Evaluate(gFg, nullptr, params, params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1u), {}, &card);
}

void recording::EvaluateRayReconstruction(ID3D12GraphicsCommandList* list, const NGXParameter& params, const Made& made) noexcept
{
	gRrLast.store(GetTickCount64(), std::memory_order_relaxed);
	if (!gRr.wanted.load(std::memory_order_relaxed))
		return;
	const std::lock_guard lock(gRrMutex);
	if (!gRr.wanted.load(std::memory_order_relaxed))
		return;
	const int64_t numbers[] = { made.width, made.height, made.outWidth, made.outHeight, made.flags, made.hardwareDepth, made.packedRoughness };
	::Evaluate(gRr, list, params, 1u, numbers);
}
