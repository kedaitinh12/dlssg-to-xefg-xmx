#pragma once

// Runtime probe for native D3D12 hardware INT8 wave-matrix (WMMA) backends:
// 1. AMD D3D12 driver extension (amdxc64.dll -> AmdExtD3DCreateInterface, RDNA 4+)
// 2. DirectX Shader Model 6.10 Linear Algebra / Cooperative Vectors (Agility SDK 1.621+, Wave32)
//
// When native D3D12 WMMA shaders (programs/wmma/amd_ext/*.dxbc or programs/wmma/linalg/*.dxbc)
// are present and the device supports the corresponding backend, D3D12 games can run hardware WMMA
// directly on the game's own D3D12 device with zero Vulkan bridge overhead.

#include "../../vulkan/VulkanPolicy.h"
#include <Windows.h>
#include <d3d12.h>
#include <cstdint>
#include <filesystem>

namespace xefg_wmma
{
	struct NativeD3D12WmmaProbe
	{
		uint32_t highestShaderModel = 0;
		HRESULT sm610ProbeHr = E_FAIL;
		bool sm610Supported = false;
		bool waveOpsSupported = false;
		bool wave32Supported = false;
		uint32_t waveLaneMin = 0;
		uint32_t waveLaneMax = 0;
		bool amdExtDllLoaded = false;
		bool amdExtEntryFound = false;
		bool hasAmdExtShaders = false;
		bool hasLinAlgShaders = false;
		VulkanPolicy::D3D12NativeWmmaBackend selectedBackend = VulkanPolicy::D3D12NativeWmmaBackend::None;
	};

	inline NativeD3D12WmmaProbe ProbeNativeD3D12Wmma(
		ID3D12Device* device,
		VulkanPolicy::AmdArch arch,
		const std::filesystem::path& wmmaDir,
		bool envOff,
		bool forceLinAlg) noexcept
	{
		NativeD3D12WmmaProbe out{};
		if (!device)
			return out;

		// Query highest shader model up to SM 6.10 (0x6A, requires Agility SDK 1.621+ / FsrAgilitySDKUpgrade).
		constexpr uint32_t kShaderModel610 = VulkanPolicy::kMinD3D12LinAlgShaderModel;
		constexpr uint32_t kShaderModels[] = { kShaderModel610, 0x69u, 0x68u, 0x67u, 0x66u };
		for (uint32_t candidate : kShaderModels)
		{
			D3D12_FEATURE_DATA_SHADER_MODEL sm{};
			sm.HighestShaderModel = static_cast<D3D_SHADER_MODEL>(candidate);
			const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
			if (candidate == kShaderModel610)
				out.sm610ProbeHr = hr;
			if (SUCCEEDED(hr))
			{
				out.highestShaderModel = static_cast<uint32_t>(sm.HighestShaderModel);
				break;
			}
		}
		out.sm610Supported = VulkanPolicy::SupportsD3D12LinAlgShaderModel(out.highestShaderModel);

		// Query Wave32 support via D3D12_FEATURE_D3D12_OPTIONS1.
		D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1{};
		if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1))))
		{
			out.waveOpsSupported = (opt1.WaveOps != FALSE);
			out.waveLaneMin = opt1.WaveLaneCountMin;
			out.waveLaneMax = opt1.WaveLaneCountMax;
			out.wave32Supported = out.waveOpsSupported && (opt1.WaveLaneCountMin <= 32u) && (opt1.WaveLaneCountMax >= 32u);
		}

		// Check AMD D3D12 driver extension entry point dynamically without hard-linking amdxc64.dll.
		if (HMODULE amdxc = GetModuleHandleW(L"amdxc64.dll"))
		{
			out.amdExtDllLoaded = true;
			out.amdExtEntryFound = (GetProcAddress(amdxc, "AmdExtD3DCreateInterface") != nullptr);
		}

		// Check whether compiled DXIL override directories exist on disk.
		std::error_code ec;
		if (!wmmaDir.empty())
		{
			const auto amdExtDir = wmmaDir / L"amd_ext";
			const auto linAlgDir = wmmaDir / L"linalg";
			out.hasAmdExtShaders = std::filesystem::is_directory(amdExtDir, ec) && !std::filesystem::is_empty(amdExtDir, ec);
			ec.clear();
			out.hasLinAlgShaders = std::filesystem::is_directory(linAlgDir, ec) && !std::filesystem::is_empty(linAlgDir, ec);
		}

		out.selectedBackend = VulkanPolicy::SelectD3D12NativeWmmaBackend(
			arch,
			out.amdExtEntryFound,
			out.hasAmdExtShaders,
			out.highestShaderModel,
			out.wave32Supported,
			out.hasLinAlgShaders,
			envOff,
			forceLinAlg);
		return out;
	}
} // namespace xefg_wmma
