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
		// Agility SDK 1.621 Retail LinAlg feature 77 & 78 probes (E_INVALIDARG on older runtimes is normal)
		uint32_t linalgTier = 0;
		HRESULT linalgTierHr = E_FAIL;
		uint32_t waveMmaS8Flags = 0;
		HRESULT waveMmaS8Hr = E_FAIL;
		bool waveMmaS8Native = false;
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

		// Query Agility SDK 1.621 Retail D3D12_FEATURE_LINEAR_ALGEBRA_SUPPORT (77, 4-byte struct; TIER_1_0 = 0x10)
		{
			constexpr uint32_t kFeatureLinearAlgebraSupport = 77u;
			struct LocalLinearAlgebraSupport { uint32_t LinearAlgebraTier; };
			static_assert(sizeof(LocalLinearAlgebraSupport) == 4);
			LocalLinearAlgebraSupport la{};
			out.linalgTierHr = device->CheckFeatureSupport(
				static_cast<D3D12_FEATURE>(kFeatureLinearAlgebraSupport), &la, sizeof(la));
			if (SUCCEEDED(out.linalgTierHr))
				out.linalgTier = la.LinearAlgebraTier;
		}

		// Query Agility SDK 1.621 Retail D3D12_FEATURE_LINEAR_ALGEBRA_MATRIX_OPERATION_SUPPORT (78, 40 bytes)
		// for Wave Matrix Multiply: WaveSize=32, SINT8 (18) x SINT8 (18) -> SINT32 (4), 16x16x16.
		{
			constexpr uint32_t kFeatureLinearAlgebraMatrixOpSupport = 78u;
			constexpr uint32_t kOpWaveMatrixMultiply = 1u;
			constexpr uint32_t kDataTypeSint8 = 18u;
			constexpr uint32_t kDataTypeSint32 = 4u;
			struct LocalWaveMatrixMultiplySupport
			{
				uint32_t WaveSize;
				uint32_t MatrixAComponentType;
				uint32_t MatrixBComponentType;
				uint32_t AccumulatorComponentType;
				uint32_t M;
				uint32_t K;
				uint32_t N;
				uint32_t SupportFlags;
			};
			struct LocalLinearAlgebraMatrixOperationSupport
			{
				uint32_t OperationType;
				union
				{
					LocalWaveMatrixMultiplySupport WaveMatrixMultiply;
					uint32_t UnionPad[9]; // Largest union member (THREADGROUP_MATRIX_MULTIPLY_SUPPORT) is 36 bytes
				};
			};
			static_assert(sizeof(LocalWaveMatrixMultiplySupport) == 32);
			static_assert(sizeof(LocalLinearAlgebraMatrixOperationSupport) == 40);

			LocalLinearAlgebraMatrixOperationSupport op{};
			op.OperationType = kOpWaveMatrixMultiply;
			op.WaveMatrixMultiply.WaveSize = 32u;
			op.WaveMatrixMultiply.MatrixAComponentType = kDataTypeSint8;
			op.WaveMatrixMultiply.MatrixBComponentType = kDataTypeSint8;
			op.WaveMatrixMultiply.AccumulatorComponentType = kDataTypeSint32;
			op.WaveMatrixMultiply.M = 16u;
			op.WaveMatrixMultiply.K = 16u;
			op.WaveMatrixMultiply.N = 16u;
			out.waveMmaS8Hr = device->CheckFeatureSupport(
				static_cast<D3D12_FEATURE>(kFeatureLinearAlgebraMatrixOpSupport), &op, sizeof(op));
			if (SUCCEEDED(out.waveMmaS8Hr))
			{
				out.waveMmaS8Flags = op.WaveMatrixMultiply.SupportFlags;
				out.waveMmaS8Native =
					SUCCEEDED(out.linalgTierHr) &&
					(out.linalgTier >= VulkanPolicy::kLinearAlgebraTier10) &&
					VulkanPolicy::IsNativeLinAlgWaveMmaFlags(out.waveMmaS8Flags);
			}
		}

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
			forceLinAlg,
			out.waveMmaS8Native);
		return out;
	}

	// Minimal dynamic COM wrapper for AMD's D3D12 Shader Intrinsics extension (amdxc64.dll -> AmdExtD3DCreateInterface).
	// Verified against AMD AGS / Amdxc64_Hooks.h:
	//   IAmdExtD3DFactory:          {014937EC-9288-446F-A9AC-D75A8E3A984F}
	//   IAmdExtD3DShaderIntrinsics: {BA019D53-CCAB-4CBD-B56A-7230ED4330AD}
	//   Vtable order: QueryInterface, AddRef, Release, GetInfo, CheckSupport, Enable
	struct IAmdExtD3DFactoryLocal : IUnknown
	{
		virtual HRESULT STDMETHODCALLTYPE CreateInterface(IUnknown* pOuter, REFIID riid, void** ppvObject) = 0;
	};
	struct IAmdExtD3DShaderIntrinsicsLocal : IUnknown
	{
		virtual HRESULT STDMETHODCALLTYPE GetInfo(void* shaderIntrinsicsInfo) = 0;
		virtual HRESULT STDMETHODCALLTYPE CheckSupport(uint32_t op) = 0;
		virtual HRESULT STDMETHODCALLTYPE Enable() = 0;
	};

	// Enables AMD D3D12 Shader Intrinsics and returns the live interface in `outKeepAlive` (caller retains
	// it for the device's lifetime so driver extension state stays active across CreateComputePipelineState).
	inline bool EnableAmdShaderIntrinsics(ID3D12Device* device, IUnknown** outKeepAlive, HRESULT& outHr) noexcept
	{
		if (outKeepAlive)
			*outKeepAlive = nullptr;
		outHr = E_NOINTERFACE;
		if (!device)
			return false;
		HMODULE amdxc = GetModuleHandleW(L"amdxc64.dll");
		if (!amdxc)
			return false;
		using CreateInterfaceFn = HRESULT(STDMETHODCALLTYPE*)(IUnknown*, REFIID, void**);
		const auto createFn = reinterpret_cast<CreateInterfaceFn>(GetProcAddress(amdxc, "AmdExtD3DCreateInterface"));
		if (!createFn)
			return false;
		static constexpr GUID kIidFactory = { 0x014937ecu, 0x9288u, 0x446fu, { 0xa9, 0xac, 0xd7, 0x5a, 0x8e, 0x3a, 0x98, 0x4f } };
		static constexpr GUID kIidShaderIntrinsics = { 0xba019d53u, 0xccabu, 0x4cbdu, { 0xb5, 0x6a, 0x72, 0x30, 0xed, 0x43, 0x30, 0xad } };
		IAmdExtD3DFactoryLocal* factory = nullptr;
		outHr = createFn(device, kIidFactory, reinterpret_cast<void**>(&factory));
		if (FAILED(outHr) || !factory)
			return false;
		IAmdExtD3DShaderIntrinsicsLocal* intrinsics = nullptr;
		outHr = factory->CreateInterface(device, kIidShaderIntrinsics, reinterpret_cast<void**>(&intrinsics));
		factory->Release();
		if (FAILED(outHr) || !intrinsics)
			return false;
		outHr = intrinsics->Enable();
		if (FAILED(outHr))
		{
			intrinsics->Release();
			return false;
		}
		if (outKeepAlive)
			*outKeepAlive = intrinsics;
		else
			intrinsics->Release();
		return true;
	}
} // namespace xefg_wmma
