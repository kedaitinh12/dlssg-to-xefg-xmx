#pragma once

// Runtime probe for native D3D12 hardware INT8 wave-matrix (WMMA) backends:
// 1. AMD D3D12 driver extension (amdxc64.dll -> AmdExtD3DCreateInterface, RDNA 4+)
// 2. DirectX Shader Model 6.10 Linear Algebra / Cooperative Vectors (Agility SDK 1.621+, Wave32)
//
// When native D3D12 WMMA shaders (programs/wmma/amd_ext/*.dxil|.dxbc or programs/wmma/linalg/*.dxil|.dxbc)
// are present and the device supports the corresponding backend, D3D12 games can run hardware WMMA
// directly on the game's own D3D12 device with zero Vulkan bridge overhead.

#include "../../vulkan/VulkanPolicy.h"
#include <Windows.h>
#include <d3d12.h>
#include <algorithm>
#include <cstdint>
#include <filesystem>

namespace xefg_wmma
{
	// Minimal dynamic COM wrappers for AMD's D3D12 driver extension (amdxc64.dll -> AmdExtD3DCreateInterface).
	// Verified against AMD AGS / FidelityFX / WaveMatrix.cpp:
	//   IAmdExtD3DFactory:          {014937EC-9288-446F-A9AC-D75A8E3A984F}
	//   IAmdExtD3DDevice8:          {F714E11A-B54E-4E0F-ABC5-DF58B18133D1} (slot 16 = GetWaveMatrixProperties)
	//   IAmdExtD3DShaderIntrinsics: {BA019D53-CCAB-4CBD-B56A-7230ED4330AD} (GetInfo, CheckSupport, Enable)
	struct AmdExtWaveMatrixPropertiesLocal
	{
		uint64_t m, n, k;
		int32_t a, b, c, result; // 3 = SInt8, 5 = SInt32
		bool saturating;
	};

	struct IAmdExtD3DFactoryLocal : IUnknown
	{
		virtual HRESULT STDMETHODCALLTYPE CreateInterface(IUnknown* pOuter, REFIID riid, void** ppvObject) = 0;
	};

	struct IAmdExtD3DDevice8Local : IUnknown
	{
		virtual HRESULT STDMETHODCALLTYPE Unused1() = 0;
		virtual HRESULT STDMETHODCALLTYPE Unused2() = 0;
		virtual HRESULT STDMETHODCALLTYPE Unused3() = 0;
		virtual HRESULT STDMETHODCALLTYPE Unused4() = 0;
		virtual HRESULT STDMETHODCALLTYPE Unused5() = 0;
		virtual HRESULT STDMETHODCALLTYPE Unused6() = 0;
		virtual HRESULT STDMETHODCALLTYPE Unused7() = 0;
		virtual HRESULT STDMETHODCALLTYPE Unused8() = 0;
		virtual HRESULT STDMETHODCALLTYPE Unused9() = 0;
		virtual HRESULT STDMETHODCALLTYPE Unused10() = 0;
		virtual HRESULT STDMETHODCALLTYPE Unused11() = 0;
		virtual HRESULT STDMETHODCALLTYPE Unused12() = 0;
		virtual HRESULT STDMETHODCALLTYPE Unused13() = 0;
		virtual HRESULT STDMETHODCALLTYPE GetWaveMatrixProperties(uint64_t* count, AmdExtWaveMatrixPropertiesLocal* properties) = 0;
	};

	struct IAmdExtD3DShaderIntrinsicsLocal : IUnknown
	{
		virtual HRESULT STDMETHODCALLTYPE GetInfo(void* shaderIntrinsicsInfo) = 0;
		virtual HRESULT STDMETHODCALLTYPE CheckSupport(int32_t op) = 0;
		virtual HRESULT STDMETHODCALLTYPE Enable() = 0;
	};

	inline constexpr GUID kAmdExtIidFactory = { 0x014937ecu, 0x9288u, 0x446fu, { 0xa9, 0xac, 0xd7, 0x5a, 0x8e, 0x3a, 0x98, 0x4f } };
	inline constexpr GUID kAmdExtIidDevice8 = { 0xf714e11au, 0xb54eu, 0x4e0fu, { 0xab, 0xc5, 0xdf, 0x58, 0xb1, 0x81, 0x33, 0xd1 } };
	inline constexpr GUID kAmdExtIidShaderIntrinsics = { 0xba019d53u, 0xccabu, 0x4cbdu, { 0xb5, 0x6a, 0x72, 0x30, 0xed, 0x43, 0x30, 0xad } };
	inline constexpr int32_t kAmdExtIntrinsicsWaveMatrix = 0x1F;
	inline constexpr int32_t kAmdExtTypeSint8 = 3;
	inline constexpr int32_t kAmdExtTypeSint32 = 5;

	// Verifies that AMD's D3D12 driver extension reports native 16x16x16 SInt8*SInt8->SInt32 (!saturating)
	// wave matrices via IAmdExtD3DDevice8::GetWaveMatrixProperties AND supports opcode 0x1F in
	// IAmdExtD3DShaderIntrinsics::CheckSupport. Does not enable shader intrinsics yet.
	inline bool QueryAmdExtWaveMatrixSupport(
		ID3D12Device* device,
		IAmdExtD3DShaderIntrinsicsLocal** outIntrinsics,
		HRESULT& outHr) noexcept
	{
		if (outIntrinsics)
			*outIntrinsics = nullptr;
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

		IAmdExtD3DFactoryLocal* factory = nullptr;
		outHr = createFn(device, kAmdExtIidFactory, reinterpret_cast<void**>(&factory));
		if (FAILED(outHr) || !factory)
			return false;

		IAmdExtD3DDevice8Local* device8 = nullptr;
		IAmdExtD3DShaderIntrinsicsLocal* intrinsics = nullptr;
		outHr = factory->CreateInterface(device, kAmdExtIidDevice8, reinterpret_cast<void**>(&device8));
		if (SUCCEEDED(outHr) && device8)
			outHr = factory->CreateInterface(device, kAmdExtIidShaderIntrinsics, reinterpret_cast<void**>(&intrinsics));
		factory->Release();

		if (FAILED(outHr) || !device8 || !intrinsics)
		{
			if (device8) device8->Release();
			if (intrinsics) intrinsics->Release();
			return false;
		}

		AmdExtWaveMatrixPropertiesLocal props[64]{};
		uint64_t count = static_cast<uint64_t>(std::size(props));
		bool hasInt8Wmma = false;
		outHr = device8->GetWaveMatrixProperties(&count, props);
		device8->Release();
		if (SUCCEEDED(outHr))
		{
			const uint64_t limit = (std::min)(count, static_cast<uint64_t>(std::size(props)));
			for (uint64_t i = 0; i < limit; ++i)
			{
				const auto& p = props[i];
				if (p.m == 16 && p.n == 16 && p.k == 16 &&
					p.a == kAmdExtTypeSint8 && p.b == kAmdExtTypeSint8 &&
					p.c == kAmdExtTypeSint32 && p.result == kAmdExtTypeSint32 &&
					!p.saturating)
				{
					hasInt8Wmma = true;
					break;
				}
			}
		}

		if (!hasInt8Wmma)
		{
			outHr = S_FALSE;
			intrinsics->Release();
			return false;
		}

		outHr = intrinsics->CheckSupport(kAmdExtIntrinsicsWaveMatrix);
		if (outHr != S_OK)
		{
			intrinsics->Release();
			return false;
		}

		if (outIntrinsics)
			*outIntrinsics = intrinsics;
		else
			intrinsics->Release();
		return true;
	}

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
		bool amdExtWaveMatrixSupported = false;
		HRESULT amdExtProbeHr = E_NOINTERFACE;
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

		// Check AMD D3D12 driver extension entry point and verify INT8 16x16x16 WaveMatrix support.
		if (HMODULE amdxc = GetModuleHandleW(L"amdxc64.dll"))
		{
			out.amdExtDllLoaded = true;
			out.amdExtEntryFound = (GetProcAddress(amdxc, "AmdExtD3DCreateInterface") != nullptr);
			if (out.amdExtEntryFound)
				out.amdExtWaveMatrixSupported = QueryAmdExtWaveMatrixSupport(device, nullptr, out.amdExtProbeHr);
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
			out.amdExtWaveMatrixSupported,
			out.hasAmdExtShaders,
			out.highestShaderModel,
			out.wave32Supported,
			out.hasLinAlgShaders,
			envOff,
			forceLinAlg,
			out.waveMmaS8Native);
		return out;
	}

	// Verifies INT8 16x16x16 wave-matrix support via IAmdExtD3DDevice8 + CheckSupport(0x1F), then enables
	// AMD D3D12 Shader Intrinsics and returns the live interface in `outKeepAlive` (caller retains it for
	// the device's lifetime so driver extension state stays active across CreateComputePipelineState).
	inline bool EnableAmdShaderIntrinsics(ID3D12Device* device, IUnknown** outKeepAlive, HRESULT& outHr) noexcept
	{
		if (outKeepAlive)
			*outKeepAlive = nullptr;
		IAmdExtD3DShaderIntrinsicsLocal* intrinsics = nullptr;
		if (!QueryAmdExtWaveMatrixSupport(device, &intrinsics, outHr) || !intrinsics)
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
