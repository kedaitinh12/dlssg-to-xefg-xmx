#pragma once

// Runtime probe, startup self-test, and PSO pre-creation for native D3D12 hardware INT8 WMMA backends:
// 1. DirectX Shader Model 6.10 Linear Algebra / Cooperative Vectors (RDNA 4 primary, Agility SDK 1.621+, Wave64 default)
// 2. AMD D3D12 driver extension (amdxc64.dll -> AmdExtD3DCreateInterface, RDNA 4 fallback + RDNA 3)
//
// When native D3D12 WMMA shaders (programs/wmma/linalg/*.dxil, amd_ext/*.dxil, or amd_ext_rdna3/*.dxil)
// are present and the game's own D3D12 device passes feature probes, self-test, and 17/17 PSO pre-creation,
// D3D12 games can run hardware WMMA directly on the game's D3D12 device with zero Vulkan bridge overhead.

#include "../../vulkan/VulkanPolicy.h"
#include <Windows.h>
#include <d3d12.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <vector>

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

	enum class AmdExtWmmaLayout : uint8_t
	{
		None  = 0,
		Rdna4 = 1, // 8 K bytes per lane, C rows = (lane/16)*8 + r
		Rdna3 = 2, // 16 K bytes per lane, C rows = r*2 + (lane/16)
	};

	constexpr const char* AmdExtWmmaLayoutName(AmdExtWmmaLayout layout) noexcept
	{
		switch (layout)
		{
		case AmdExtWmmaLayout::Rdna4: return "rdna4";
		case AmdExtWmmaLayout::Rdna3: return "rdna3";
		default:                      return "none";
		}
	}

	struct AmdExtSelfTestResult
	{
		AmdExtWmmaLayout detectedLayout = AmdExtWmmaLayout::None;
		uint32_t rdna4Matches = 0;
		uint32_t rdna3Matches = 0;
		uint32_t bestMatches = 0;
		double elapsedMs = 0.0;
		HRESULT hr = S_OK;
		bool timedOut = false;
		bool deviceRemoved = false;
		const char* failStage = "";
	};

	// Deterministic 16x16 signed int8 test matrices matching xefg_amd_ext_selftest.hlsl.
	// All 256 reference outputs C[i][j] are pairwise distinct (256/256 unique, zero zeros) and
	// include negative inputs so signedness, transpose, and RDNA3 vs RDNA4 layouts are unambiguous.
	constexpr int32_t SelfTestA(uint32_t i, uint32_t k) noexcept
	{
		return static_cast<int32_t>((i * 23u + k * 11u + ((i * k) & 15u) * 3u) % 199u) - 99;
	}

	constexpr int32_t SelfTestB(uint32_t k, uint32_t j) noexcept
	{
		return static_cast<int32_t>((k * 29u + j * 13u + ((k ^ j) * 5u)) % 199u) - 99;
	}

	constexpr int32_t SelfTestRefCell(uint32_t row, uint32_t col) noexcept
	{
		int32_t acc = 0;
		for (uint32_t k = 0; k < 16u; ++k)
			acc += SelfTestA(row, k) * SelfTestB(k, col);
		return acc;
	}

	// Pure CPU evaluator for the 256 int32 readback values from xefg_amd_ext_selftest.hlsl.
	// Strictly requires 256/256 exact matches to accept a layout (partial matches yield None).
	struct LinAlgSelfTestResult
	{
		bool passed = false;
		uint32_t matches = 0;
		double elapsedMs = 0.0;
		HRESULT hr = S_OK;
		bool timedOut = false;
		bool deviceRemoved = false;
		const char* failStage = "";
	};

	// Pure CPU evaluator for the 256 row-major int32 readback values from xefg_linalg_selftest.hlsl.
	// Strictly requires 256/256 exact matches.
	inline void EvaluateLinAlgSelfTestOutput(const int32_t actual[256], LinAlgSelfTestResult& out) noexcept
	{
		out.matches = 0;
		for (uint32_t row = 0; row < 16u; ++row)
		{
			for (uint32_t col = 0; col < 16u; ++col)
			{
				if (actual[row * 16u + col] == SelfTestRefCell(row, col))
					++out.matches;
			}
		}
		out.passed = (out.matches == 256u);
	}

	inline void EvaluateAmdExtSelfTestOutput(const int32_t actual[256], AmdExtSelfTestResult& out) noexcept
	{
		out.rdna4Matches = 0;
		out.rdna3Matches = 0;
		for (uint32_t lane = 0; lane < 32u; ++lane)
		{
			const uint32_t col = lane & 15u;
			const uint32_t h   = lane >> 4u;
			for (uint32_t r = 0; r < 8u; ++r)
			{
				const int32_t got = actual[lane * 8u + r];
				if (got == SelfTestRefCell(h * 8u + r, col))
					++out.rdna4Matches;
				if (got == SelfTestRefCell(r * 2u + h, col))
					++out.rdna3Matches;
			}
		}
		out.bestMatches = (std::max)(out.rdna4Matches, out.rdna3Matches);
		if (out.rdna4Matches == 256u)
			out.detectedLayout = AmdExtWmmaLayout::Rdna4;
		else if (out.rdna3Matches == 256u)
			out.detectedLayout = AmdExtWmmaLayout::Rdna3;
		else
			out.detectedLayout = AmdExtWmmaLayout::None;
	}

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

	// Vendor-agnostic SM 6.10 DirectX Linear Algebra probe (Agility SDK 1.621+):
	//   - SM 6.10 (0x6A), Feature 77 tier >= 0x10, Wave32/Wave64
	//   - Feature 78 multiply + 3x construct (A, B, Accumulator) for 16x16x16 and 16x32x8 (Wave32)
	//     plus 16x16x16 (Wave64), preserving emulated flags.
	//   - Unlock mode (vendorId == 0x1002 && AMD_LINALG_UNLOCK=1): records any "no" Feature 78
	//     query as Unknown rather than No so mandatory GPU self-test can verify execution.
	inline VulkanPolicy::LinAlgCaps ProbeLinAlgCaps(
		ID3D12Device* device,
		uint32_t vendorId,
		bool amdUnlockEnv,
		HRESULT* outSm610Hr = nullptr,
		bool* outWaveOps = nullptr,
		uint32_t* outWaveLaneMin = nullptr,
		uint32_t* outWaveLaneMax = nullptr) noexcept
	{
		VulkanPolicy::LinAlgCaps caps{};
		caps.vendorId = vendorId;
		caps.amdUnlockEnv = amdUnlockEnv;
		caps.unlockMode = caps.IsUnlockMode();
		caps.linalgTierHr = static_cast<int32_t>(E_FAIL);
		if (outSm610Hr) *outSm610Hr = E_FAIL;
		if (outWaveOps) *outWaveOps = false;
		if (outWaveLaneMin) *outWaveLaneMin = 0u;
		if (outWaveLaneMax) *outWaveLaneMax = 0u;
		if (!device)
			return caps;

		constexpr uint32_t kShaderModel610 = VulkanPolicy::kMinD3D12LinAlgShaderModel;
		constexpr uint32_t kShaderModels[] = { kShaderModel610, 0x69u, 0x68u, 0x67u, 0x66u };
		for (uint32_t candidate : kShaderModels)
		{
			D3D12_FEATURE_DATA_SHADER_MODEL sm{};
			sm.HighestShaderModel = static_cast<D3D_SHADER_MODEL>(candidate);
			const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm));
			if (candidate == kShaderModel610 && outSm610Hr)
				*outSm610Hr = hr;
			if (SUCCEEDED(hr))
			{
				caps.highestShaderModel = static_cast<uint32_t>(sm.HighestShaderModel);
				break;
			}
		}
		caps.sm610 = VulkanPolicy::SupportsD3D12LinAlgShaderModel(caps.highestShaderModel);

		{
			constexpr uint32_t kFeatureLinearAlgebraSupport = 77u;
			struct LocalLinearAlgebraSupport { uint32_t LinearAlgebraTier; };
			static_assert(sizeof(LocalLinearAlgebraSupport) == 4);
			LocalLinearAlgebraSupport la{};
			const HRESULT tierHr = device->CheckFeatureSupport(
				static_cast<D3D12_FEATURE>(kFeatureLinearAlgebraSupport), &la, sizeof(la));
			caps.linalgTierHr = static_cast<int32_t>(tierHr);
			if (SUCCEEDED(tierHr))
				caps.linalgTier = la.LinearAlgebraTier;
		}

		D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1{};
		if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1))))
		{
			const bool waveOps = (opt1.WaveOps != FALSE);
			caps.wave32 = waveOps && (opt1.WaveLaneCountMin <= 32u) && (opt1.WaveLaneCountMax >= 32u);
			caps.wave64 = waveOps && (opt1.WaveLaneCountMin <= 64u) && (opt1.WaveLaneCountMax >= 64u);
			if (outWaveOps) *outWaveOps = waveOps;
			if (outWaveLaneMin) *outWaveLaneMin = opt1.WaveLaneCountMin;
			if (outWaveLaneMax) *outWaveLaneMax = opt1.WaveLaneCountMax;
		}

		{
			constexpr uint32_t kFeatureLinearAlgebraMatrixOpSupport = 78u;
			constexpr uint32_t kOpMatrixConstruction = 0u;
			constexpr uint32_t kOpWaveMatrixMultiply = 1u;
			constexpr uint32_t kDataTypeSint8 = 18u;
			constexpr uint32_t kDataTypeSint32 = 4u;
			constexpr uint32_t kUseA = 0u;
			constexpr uint32_t kUseB = 1u;
			constexpr uint32_t kUseAccumulator = 2u;
			constexpr uint32_t kScopeWave = 1u;

			struct LocalMatrixConstructionSupport
			{
				uint32_t ComponentType;
				uint32_t Use;
				uint32_t Scope;
				uint32_t WaveSize;
				uint32_t ThreadGroupSize;
				uint32_t M;
				uint32_t N;
				BOOL Supported;
			};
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
					LocalMatrixConstructionSupport MatrixConstruction;
					LocalWaveMatrixMultiplySupport WaveMatrixMultiply;
					uint32_t UnionPad[9]; // Largest union member (THREADGROUP_MATRIX_MULTIPLY_SUPPORT) is 36 bytes
				};
			};
			static_assert(sizeof(LocalMatrixConstructionSupport) == 32);
			static_assert(sizeof(LocalWaveMatrixMultiplySupport) == 32);
			static_assert(sizeof(LocalLinearAlgebraMatrixOperationSupport) == 40);

			auto queryConstruct = [&](uint32_t waveSize, uint32_t type, uint32_t use, uint32_t m, uint32_t n, int32_t& outHr) noexcept -> VulkanPolicy::LinAlgSupportState {
				LocalLinearAlgebraMatrixOperationSupport op{};
				op.OperationType = kOpMatrixConstruction;
				op.MatrixConstruction.ComponentType = type;
				op.MatrixConstruction.Use = use;
				op.MatrixConstruction.Scope = kScopeWave;
				op.MatrixConstruction.WaveSize = waveSize;
				op.MatrixConstruction.ThreadGroupSize = 0u;
				op.MatrixConstruction.M = m;
				op.MatrixConstruction.N = n;
				op.MatrixConstruction.Supported = FALSE;
				const HRESULT hr = device->CheckFeatureSupport(
					static_cast<D3D12_FEATURE>(kFeatureLinearAlgebraMatrixOpSupport), &op, sizeof(op));
				outHr = static_cast<int32_t>(hr);
				const bool ok = SUCCEEDED(hr) && (op.MatrixConstruction.Supported != FALSE);
				return VulkanPolicy::ResolveLinAlgQueryState(ok, caps.unlockMode);
			};

			auto queryShape = [&](uint32_t waveSize, uint32_t m, uint32_t k, uint32_t n) noexcept -> VulkanPolicy::LinAlgShapeCaps {
				VulkanPolicy::LinAlgShapeCaps shape{};
				shape.m = m;
				shape.k = k;
				shape.n = n;
				shape.waveSize = waveSize;

				LocalLinearAlgebraMatrixOperationSupport op{};
				op.OperationType = kOpWaveMatrixMultiply;
				op.WaveMatrixMultiply.WaveSize = waveSize;
				op.WaveMatrixMultiply.MatrixAComponentType = kDataTypeSint8;
				op.WaveMatrixMultiply.MatrixBComponentType = kDataTypeSint8;
				op.WaveMatrixMultiply.AccumulatorComponentType = kDataTypeSint32;
				op.WaveMatrixMultiply.M = m;
				op.WaveMatrixMultiply.K = k;
				op.WaveMatrixMultiply.N = n;
				const HRESULT mulHr = device->CheckFeatureSupport(
					static_cast<D3D12_FEATURE>(kFeatureLinearAlgebraMatrixOpSupport), &op, sizeof(op));
				shape.multiplyHr = static_cast<int32_t>(mulHr);
				shape.multiplyFlags = SUCCEEDED(mulHr) ? op.WaveMatrixMultiply.SupportFlags : 0u;
				const bool mulOk = SUCCEEDED(mulHr) && ((shape.multiplyFlags & VulkanPolicy::kLinearAlgebraOpSupported) != 0u);
				shape.emulated = mulOk && VulkanPolicy::IsLinAlgOpEmulatedFlags(shape.multiplyFlags);
				shape.multiply = VulkanPolicy::ResolveLinAlgQueryState(mulOk, caps.unlockMode);

				shape.constructA = queryConstruct(waveSize, kDataTypeSint8, kUseA, m, k, shape.constructAHr);
				shape.constructB = queryConstruct(waveSize, kDataTypeSint8, kUseB, k, n, shape.constructBHr);
				shape.constructAcc = queryConstruct(waveSize, kDataTypeSint32, kUseAccumulator, m, n, shape.constructAccHr);
				return shape;
			};

			caps.shape16x16x16 = queryShape(32u, 16u, 16u, 16u);
			caps.shape16x32x8 = queryShape(32u, 16u, 32u, 8u);
			caps.shape16x16x16W64 = queryShape(64u, 16u, 16u, 16u);
		}

		return caps;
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
		uint32_t waveMmaS8W64Flags = 0;
		HRESULT waveMmaS8W64Hr = E_FAIL;
		bool waveMmaS8W64Native = false;
		bool waveOpsSupported = false;
		bool wave32Supported = false;
		bool wave64Supported = false;
		uint32_t waveLaneMin = 0;
		uint32_t waveLaneMax = 0;
		bool amdExtDllLoaded = false;
		bool amdExtEntryFound = false;
		bool amdExtWaveMatrixSupported = false;
		HRESULT amdExtProbeHr = E_NOINTERFACE;
		bool hasAmdExtShaders = false;
		bool hasAmdExtRdna3Shaders = false;
		bool hasLinAlgShaders = false;
		VulkanPolicy::LinAlgCaps linAlgCaps{};
		VulkanPolicy::D3D12NativeWmmaCandidates candidateBackends{};
		VulkanPolicy::D3D12NativeWmmaBackend selectedBackend = VulkanPolicy::D3D12NativeWmmaBackend::None;
	};

	inline NativeD3D12WmmaProbe ProbeNativeD3D12Wmma(
		ID3D12Device* device,
		VulkanPolicy::AmdArch arch,
		const std::filesystem::path& wmmaDir,
		bool envOff,
		bool forceLinAlg,
		bool preferAmdExt = false,
		bool nativeOptIn = false,
		bool amdLinAlgUnlock = false) noexcept
	{
		NativeD3D12WmmaProbe out{};
		if (!device)
			return out;

		out.linAlgCaps = ProbeLinAlgCaps(
			device, 0x1002u, amdLinAlgUnlock,
			&out.sm610ProbeHr, &out.waveOpsSupported, &out.waveLaneMin, &out.waveLaneMax);
		out.highestShaderModel = out.linAlgCaps.highestShaderModel;
		out.sm610Supported = out.linAlgCaps.sm610;
		out.linalgTier = out.linAlgCaps.linalgTier;
		out.linalgTierHr = static_cast<HRESULT>(out.linAlgCaps.linalgTierHr);
		out.wave32Supported = out.linAlgCaps.wave32;
		out.wave64Supported = out.linAlgCaps.wave64;
		out.waveMmaS8Flags = out.linAlgCaps.shape16x16x16.multiplyFlags;
		out.waveMmaS8Hr = static_cast<HRESULT>(out.linAlgCaps.shape16x16x16.multiplyHr);
		out.waveMmaS8Native =
			(out.linalgTier >= VulkanPolicy::kLinearAlgebraTier10) &&
			out.linAlgCaps.shape16x16x16.NativeConfirmed();
		out.waveMmaS8W64Flags = out.linAlgCaps.shape16x16x16W64.multiplyFlags;
		out.waveMmaS8W64Hr = static_cast<HRESULT>(out.linAlgCaps.shape16x16x16W64.multiplyHr);
		out.waveMmaS8W64Native =
			(out.linalgTier >= VulkanPolicy::kLinearAlgebraTier10) &&
			out.linAlgCaps.shape16x16x16W64.NativeConfirmed();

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
			const auto amdExtRdna3Dir = wmmaDir / L"amd_ext_rdna3";
			const auto linAlgDir = wmmaDir / L"linalg";
			out.hasAmdExtShaders = std::filesystem::is_directory(amdExtDir, ec) && !std::filesystem::is_empty(amdExtDir, ec);
			ec.clear();
			out.hasAmdExtRdna3Shaders = std::filesystem::is_directory(amdExtRdna3Dir, ec) && !std::filesystem::is_empty(amdExtRdna3Dir, ec);
			ec.clear();
			out.hasLinAlgShaders = std::filesystem::is_directory(linAlgDir, ec) && !std::filesystem::is_empty(linAlgDir, ec);
		}

		// The shipped linalg\*.dxil layers and xefg_linalg_selftest.dxil are built with one wave size (CI: Wave64), so
		// unlock mode gates on the Wave64 16x16x16 shape those shaders use; the mandatory self-test (same wave size)
		// then verifies it on the GPU.
		const bool unlockWave64Capable =
			out.linAlgCaps.IsUnlockMode() &&
			out.linAlgCaps.HasBasePrerequisites() &&
			out.wave64Supported &&
			out.linAlgCaps.shape16x16x16W64.Usable();
		const bool linAlgWaveSupported = out.wave64Supported;
		const bool linAlgMatrixCapable = out.waveMmaS8W64Native || unlockWave64Capable;

		const bool hasAmdExtForArch =
			(arch == VulkanPolicy::AmdArch::Rdna3) ? out.hasAmdExtRdna3Shaders : out.hasAmdExtShaders;
		out.candidateBackends = VulkanPolicy::OrderD3D12NativeWmmaBackends(
			arch,
			out.amdExtWaveMatrixSupported,
			hasAmdExtForArch,
			out.highestShaderModel,
			linAlgWaveSupported,
			out.hasLinAlgShaders,
			envOff,
			forceLinAlg,
			linAlgMatrixCapable,
			preferAmdExt,
			nativeOptIn,
			out.linAlgCaps.IsUnlockMode());
		out.selectedBackend = (out.candidateBackends.count > 0)
			? out.candidateBackends.order[0]
			: VulkanPolicy::D3D12NativeWmmaBackend::None;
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

#if defined(_WIN32)
	// Executes a single-wave 16x16x16 INT8->INT32 WMMA GPU self-test (xefg_amd_ext_selftest.dxil)
	// and verifies all 256 int32 outputs against the RDNA4 and RDNA3 register layouts.
	//
	// PRECONDITION: EnableAmdShaderIntrinsics() MUST have already succeeded on `device` before
	// calling this function, otherwise amdxc64.dll will not lower the magic atomics during PSO creation.
	inline AmdExtSelfTestResult RunAmdExtWmmaSelfTest(
		ID3D12Device* device,
		const uint8_t* shaderBlob,
		size_t shaderBytes,
		uint32_t timeoutMs = 2000u) noexcept
	{
		AmdExtSelfTestResult res{};
		LARGE_INTEGER qpcFreq{}, qpcStart{}, qpcEnd{};
		QueryPerformanceFrequency(&qpcFreq);
		QueryPerformanceCounter(&qpcStart);
		auto finishTimer = [&]() noexcept {
			QueryPerformanceCounter(&qpcEnd);
			if (qpcFreq.QuadPart > 0)
				res.elapsedMs = 1000.0 * static_cast<double>(qpcEnd.QuadPart - qpcStart.QuadPart) / static_cast<double>(qpcFreq.QuadPart);
		};

		if (!device || !shaderBlob || shaderBytes < 32)
		{
			res.hr = E_INVALIDARG;
			res.failStage = "invalid_args";
			finishTimer();
			return res;
		}

		const HRESULT preRemoved = device->GetDeviceRemovedReason();
		if (FAILED(preRemoved))
		{
			res.hr = preRemoved;
			res.deviceRemoved = true;
			res.failStage = "device_removed_pre";
			finishTimer();
			return res;
		}

		ID3D12RootSignature* rs = nullptr;
		ID3D12PipelineState* pso = nullptr;
		ID3D12CommandQueue* queue = nullptr;
		ID3D12CommandAllocator* alloc = nullptr;
		ID3D12GraphicsCommandList* list = nullptr;
		ID3D12Resource* uavBuf = nullptr;
		ID3D12Resource* readbackBuf = nullptr;
		ID3D12Fence* fence = nullptr;
		HANDLE fenceEvent = nullptr;

		// Set when the GPU may still be running the dispatch (wait timed out or failed): the objects it uses are
		// then leaked on purpose, since releasing a queue, buffer or event with work in flight is worse than a
		// one-off leak of a few KB at startup.
		bool inFlight = false;
		auto cleanup = [&]() noexcept {
			if (inFlight)
			{
				finishTimer();
				return;
			}
			if (fenceEvent) CloseHandle(fenceEvent);
			if (fence) fence->Release();
			if (readbackBuf) readbackBuf->Release();
			if (uavBuf) uavBuf->Release();
			if (list) list->Release();
			if (alloc) alloc->Release();
			if (queue) queue->Release();
			if (pso) pso->Release();
			if (rs) rs->Release();
			finishTimer();
		};

		res.hr = device->CreateRootSignature(0, shaderBlob, shaderBytes, IID_PPV_ARGS(&rs));
		if (FAILED(res.hr) || !rs)
		{
			res.failStage = "create_root_signature";
			cleanup();
			return res;
		}

		D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
		psoDesc.pRootSignature = rs;
		psoDesc.CS.pShaderBytecode = shaderBlob;
		psoDesc.CS.BytecodeLength = shaderBytes;
		res.hr = device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&pso));
		if (FAILED(res.hr) || !pso)
		{
			res.failStage = "create_pso";
			cleanup();
			return res;
		}

		D3D12_COMMAND_LIST_TYPE listType = D3D12_COMMAND_LIST_TYPE_COMPUTE;
		D3D12_COMMAND_QUEUE_DESC qDesc{};
		qDesc.Type = listType;
		res.hr = device->CreateCommandQueue(&qDesc, IID_PPV_ARGS(&queue));
		if (FAILED(res.hr) || !queue)
		{
			listType = D3D12_COMMAND_LIST_TYPE_DIRECT;
			qDesc.Type = listType;
			res.hr = device->CreateCommandQueue(&qDesc, IID_PPV_ARGS(&queue));
		}
		if (FAILED(res.hr) || !queue)
		{
			res.failStage = "create_queue";
			cleanup();
			return res;
		}

		res.hr = device->CreateCommandAllocator(listType, IID_PPV_ARGS(&alloc));
		if (FAILED(res.hr) || !alloc)
		{
			res.failStage = "create_allocator";
			cleanup();
			return res;
		}

		res.hr = device->CreateCommandList(0, listType, alloc, pso, IID_PPV_ARGS(&list));
		if (FAILED(res.hr) || !list)
		{
			res.failStage = "create_list";
			cleanup();
			return res;
		}

		// 1024 bytes for 256 int32 outputs + 256 bytes tail for dummy AMD magic root UAV binding.
		constexpr uint64_t kOutBytes = 256u * sizeof(int32_t);
		constexpr uint64_t kUavBytes = kOutBytes + 256u;

		D3D12_HEAP_PROPERTIES defaultHeap{};
		defaultHeap.Type = D3D12_HEAP_TYPE_DEFAULT;
		D3D12_RESOURCE_DESC bufDesc{};
		bufDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		bufDesc.Width = kUavBytes;
		bufDesc.Height = 1;
		bufDesc.DepthOrArraySize = 1;
		bufDesc.MipLevels = 1;
		bufDesc.Format = DXGI_FORMAT_UNKNOWN;
		bufDesc.SampleDesc.Count = 1;
		bufDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		bufDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

		res.hr = device->CreateCommittedResource(
			&defaultHeap, D3D12_HEAP_FLAG_NONE, &bufDesc,
			D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&uavBuf));
		if (FAILED(res.hr) || !uavBuf)
		{
			res.failStage = "create_uav_buf";
			cleanup();
			return res;
		}

		D3D12_HEAP_PROPERTIES readbackHeap{};
		readbackHeap.Type = D3D12_HEAP_TYPE_READBACK;
		bufDesc.Width = kOutBytes;
		bufDesc.Flags = D3D12_RESOURCE_FLAG_NONE;
		res.hr = device->CreateCommittedResource(
			&readbackHeap, D3D12_HEAP_FLAG_NONE, &bufDesc,
			D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readbackBuf));
		if (FAILED(res.hr) || !readbackBuf)
		{
			res.failStage = "create_readback_buf";
			cleanup();
			return res;
		}

		res.hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
		if (FAILED(res.hr) || !fence)
		{
			res.failStage = "create_fence";
			cleanup();
			return res;
		}

		fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		if (!fenceEvent)
		{
			res.hr = HRESULT_FROM_WIN32(GetLastError());
			res.failStage = "create_event";
			cleanup();
			return res;
		}

		const D3D12_GPU_VIRTUAL_ADDRESS uavVa = uavBuf->GetGPUVirtualAddress();
		list->SetComputeRootSignature(rs);
		list->SetComputeRootUnorderedAccessView(0, uavVa);
		list->SetComputeRootUnorderedAccessView(1, uavVa + kOutBytes);
		list->Dispatch(1, 1, 1);

		D3D12_RESOURCE_BARRIER barriers[2]{};
		barriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		barriers[0].UAV.pResource = uavBuf;
		barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		barriers[1].Transition.pResource = uavBuf;
		barriers[1].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
		barriers[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
		barriers[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
		list->ResourceBarrier(2, barriers);
		list->CopyBufferRegion(readbackBuf, 0, uavBuf, 0, kOutBytes);

		res.hr = list->Close();
		if (FAILED(res.hr))
		{
			res.failStage = "close_list";
			cleanup();
			return res;
		}

		ID3D12CommandList* cmdLists[] = { list };
		queue->ExecuteCommandLists(1, cmdLists);
		res.hr = queue->Signal(fence, 1);
		if (FAILED(res.hr))
		{
			res.failStage = "signal_fence";
			cleanup();
			return res;
		}

		if (fence->GetCompletedValue() < 1)
		{
			res.hr = fence->SetEventOnCompletion(1, fenceEvent);
			if (FAILED(res.hr))
			{
				res.failStage = "set_event";
				cleanup();
				return res;
			}
			const DWORD waitRes = WaitForSingleObject(fenceEvent, timeoutMs);
			if (waitRes == WAIT_TIMEOUT)
			{
				res.timedOut = true;
				res.hr = HRESULT_FROM_WIN32(ERROR_TIMEOUT);
				res.failStage = "gpu_wait_timeout";
				inFlight = true;
				cleanup();
				return res;
			}
			if (waitRes != WAIT_OBJECT_0)
			{
				res.hr = HRESULT_FROM_WIN32(GetLastError());
				res.failStage = "gpu_wait_error";
				inFlight = true;
				cleanup();
				return res;
			}
		}

		const HRESULT postRemoved = device->GetDeviceRemovedReason();
		if (FAILED(postRemoved))
		{
			res.hr = postRemoved;
			res.deviceRemoved = true;
			res.failStage = "device_removed_post";
			cleanup();
			return res;
		}

		void* mapped = nullptr;
		const D3D12_RANGE readRange{ 0, static_cast<SIZE_T>(kOutBytes) };
		res.hr = readbackBuf->Map(0, &readRange, &mapped);
		if (FAILED(res.hr) || !mapped)
		{
			res.failStage = "map_readback";
			cleanup();
			return res;
		}

		int32_t actual[256]{};
		std::memcpy(actual, mapped, sizeof(actual));
		const D3D12_RANGE emptyWrite{ 0, 0 };
		readbackBuf->Unmap(0, &emptyWrite);

		EvaluateAmdExtSelfTestOutput(actual, res);
		cleanup();
		return res;
	}

	// Executes a single-wave 16x16x16 INT8->INT32 SM 6.10 LinAlg GPU self-test (xefg_linalg_selftest.dxil)
	// and verifies all 256 row-major int32 outputs against SelfTestRefCell.
	inline LinAlgSelfTestResult RunLinAlgWmmaSelfTest(
		ID3D12Device* device,
		const uint8_t* shaderBlob,
		size_t shaderBytes,
		uint32_t timeoutMs = 2000u) noexcept
	{
		LinAlgSelfTestResult res{};
		LARGE_INTEGER qpcFreq{}, qpcStart{}, qpcEnd{};
		QueryPerformanceFrequency(&qpcFreq);
		QueryPerformanceCounter(&qpcStart);
		auto finishTimer = [&]() noexcept {
			QueryPerformanceCounter(&qpcEnd);
			if (qpcFreq.QuadPart > 0)
				res.elapsedMs = 1000.0 * static_cast<double>(qpcEnd.QuadPart - qpcStart.QuadPart) / static_cast<double>(qpcFreq.QuadPart);
		};

		if (!device || !shaderBlob || shaderBytes < 32)
		{
			res.hr = E_INVALIDARG;
			res.failStage = "invalid_args";
			finishTimer();
			return res;
		}

		const HRESULT preRemoved = device->GetDeviceRemovedReason();
		if (FAILED(preRemoved))
		{
			res.hr = preRemoved;
			res.deviceRemoved = true;
			res.failStage = "device_removed_pre";
			finishTimer();
			return res;
		}

		ID3D12RootSignature* rs = nullptr;
		ID3D12PipelineState* pso = nullptr;
		ID3D12CommandQueue* queue = nullptr;
		ID3D12CommandAllocator* alloc = nullptr;
		ID3D12GraphicsCommandList* list = nullptr;
		ID3D12Resource* uavBuf = nullptr;
		ID3D12Resource* readbackBuf = nullptr;
		ID3D12Fence* fence = nullptr;
		HANDLE fenceEvent = nullptr;

		bool inFlight = false;
		auto cleanup = [&]() noexcept {
			if (inFlight)
			{
				finishTimer();
				return;
			}
			if (fenceEvent) CloseHandle(fenceEvent);
			if (fence) fence->Release();
			if (readbackBuf) readbackBuf->Release();
			if (uavBuf) uavBuf->Release();
			if (list) list->Release();
			if (alloc) alloc->Release();
			if (queue) queue->Release();
			if (pso) pso->Release();
			if (rs) rs->Release();
			finishTimer();
		};

		res.hr = device->CreateRootSignature(0, shaderBlob, shaderBytes, IID_PPV_ARGS(&rs));
		if (FAILED(res.hr) || !rs)
		{
			res.failStage = "create_root_signature";
			cleanup();
			return res;
		}

		D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
		psoDesc.pRootSignature = rs;
		psoDesc.CS.pShaderBytecode = shaderBlob;
		psoDesc.CS.BytecodeLength = shaderBytes;
		res.hr = device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&pso));
		if (FAILED(res.hr) || !pso)
		{
			res.failStage = "create_pso";
			cleanup();
			return res;
		}

		D3D12_COMMAND_LIST_TYPE listType = D3D12_COMMAND_LIST_TYPE_COMPUTE;
		D3D12_COMMAND_QUEUE_DESC qDesc{};
		qDesc.Type = listType;
		res.hr = device->CreateCommandQueue(&qDesc, IID_PPV_ARGS(&queue));
		if (FAILED(res.hr) || !queue)
		{
			listType = D3D12_COMMAND_LIST_TYPE_DIRECT;
			qDesc.Type = listType;
			res.hr = device->CreateCommandQueue(&qDesc, IID_PPV_ARGS(&queue));
		}
		if (FAILED(res.hr) || !queue)
		{
			res.failStage = "create_queue";
			cleanup();
			return res;
		}

		res.hr = device->CreateCommandAllocator(listType, IID_PPV_ARGS(&alloc));
		if (FAILED(res.hr) || !alloc)
		{
			res.failStage = "create_allocator";
			cleanup();
			return res;
		}

		res.hr = device->CreateCommandList(0, listType, alloc, pso, IID_PPV_ARGS(&list));
		if (FAILED(res.hr) || !list)
		{
			res.failStage = "create_list";
			cleanup();
			return res;
		}

		constexpr uint64_t kOutBytes = 256u * sizeof(int32_t);
		D3D12_HEAP_PROPERTIES defaultHeap{};
		defaultHeap.Type = D3D12_HEAP_TYPE_DEFAULT;
		D3D12_RESOURCE_DESC bufDesc{};
		bufDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		bufDesc.Width = kOutBytes;
		bufDesc.Height = 1;
		bufDesc.DepthOrArraySize = 1;
		bufDesc.MipLevels = 1;
		bufDesc.Format = DXGI_FORMAT_UNKNOWN;
		bufDesc.SampleDesc.Count = 1;
		bufDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		bufDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

		res.hr = device->CreateCommittedResource(
			&defaultHeap, D3D12_HEAP_FLAG_NONE, &bufDesc,
			D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&uavBuf));
		if (FAILED(res.hr) || !uavBuf)
		{
			res.failStage = "create_uav_buf";
			cleanup();
			return res;
		}

		D3D12_HEAP_PROPERTIES readbackHeap{};
		readbackHeap.Type = D3D12_HEAP_TYPE_READBACK;
		bufDesc.Flags = D3D12_RESOURCE_FLAG_NONE;
		res.hr = device->CreateCommittedResource(
			&readbackHeap, D3D12_HEAP_FLAG_NONE, &bufDesc,
			D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readbackBuf));
		if (FAILED(res.hr) || !readbackBuf)
		{
			res.failStage = "create_readback_buf";
			cleanup();
			return res;
		}

		res.hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
		if (FAILED(res.hr) || !fence)
		{
			res.failStage = "create_fence";
			cleanup();
			return res;
		}

		fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		if (!fenceEvent)
		{
			res.hr = HRESULT_FROM_WIN32(GetLastError());
			res.failStage = "create_event";
			cleanup();
			return res;
		}

		list->SetComputeRootSignature(rs);
		list->SetComputeRootUnorderedAccessView(0, uavBuf->GetGPUVirtualAddress());
		list->Dispatch(1, 1, 1);

		D3D12_RESOURCE_BARRIER barriers[2]{};
		barriers[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		barriers[0].UAV.pResource = uavBuf;
		barriers[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		barriers[1].Transition.pResource = uavBuf;
		barriers[1].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
		barriers[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
		barriers[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
		list->ResourceBarrier(2, barriers);
		list->CopyBufferRegion(readbackBuf, 0, uavBuf, 0, kOutBytes);

		res.hr = list->Close();
		if (FAILED(res.hr))
		{
			res.failStage = "close_list";
			cleanup();
			return res;
		}

		ID3D12CommandList* cmdLists[] = { list };
		queue->ExecuteCommandLists(1, cmdLists);
		res.hr = queue->Signal(fence, 1);
		if (FAILED(res.hr))
		{
			res.failStage = "signal_fence";
			cleanup();
			return res;
		}

		if (fence->GetCompletedValue() < 1)
		{
			res.hr = fence->SetEventOnCompletion(1, fenceEvent);
			if (FAILED(res.hr))
			{
				res.failStage = "set_event";
				cleanup();
				return res;
			}
			const DWORD waitRes = WaitForSingleObject(fenceEvent, timeoutMs);
			if (waitRes == WAIT_TIMEOUT)
			{
				res.timedOut = true;
				res.hr = HRESULT_FROM_WIN32(ERROR_TIMEOUT);
				res.failStage = "gpu_wait_timeout";
				inFlight = true;
				cleanup();
				return res;
			}
			if (waitRes != WAIT_OBJECT_0)
			{
				res.hr = HRESULT_FROM_WIN32(GetLastError());
				res.failStage = "gpu_wait_error";
				inFlight = true;
				cleanup();
				return res;
			}
		}

		const HRESULT postRemoved = device->GetDeviceRemovedReason();
		if (FAILED(postRemoved))
		{
			res.hr = postRemoved;
			res.deviceRemoved = true;
			res.failStage = "device_removed_post";
			cleanup();
			return res;
		}

		void* mapped = nullptr;
		const D3D12_RANGE readRange{ 0, static_cast<SIZE_T>(kOutBytes) };
		res.hr = readbackBuf->Map(0, &readRange, &mapped);
		if (FAILED(res.hr) || !mapped)
		{
			res.failStage = "map_readback";
			cleanup();
			return res;
		}

		int32_t actual[256]{};
		std::memcpy(actual, mapped, sizeof(actual));
		const D3D12_RANGE emptyWrite{ 0, 0 };
		readbackBuf->Unmap(0, &emptyWrite);

		EvaluateLinAlgSelfTestOutput(actual, res);
		cleanup();
		return res;
	}

	struct NativePsoPrecreateResult
	{
		bool allSucceeded = false;
		uint32_t createdCount = 0;
		uint32_t failedLayer = 0; // 1-based layer index on failure
		HRESULT hr = S_OK;
		bool deviceRemoved = false;
		const char* failStage = "";
		double elapsedMs = 0.0;
	};

	// Pre-creates and validates RootSignature + Compute PSO for every loaded layer blob in Install()
	// so any driver compilation or shader-model failure rejects the entire backend cleanly and cascades
	// to the next backend (w64 -> amd_ext -> Vulkan bridge) rather than mixing backends mid-frame.
	template <size_t N>
	inline NativePsoPrecreateResult PrecreateNativeWmmaPsos(
		ID3D12Device* device,
		const std::array<std::vector<uint8_t>, N>& blobs) noexcept
	{
		NativePsoPrecreateResult res{};
		LARGE_INTEGER qpcFreq{}, qpcStart{}, qpcEnd{};
		QueryPerformanceFrequency(&qpcFreq);
		QueryPerformanceCounter(&qpcStart);
		auto finishTimer = [&]() noexcept {
			QueryPerformanceCounter(&qpcEnd);
			if (qpcFreq.QuadPart > 0)
				res.elapsedMs = 1000.0 * static_cast<double>(qpcEnd.QuadPart - qpcStart.QuadPart) / static_cast<double>(qpcFreq.QuadPart);
		};

		if (!device)
		{
			res.hr = E_INVALIDARG;
			res.failStage = "no_device";
			finishTimer();
			return res;
		}

		const HRESULT preRemoved = device->GetDeviceRemovedReason();
		if (FAILED(preRemoved))
		{
			res.hr = preRemoved;
			res.deviceRemoved = true;
			res.failStage = "device_removed_pre";
			finishTimer();
			return res;
		}

		for (size_t i = 0; i < N; ++i)
		{
			const auto& blob = blobs[i];
			if (blob.size() < 32)
			{
				res.failedLayer = static_cast<uint32_t>(i + 1);
				res.hr = E_INVALIDARG;
				res.failStage = "empty_blob";
				finishTimer();
				return res;
			}

			ID3D12RootSignature* rs = nullptr;
			HRESULT hr = device->CreateRootSignature(0, blob.data(), blob.size(), IID_PPV_ARGS(&rs));
			if (FAILED(hr) || !rs)
			{
				res.failedLayer = static_cast<uint32_t>(i + 1);
				res.hr = hr;
				res.failStage = "create_root_signature";
				const HRESULT rem = device->GetDeviceRemovedReason();
				if (FAILED(rem)) { res.deviceRemoved = true; res.hr = rem; }
				finishTimer();
				return res;
			}

			D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{};
			psoDesc.pRootSignature = rs;
			psoDesc.CS.pShaderBytecode = blob.data();
			psoDesc.CS.BytecodeLength = blob.size();
			ID3D12PipelineState* pso = nullptr;
			hr = device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&pso));
			if (pso) pso->Release();
			rs->Release();
			if (FAILED(hr) || !pso)
			{
				res.failedLayer = static_cast<uint32_t>(i + 1);
				res.hr = hr;
				res.failStage = "create_pso";
				const HRESULT rem = device->GetDeviceRemovedReason();
				if (FAILED(rem)) { res.deviceRemoved = true; res.hr = rem; }
				finishTimer();
				return res;
			}
			++res.createdCount;
		}

		res.allSucceeded = (res.createdCount == static_cast<uint32_t>(N));
		finishTimer();
		return res;
	}
#endif
} // namespace xefg_wmma
