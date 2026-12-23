// SPDX-License-Identifier: GPL-3.0-or-later
#include "OpticalD3d12.h"
#include "ProviderDescriptors.h"
#include "CrashLatchPolicy.h"
#include "Sha256.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <Windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xefg_optical_d3d12
{
namespace
{
	// PrivateData GUID attached to recognized warp, composition, splat, and other-warp PSOs.
	constexpr GUID kOpticalPsoTagGuid = {0x9d4e72a1, 0x5c38, 0x4b91, {0xa2, 0x17, 0x6f, 0x3b, 0x8e, 0x44, 0x19, 0xd1}};
	// PrivateData GUID attached to provider compute PSOs storing parsed RTS0 table layout (only when NeedsColumnSplat()).
	constexpr GUID kOpticalPsoRts0Guid = {0x4b71a8c2, 0x2f19, 0x4e63, {0x95, 0x0a, 0x3d, 0x82, 0x71, 0xc4, 0x55, 0xe8}};

	constexpr uint32_t kPsoTagWarp = 1u;
	constexpr uint32_t kPsoTagCompose = 2u;
	constexpr uint32_t kPsoTagSplatInverted = 3u;
	constexpr uint32_t kPsoTagSplatStandard = 4u;
	// Build 70 warp mismatch diagnostic tags (Spec §7.3)
	constexpr uint32_t kPsoTagOtherWarp7417 = 10u;
	constexpr uint32_t kPsoTagOtherWarp7444 = 11u;
	constexpr uint32_t kPsoTagOtherWarp7420 = 12u;
	constexpr uint32_t kPsoTagOtherWarp7430 = 13u;
	constexpr uint32_t kPsoTagOtherWarp7421 = 14u;
	constexpr uint32_t kPsoTagOtherWarp7472 = 15u;
	constexpr uint32_t kPsoTagOtherWarp7445 = 16u;
	constexpr uint32_t kPsoTagOtherWarp7440 = 17u;
	constexpr uint32_t kPsoTagOtherWarp7478 = 18u;

	constexpr SIZE_T kWarpBytecodeSize = 42068u;
	constexpr SIZE_T kComposeBytecodeSize = 6108u;
	constexpr SIZE_T kSplatInvertedBytecodeSize = 4004u;
	constexpr SIZE_T kSplatStandardBytecodeSize = 4000u;
	constexpr SIZE_T kWarp7430BytecodeSize = 38888u;
	constexpr SIZE_T kWarp7421BytecodeSize = 38704u;

	constexpr const char* kSplatInvertedSha256 = "aae5e2f67110fc0d7496517208027dd27c79d37088746958803af245cc49f1f7";
	constexpr const char* kSplatStandardSha256 = "c0481f4f9956f35774f0ae529ef1e84ed7e1eef6eb0fb2e2c64891d649de9f2e";

	// DX12 r2 §4.1: 2048 bytes per ring slot:
	//   0..131  : 11 dispatch triplets (OpticalD3d12Policy::SlotTriplet)
	//   256..511: motion map CBV (256 B)
	//   512..767: composition CBV (256 B)
	//   768..1023: warp map CBV (256 B)
	//   1024..1279: clear CBV slot (256 B)
	//   1280..1535: HUD CBV slot (256 B)
	constexpr uint32_t kSlotStrideBytes = 2048u;
	constexpr uint32_t kOffArgsBase = 0u;
	constexpr uint32_t kOffCbvWarp = 256u;
	constexpr uint32_t kOffCbvCompose = 512u;
	constexpr uint32_t kOffCbvWarpMap = 768u;
	constexpr uint32_t kOffCbvClear = 1024u;
	constexpr uint32_t kOffCbvHud = 1280u;
	static_assert(kOffArgsBase + OpticalD3d12Policy::kSlotArgsBytes <= kOffCbvWarp);
	static_assert(kOffCbvClear + 256u <= kOffCbvHud);
	static_assert(kOffCbvHud + 256u <= kSlotStrideBytes);

	constexpr uint64_t kRetiredMapExecutes = 256u; // keep a replaced buffer this many Execute calls
	constexpr uint64_t kDummyBufferBytes = 256u;

	std::atomic<LogFunction> gLog{nullptr};
	std::atomic<bool> gMeasureSuspended{false};
	std::atomic<bool> gColumnSplatMeasureSuspended{false};
	std::atomic<bool> gSharpMotionMeasureSuspended{false};
	std::atomic<bool> gForceDisableSharpForMeasure{false};
	thread_local bool gInternalPsoCreate = false;
	thread_local bool gInternalBarrier = false;

	void EmitLog(const char* stage, const std::string& fields) noexcept
	{
		if (const auto fn = gLog.load(std::memory_order_acquire))
			fn(stage, fields);
	}

	bool LookupOtherWarpInfo(uint32_t tag, uint32_t& outProgram, const char*& outReason) noexcept
	{
		switch (tag)
		{
		case kPsoTagOtherWarp7417: outProgram = 7417u; outReason = "needs_inverted_depth"; return true;
		case kPsoTagOtherWarp7444: outProgram = 7444u; outReason = "needs_10bit_output"; return true;
		case kPsoTagOtherWarp7420: outProgram = 7420u; outReason = "needs_10bit_output"; return true;
		case kPsoTagOtherWarp7430: outProgram = 7430u; outReason = "mv_same_size_as_output"; return true;
		case kPsoTagOtherWarp7421: outProgram = 7421u; outReason = "mv_same_size_as_output"; return true;
		case kPsoTagOtherWarp7472: outProgram = 7472u; outReason = "model16"; return true;
		case kPsoTagOtherWarp7445: outProgram = 7445u; outReason = "model16"; return true;
		case kPsoTagOtherWarp7440: outProgram = 7440u; outReason = "model16"; return true;
		case kPsoTagOtherWarp7478: outProgram = 7478u; outReason = "model16"; return true;
		default: return false;
		}
	}

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	using Microsoft::WRL::ComPtr;

	int ReadEnvSwitch(const wchar_t* name) noexcept
	{
		wchar_t buf[16]{};
		const DWORD n = GetEnvironmentVariableW(name, buf, 16);
		if (n == 0 || n >= 16)
			return -1;
		if (buf[0] == L'0' || _wcsicmp(buf, L"off") == 0 || _wcsicmp(buf, L"false") == 0)
			return 0;
		if (buf[0] == L'1' || _wcsicmp(buf, L"on") == 0 || _wcsicmp(buf, L"true") == 0)
			return 1;
		return -1;
	}

	std::string Sha256Hex(const uint8_t* data, size_t len) noexcept
	{
		sha256_util::Digest digest{};
		return sha256_util::Compute(data, len, digest) ? sha256_util::LowerHex(digest) : std::string{};
	}

	bool ReadBinaryFile(const std::filesystem::path& path, std::vector<uint8_t>& out) noexcept
	{
		std::ifstream in(path, std::ios::binary | std::ios::ate);
		if (!in) return false;
		const auto sz = in.tellg();
		if (sz <= 0) return false;
		out.resize(static_cast<size_t>(sz));
		in.seekg(0, std::ios::beg);
		return static_cast<bool>(in.read(reinterpret_cast<char*>(out.data()), sz));
	}

	struct ShaderBlobs
	{
		// W1d core (5 shaders)
		std::vector<uint8_t> motionMap;
		std::vector<uint8_t> warpMap;
		std::vector<uint8_t> warpMapHdr;
		std::vector<uint8_t> composeMap;
		std::vector<uint8_t> composeQuads;
		bool valid = false;
		bool verified = false;

		// DX-A ColumnSplat + SharpMotion (5 shaders, optional)
		std::vector<uint8_t> splatClear;
		std::vector<uint8_t> splatInverted;
		std::vector<uint8_t> splatStandard;
		std::vector<uint8_t> motionMapColumns;
		std::vector<uint8_t> sharpQuads;
		bool colSplatValid = false;
		bool sharpValid = false;
		bool colSharpVerified = false;
	};

	struct RuntimeState
	{
		std::mutex mutex;
		bool configured = false;
		bool deviceInitialized = false;
		bool iniEnabled = false;
		bool iniColumnSplat = false;
		bool iniSharpMotion = false;
		bool isVulkanRoute = false;
		bool isXmxPort = false;
		bool probeActive = false;
		bool enabled = false;
		std::string gateReason = "off_in_menu";
		std::filesystem::path deltaFgDir;
		std::filesystem::path latchPath;
		xefg_crash_latch::CrashLatchSession crashLatch{};
		bool latchArmed = false;
		bool latchCleared = false;

		// DX-C/DX-D feature enable flags & reasons
		bool columnSplatEnabled = false;
		std::string columnSplatGateReason = "off";
		bool sharpMotionEnabled = false;
		std::string sharpMotionGateReason = "off";

		ShaderBlobs blobs{};
		ID3D12Device* device = nullptr;
		ComPtr<ID3D12CommandSignature> dispatchSig;
		ComPtr<ID3D12RootSignature> warpRs;
		ComPtr<ID3D12RootSignature> composeRs;
		ComPtr<ID3D12PipelineState> psoMotionMap;
		ComPtr<ID3D12PipelineState> psoWarpMap;
		ComPtr<ID3D12PipelineState> psoWarpMapHdr;
		ComPtr<ID3D12PipelineState> psoComposeMap;
		ComPtr<ID3D12PipelineState> psoComposeQuads;
		std::atomic<bool> psosReady{false};
		std::atomic<bool> psosCompiling{false};

		// DX-C/DX-D root signatures & PSOs (compiled on separate background thread after W1d PSOs)
		ComPtr<ID3D12RootSignature> splatRs;
		ComPtr<ID3D12RootSignature> warp2Rs;
		ComPtr<ID3D12RootSignature> compose2Rs;
		ComPtr<ID3D12PipelineState> psoSplatClear;
		ComPtr<ID3D12PipelineState> psoSplatInverted;
		ComPtr<ID3D12PipelineState> psoSplatStandard;
		ComPtr<ID3D12PipelineState> psoMotionMapColumns;
		ComPtr<ID3D12PipelineState> psoSharpQuads;
		std::atomic<bool> colSplatPsosReady{false};
		std::atomic<bool> sharpPsosReady{false};
		std::atomic<bool> colSharpCompiling{false};

		ComPtr<ID3D12Resource> uploadRing;
		uint8_t* uploadPtr = nullptr;
		ComPtr<ID3D12Resource> map0;
		ComPtr<ID3D12Resource> map1;
		uint64_t map0Bytes = 0;
		uint64_t map1Bytes = 0;
		ComPtr<ID3D12Resource> cols;
		uint64_t colsBytes = 0;
		ComPtr<ID3D12Resource> dummyBuf;
		struct RetiredMap
		{
			ComPtr<ID3D12Resource> resource;
			uint64_t execSeq = 0;
		};
		std::vector<RetiredMap> retiredMaps;
		ComPtr<ID3D12Device> ringDevice; // the device behind our own objects, whatever wrapper made them

		OpticalD3d12Policy::OpticalD3d12StateMachine sm{};
		D3d12ColumnPolicy::ColumnSplatTracker colTracker{};
		std::unordered_set<std::string> loggedSkipReasons;
		uint64_t lastStatsWarp = 0;
		uint64_t lastColStatsWarp = 0;
		uint64_t lastSharpStatsWarp = 0;
		uint64_t sharpColumnsCount = 0;
		uint64_t sharpPlainCount = 0;
		bool loggedColOn = false;
		bool loggedColOff = false;
		bool loggedSharpNoColumns = false;
		bool loggedSharpNotQuads = false;
		std::string sharpLastReason = "none";
		bool latchedSuspend = false;
		bool latchedColSuspend = false;
		bool latchedSharpSuspend = false;
		bool latchedForceDisableSharp = false;

		// Build 70 warp mismatch diagnostic (once per context)
		std::unordered_set<void*> loggedOtherWarpContexts;
		uint32_t seenOtherWarpProgram = 0;
		std::string seenOtherWarpReason;

		// Per-execute scratch (single active Execute per recording thread)
		void* execContextKey = nullptr;
		uint64_t execCompletedFence = 0;
		uint64_t execSeq = 0;
		ID3D12DescriptorHeap* boundHeap = nullptr;
		ID3D12DescriptorHeap* fallbackHeap = nullptr;
		std::string routeName;
		uint32_t armedWarpWords[51]{};
		D3D12_GPU_DESCRIPTOR_HANDLE armedWarpTables[6]{};
		OpticalD3d12Policy::D3d12DescriptorInfo armedWarpU[4]{};
		OpticalD3d12Policy::D3d12DescriptorInfo armedFlow{};
		OpticalD3d12Policy::D3d12DescriptorInfo armedFrameA{};
		OpticalD3d12Policy::D3d12DescriptorInfo armedFrameB{};
		OpticalD3d12Policy::D3d12DescriptorInfo armedMotion{};
		OpticalD3d12Policy::D3d12DescriptorInfo armedNoise{};
		bool execSplatStaleTrippedLogged = false;
		uint64_t execLastSplatResource = 0;

		// Probe counters (Spec §3.5: max 8 lines per context)
		std::unordered_map<void*, uint32_t> probeLines;
		uint32_t probeBetween = 0;
		uint32_t probeSrcTrans = 0;
		uint32_t probeAliasing = 0;
		bool probeHeapChanged = false;
		bool probePlacedOverlap = false;
		std::string probeWarpStatus;
		std::string probeMapStatus;
		uint32_t probeFmt = 0;
		uint32_t probeW = 0;
		uint32_t probeH = 0;
		bool probeArmed = false;
	};

	// Never destroyed: at process exit D3D12 may be gone before our statics.
	RuntimeState& gRt = *new RuntimeState();

	// Same key as the overlap latch: this build on this GPU and driver.
	xefg_crash_latch::CrashLatchKey BuildLatchKey(ID3D12Device* device) noexcept
	{
		xefg_crash_latch::CrashLatchKey key{};
		try
		{
			key.build = std::string(__DATE__) + " " + std::string(__TIME__);
			key.driverVersion = "unknown";
			ComPtr<IDXGIFactory4> factory;
			ComPtr<IDXGIAdapter1> adapter;
			if (device && SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) && factory &&
			    SUCCEEDED(factory->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))) && adapter)
			{
				DXGI_ADAPTER_DESC1 desc{};
				if (SUCCEEDED(adapter->GetDesc1(&desc)))
					key.deviceId = desc.DeviceId;
				LARGE_INTEGER umd{};
				if (SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd)))
					key.driverVersion = xefg_crash_latch::FormatDriverVersion(static_cast<uint64_t>(umd.QuadPart));
			}
		}
		catch (...)
		{
		}
		return key;
	}

	bool Requested() noexcept
	{
		const int env = ReadEnvSwitch(L"XEFG_OPTICAL_COMPOSE_D3D12");
		return env >= 0 ? env == 1 : gRt.iniEnabled;
	}

	bool RequestedColumnSplat() noexcept
	{
		const int env = ReadEnvSwitch(L"XEFG_COLUMN_SPLAT_D3D12");
		return env >= 0 ? env == 1 : gRt.iniColumnSplat;
	}

	bool RequestedSharpMotion() noexcept
	{
		const int env = ReadEnvSwitch(L"XEFG_SHARP_MOTION");
		return env >= 0 ? env == 1 : gRt.iniSharpMotion;
	}

	void ArmCrashLatchLocked() noexcept
	{
		if (gRt.latchArmed || gRt.latchPath.empty() || !gRt.crashLatch.record.key.Valid())
			return;
		const auto& rec = gRt.crashLatch.Arm();
		if (std::ofstream out(gRt.latchPath, std::ios::trunc); out)
			out << xefg_crash_latch::FormatCrashLatchRecord(rec);
		gRt.latchArmed = true;
	}

	void ClearCrashLatchLocked(bool markCleared, bool keepRetry = false) noexcept
	{
		if (!gRt.latchPath.empty())
		{
			std::error_code ec;
			std::filesystem::remove(gRt.latchPath, ec);
		}
		gRt.latchArmed = false;
		if (keepRetry)
			return; // the pipelines are built, the frames are still to prove themselves: a retry stays one
		gRt.crashLatch.Reset();
		if (markCleared)
			gRt.latchCleared = true;
	}

	void TurnOff(const char* reason) noexcept
	{
		gRt.enabled = false;
		gRt.gateReason = reason;
		gRt.columnSplatEnabled = false;
		gRt.sharpMotionEnabled = false;
		EmitLog("optical_compose_d3d12", std::string(R"({"state":"off","reason":")") + reason + R"("})");
	}

	void LogSkipOnce(const char* reason) noexcept
	{
		if (!reason || std::strcmp(reason, "ok") == 0)
			return;
		if (gRt.loggedSkipReasons.insert(reason).second)
		{
			EmitLog("optical_compose_d3d12_skip", std::string(R"({"reason":")") + reason + R"("})");
		}
	}

	void WriteSlotTriplet(uint8_t* slotBase, OpticalD3d12Policy::SlotTriplet which, OpticalD3d12Policy::DispatchArgs a) noexcept
	{
		const D3D12_DISPATCH_ARGUMENTS d{ a.x, a.y, a.z };
		std::memcpy(slotBase + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(which), &d, sizeof(d));
	}

	void SyncAllSlotTriplets(uint32_t slotIndex) noexcept
	{
		if (!gRt.uploadPtr)
			return;
		uint8_t* slotBase = gRt.uploadPtr + uint64_t(slotIndex) * kSlotStrideBytes;
		const auto& s = gRt.sm.Ring().Slot(slotIndex);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::ClearStock, s.clearStock);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::ClearCols, s.clearCols);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::SplatStock, s.splatStock);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::SplatCols, s.splatCols);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::Map, s.map);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::Mask, s.mask);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::Grow, s.grow);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::WarpNew, s.warpNew);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::Layer, s.layer);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::Tiles, s.tiles);
		WriteSlotTriplet(slotBase, OpticalD3d12Policy::SlotTriplet::WarpOld, s.warpOld);
	}

	bool LoadShaderBlobs(const std::filesystem::path& dir, ShaderBlobs& out) noexcept
	{
		out = {};
		const auto mfPath = dir / "manifest.json";
		std::ifstream mfIn(mfPath);
		if (!mfIn) return false;
		std::ostringstream ss;
		ss << mfIn.rdbuf();
		const std::string mf = ss.str();

		out.verified = (mf.find(R"("d3d12_optical_verified": true)") != std::string::npos);
		out.colSharpVerified = (mf.find(R"("d3d12_column_sharp_verified": true)") != std::string::npos);

		auto loadOne = [&](const char* key, const char* file, std::vector<uint8_t>& dst) -> bool {
			const auto kPos = mf.find(std::string("\"") + key + "\"");
			if (kPos == std::string::npos) return false;
			const auto sPos = mf.find(R"("dxil_sha256": ")", kPos);
			if (sPos == std::string::npos) return false;
			const auto qStart = sPos + 16;
			const auto qEnd = mf.find('"', qStart);
			if (qEnd == std::string::npos || qEnd - qStart != 64u) return false;
			const std::string expectedSha = mf.substr(qStart, 64u);
			if (!ReadBinaryFile(dir / file, dst)) return false;
			const std::string actualSha = Sha256Hex(dst.data(), dst.size());
			return !actualSha.empty() && actualSha == expectedSha;
		};

		if (!loadOne("D12MotionMap", "D12MotionMap.dxil", out.motionMap)) return false;
		if (!loadOne("D12WarpMap", "D12WarpMap.dxil", out.warpMap)) return false;
		if (!loadOne("D12WarpMapHdr", "D12WarpMapHdr.dxil", out.warpMapHdr)) return false;
		if (!loadOne("D12ComposeMap", "D12ComposeMap.dxil", out.composeMap)) return false;
		if (!loadOne("D12ComposeQuads", "D12ComposeQuads.dxil", out.composeQuads)) return false;
		out.valid = true;

		// Optional DX-A blobs: missing or pending hashes never break W1d.
		const bool c0 = loadOne("D12SplatClear", "D12SplatClear.dxil", out.splatClear);
		const bool c1 = loadOne("D12SplatInverted", "D12SplatInverted.dxil", out.splatInverted);
		const bool c2 = loadOne("D12SplatStandard", "D12SplatStandard.dxil", out.splatStandard);
		const bool c3 = loadOne("D12MotionMapColumns", "D12MotionMapColumns.dxil", out.motionMapColumns);
		const bool c4 = loadOne("D12SharpQuads", "D12SharpQuads.dxil", out.sharpQuads);
		out.colSplatValid = c0 && c1 && c2 && c3;
		out.sharpValid = out.colSplatValid && c4;
		return true;
	}

	bool MakeDefaultUavBuffer(ID3D12Device* device, uint64_t bytes, ComPtr<ID3D12Resource>& out) noexcept
	{
		D3D12_HEAP_PROPERTIES hp{};
		hp.Type = D3D12_HEAP_TYPE_DEFAULT;
		D3D12_RESOURCE_DESC rd{};
		rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		rd.Width = bytes;
		rd.Height = 1;
		rd.DepthOrArraySize = 1;
		rd.MipLevels = 1;
		rd.Format = DXGI_FORMAT_UNKNOWN;
		rd.SampleDesc.Count = 1;
		rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
		return SUCCEEDED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
			D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&out)));
	}

	bool EnsureUploadRing(ID3D12Device* device) noexcept
	{
		if (gRt.uploadRing && gRt.uploadPtr)
			return true;
		D3D12_HEAP_PROPERTIES hp{};
		hp.Type = D3D12_HEAP_TYPE_UPLOAD;
		D3D12_RESOURCE_DESC rd{};
		rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
		rd.Width = uint64_t(OpticalD3d12Policy::kOpticalD3d12RingSlots) * kSlotStrideBytes;
		rd.Height = 1;
		rd.DepthOrArraySize = 1;
		rd.MipLevels = 1;
		rd.Format = DXGI_FORMAT_UNKNOWN;
		rd.SampleDesc.Count = 1;
		rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
		if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
			D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&gRt.uploadRing))))
			return false;
		void* p = nullptr;
		if (FAILED(gRt.uploadRing->Map(0, nullptr, &p)) || !p)
		{
			gRt.uploadRing.Reset();
			return false;
		}
		gRt.uploadPtr = static_cast<uint8_t*>(p);
		return true;
	}

	bool EnsureMapBuffers(ID3D12Device* device, uint32_t mvW, uint32_t mvH) noexcept
	{
		const uint64_t need0 = OpticalD3d12Policy::OpticalMap0Bytes(mvW, mvH);
		const uint64_t need1 = OpticalD3d12Policy::OpticalMap1Bytes(mvW, mvH);
		if (gRt.map0 && gRt.map1 && gRt.map0Bytes >= need0 && gRt.map1Bytes >= need1)
			return true;

		ComPtr<ID3D12Resource> n0, n1;
		if (!MakeDefaultUavBuffer(device, need0, n0) || !MakeDefaultUavBuffer(device, need1, n1))
			return false;
		if (gRt.map0) gRt.retiredMaps.push_back({ std::move(gRt.map0), gRt.execSeq });
		if (gRt.map1) gRt.retiredMaps.push_back({ std::move(gRt.map1), gRt.execSeq });
		gRt.map0 = std::move(n0);
		gRt.map1 = std::move(n1);
		gRt.map0Bytes = need0;
		gRt.map1Bytes = need1;
		return true;
	}

	bool EnsureColsBuffer(ID3D12Device* device, uint32_t gridW, uint32_t gridH) noexcept
	{
		const uint64_t need = D3d12ColumnPolicy::ColumnSplatBytes(gridW, gridH);
		if (need == 0ull)
			return false;
		if (gRt.cols && gRt.colsBytes >= need)
			return true;
		ComPtr<ID3D12Resource> nCols;
		if (!MakeDefaultUavBuffer(device, need, nCols))
			return false;
		if (gRt.cols)
			gRt.retiredMaps.push_back({ std::move(gRt.cols), gRt.execSeq });
		gRt.cols = std::move(nCols);
		gRt.colsBytes = need;
		return true;
	}

	bool EnsureDummyBuffer(ID3D12Device* device) noexcept
	{
		if (gRt.dummyBuf)
			return true;
		return MakeDefaultUavBuffer(device, kDummyBufferBytes, gRt.dummyBuf);
	}

	void BuildColSharpPsosWorker(ID3D12Device* device) noexcept
	{
		gInternalPsoCreate = true;
		auto createPso = [&](const std::vector<uint8_t>& dxil, ComPtr<ID3D12PipelineState>& out) -> bool {
			D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
			d.pRootSignature = nullptr; // embedded RTS0 v1.1
			d.CS = { dxil.data(), dxil.size() };
			return SUCCEEDED(device->CreateComputePipelineState(&d, IID_PPV_ARGS(&out)));
		};

		ComPtr<ID3D12RootSignature> splatRs, warp2Rs, compose2Rs;
		ComPtr<ID3D12PipelineState> pClear, pInv, pStd, pMapCols, pSharp;
		bool colOk = false;
		bool sharpOk = false;

		if (gRt.blobs.colSplatValid)
		{
			colOk = SUCCEEDED(device->CreateRootSignature(0, gRt.blobs.splatClear.data(), gRt.blobs.splatClear.size(), IID_PPV_ARGS(&splatRs))) &&
			        SUCCEEDED(device->CreateRootSignature(0, gRt.blobs.motionMapColumns.data(), gRt.blobs.motionMapColumns.size(), IID_PPV_ARGS(&warp2Rs))) &&
			        createPso(gRt.blobs.splatClear, pClear) &&
			        createPso(gRt.blobs.splatInverted, pInv) &&
			        createPso(gRt.blobs.splatStandard, pStd) &&
			        createPso(gRt.blobs.motionMapColumns, pMapCols);
		}
		if (colOk && gRt.blobs.sharpValid)
		{
			sharpOk = SUCCEEDED(device->CreateRootSignature(0, gRt.blobs.sharpQuads.data(), gRt.blobs.sharpQuads.size(), IID_PPV_ARGS(&compose2Rs))) &&
			          createPso(gRt.blobs.sharpQuads, pSharp);
		}
		gInternalPsoCreate = false;

		std::lock_guard lock(gRt.mutex);
		if (colOk)
		{
			gRt.splatRs = std::move(splatRs);
			gRt.warp2Rs = std::move(warp2Rs);
			gRt.psoSplatClear = std::move(pClear);
			gRt.psoSplatInverted = std::move(pInv);
			gRt.psoSplatStandard = std::move(pStd);
			gRt.psoMotionMapColumns = std::move(pMapCols);
			gRt.colSplatPsosReady.store(true, std::memory_order_release);
		}
		else if (gRt.columnSplatEnabled)
		{
			gRt.columnSplatEnabled = false;
			gRt.columnSplatGateReason = "pso_create_failed";
			EmitLog("column_splat_d3d12", R"({"state":"off","reason":"pso_create_failed"})");
		}
		if (sharpOk)
		{
			gRt.compose2Rs = std::move(compose2Rs);
			gRt.psoSharpQuads = std::move(pSharp);
			gRt.sharpPsosReady.store(true, std::memory_order_release);
		}
		else if (gRt.sharpMotionEnabled)
		{
			gRt.sharpMotionEnabled = false;
			gRt.sharpMotionGateReason = "pso_create_failed";
			EmitLog("sharp_motion", R"({"state":"off","reason":"pso_create_failed"})");
		}
		gRt.colSharpCompiling.store(false, std::memory_order_release);
	}

	void BuildPsosWorker(ID3D12Device* device) noexcept
	{
		gInternalPsoCreate = true;
		auto createPso = [&](const std::vector<uint8_t>& dxil, ComPtr<ID3D12PipelineState>& out) -> bool {
			D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
			d.pRootSignature = nullptr; // embedded RTS0 v1.1
			d.CS = { dxil.data(), dxil.size() };
			return SUCCEEDED(device->CreateComputePipelineState(&d, IID_PPV_ARGS(&out)));
		};

		ComPtr<ID3D12RootSignature> warpRs, composeRs;
		ComPtr<ID3D12PipelineState> p0, p1, p2, p3, p4;
		bool ok = SUCCEEDED(device->CreateRootSignature(0, gRt.blobs.motionMap.data(), gRt.blobs.motionMap.size(), IID_PPV_ARGS(&warpRs))) &&
		          SUCCEEDED(device->CreateRootSignature(0, gRt.blobs.composeMap.data(), gRt.blobs.composeMap.size(), IID_PPV_ARGS(&composeRs))) &&
		          createPso(gRt.blobs.motionMap, p0) &&
		          createPso(gRt.blobs.warpMap, p1) &&
		          createPso(gRt.blobs.warpMapHdr, p2) &&
		          createPso(gRt.blobs.composeMap, p3) &&
		          createPso(gRt.blobs.composeQuads, p4);
		gInternalPsoCreate = false;

		bool launchColSharpWorker = false;
		{
			std::lock_guard lock(gRt.mutex);
			// W16 lesson: clear PSO-creation crash latch immediately after PSO build completes;
			// it will be re-armed on the first Execute commit.
			if (gRt.latchArmed && !gRt.latchCleared)
				ClearCrashLatchLocked(/*markCleared=*/false, /*keepRetry=*/true);

			if (ok)
			{
				gRt.warpRs = std::move(warpRs);
				gRt.composeRs = std::move(composeRs);
				gRt.psoMotionMap = std::move(p0);
				gRt.psoWarpMap = std::move(p1);
				gRt.psoWarpMapHdr = std::move(p2);
				gRt.psoComposeMap = std::move(p3);
				gRt.psoComposeQuads = std::move(p4);
				gRt.psosReady.store(true, std::memory_order_release);
				launchColSharpWorker = (gRt.columnSplatEnabled || gRt.sharpMotionEnabled);
			}
			else
			{
				gRt.enabled = false;
				gRt.gateReason = "pso_create_failed";
				gRt.columnSplatEnabled = false;
				gRt.sharpMotionEnabled = false;
				EmitLog("optical_compose_d3d12", R"({"state":"off","reason":"pso_create_failed"})");
			}
			gRt.psosCompiling.store(false, std::memory_order_release);
			if (launchColSharpWorker)
				gRt.colSharpCompiling.store(true, std::memory_order_release);
		}

		// Spec §4.3: compile new PSOs on a separate background thread AFTER W1d's 5 PSOs.
		if (launchColSharpWorker)
		{
			try
			{
				std::thread([keep = ComPtr<ID3D12Device>(device)]() { BuildColSharpPsosWorker(keep.Get()); }).detach();
			}
			catch (...)
			{
				std::lock_guard lock(gRt.mutex);
				gRt.colSharpCompiling.store(false, std::memory_order_release);
				gRt.columnSplatEnabled = false;
				gRt.columnSplatGateReason = "pso_create_failed";
				gRt.sharpMotionEnabled = false;
				gRt.sharpMotionGateReason = "pso_create_failed";
			}
		}
	}

	void ReplayRootState(ID3D12GraphicsCommandList* list, const CmdListCallbacks& cb,
		const xefg_unet_chain::ComputeRootState& state) noexcept
	{
		if (!state.rootSig || !cb.setRootSig) return;
		cb.setRootSig(list, state.rootSig);
		for (UINT i = 0; i < xefg_unet_chain::ComputeRootState::kMaxParams; ++i)
		{
			const auto& p = state.params[i];
			switch (p.kind)
			{
			case xefg_unet_chain::ComputeRootState::Kind::Table:
				if (cb.setRootTable) cb.setRootTable(list, i, p.table);
				break;
			case xefg_unet_chain::ComputeRootState::Kind::Constants:
				if (cb.setRootConsts && p.validMask != 0ull)
				{
					UINT pos = 0;
					while (pos < xefg_unet_chain::ComputeRootState::kMaxConstWords)
					{
						while (pos < xefg_unet_chain::ComputeRootState::kMaxConstWords && ((p.validMask & (1ull << pos)) == 0ull))
							++pos;
						if (pos >= xefg_unet_chain::ComputeRootState::kMaxConstWords) break;
						const UINT start = pos;
						while (pos < xefg_unet_chain::ComputeRootState::kMaxConstWords && ((p.validMask & (1ull << pos)) != 0ull))
							++pos;
						cb.setRootConsts(list, i, pos - start, &p.words[start], start);
					}
				}
				break;
			case xefg_unet_chain::ComputeRootState::Kind::Cbv:
				if (cb.setRootCbv) cb.setRootCbv(list, i, p.gpuVa);
				break;
			case xefg_unet_chain::ComputeRootState::Kind::Srv:
				if (cb.setRootSrv) cb.setRootSrv(list, i, p.gpuVa);
				break;
			case xefg_unet_chain::ComputeRootState::Kind::Uav:
				if (cb.setRootUav) cb.setRootUav(list, i, p.gpuVa);
				break;
			default:
				break;
			}
		}
	}

	uint32_t QueryPsoTag(ID3D12PipelineState* pso) noexcept
	{
		if (!pso) return 0u;
		uint32_t tag = 0u;
		UINT sz = sizeof(tag);
		if (SUCCEEDED(pso->GetPrivateData(kOpticalPsoTagGuid, &sz, &tag)) && sz == sizeof(tag))
			return tag;
		return 0u;
	}

	bool QueryPsoRts0(ID3D12PipelineState* pso, D3d12ColumnPolicy::Rts0TableLayout& out) noexcept
	{
		out = {};
		if (!pso) return false;
		UINT sz = sizeof(out);
		return SUCCEEDED(pso->GetPrivateData(kOpticalPsoRts0Guid, &sz, &out)) && sz == sizeof(out);
	}

	void EmitMapUavBarrier(ID3D12GraphicsCommandList* list, const CmdListCallbacks& cb) noexcept
	{
		if (!cb.resourceBarrier || !gRt.map0 || !gRt.map1) return;
		D3D12_RESOURCE_BARRIER b[2]{};
		b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		b[0].UAV.pResource = gRt.map0.Get();
		b[1].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		b[1].UAV.pResource = gRt.map1.Get();
		gInternalBarrier = true;
		cb.resourceBarrier(list, 2u, b);
		gInternalBarrier = false;
	}

	void EmitColsUavBarrier(ID3D12GraphicsCommandList* list, const CmdListCallbacks& cb) noexcept
	{
		if (!cb.resourceBarrier || !gRt.cols) return;
		D3D12_RESOURCE_BARRIER b{};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
		b.UAV.pResource = gRt.cols.Get();
		gInternalBarrier = true;
		cb.resourceBarrier(list, 1u, &b);
		gInternalBarrier = false;
	}

	bool NeedsColumnSplatLocked() noexcept
	{
		if (gRt.deviceInitialized)
			return gRt.enabled && (gRt.columnSplatEnabled || gRt.sharpMotionEnabled);
		return Requested() && (RequestedColumnSplat() || RequestedSharpMotion());
	}

	bool FindRts0RegisterBinding(
		const D3d12ColumnPolicy::Rts0TableLayout& layout,
		uint8_t rangeType,
		uint32_t regIndex,
		uint8_t& outParamIndex,
		uint32_t& outOffsetInTable) noexcept
	{
		for (uint32_t i = 0; i < layout.rangeCount; ++i)
		{
			const auto& r = layout.ranges[i];
			if (r.rangeType == rangeType && r.registerSpace == 0u &&
			    regIndex >= r.baseRegister && regIndex < r.baseRegister + r.numDescriptors)
			{
				outParamIndex = r.paramIndex;
				outOffsetInTable = r.offsetInTable + (regIndex - r.baseRegister);
				return true;
			}
		}
		return false;
	}

	void CheckOtherReaderDispatchLocked(
		ID3D12PipelineState* currentPso,
		ID3D12DescriptorHeap* heap,
		const xefg_unet_chain::ComputeRootState& hostRootState) noexcept
	{
		if (!NeedsColumnSplatLocked())
			return;
		if (gRt.colTracker.IsSessionDisabled() ||
		    gRt.colTracker.GetLearnState() == D3d12ColumnPolicy::LearnState::Disabled)
			return;

		D3d12ColumnPolicy::Rts0TableLayout layout{};
		const bool hasRts0 = QueryPsoRts0(currentPso, layout);
		bool unresolvedTable = (!hasRts0 || !layout.valid || layout.hasUnboundedOrOverflow);
		bool readsSplat = false;

		const uint64_t watchRes = (gRt.colTracker.LearnedKey().resource != 0ull)
			? gRt.colTracker.LearnedKey().resource
			: gRt.execLastSplatResource;

		if (!unresolvedTable && watchRes != 0ull && heap && gRt.device)
		{
			for (uint32_t rIdx = 0; rIdx < layout.rangeCount && !readsSplat && !unresolvedTable; ++rIdx)
			{
				const auto& r = layout.ranges[rIdx];
				if (r.paramIndex >= xefg_unet_chain::ComputeRootState::kMaxParams ||
				    hostRootState.params[r.paramIndex].kind != xefg_unet_chain::ComputeRootState::Kind::Table)
				{
					unresolvedTable = true;
					break;
				}
				const D3D12_GPU_DESCRIPTOR_HANDLE tbl = hostRootState.params[r.paramIndex].table;
				for (uint32_t d = 0; d < r.numDescriptors; ++d)
				{
					OpticalD3d12Policy::D3d12DescriptorInfo info{};
					if (xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl, r.offsetInTable + d, info) &&
					    info.resource == watchRes)
					{
						readsSplat = true;
						break;
					}
				}
			}
		}

		const auto prevLearn = gRt.colTracker.GetLearnState();
		const uint64_t prevBoth = gRt.colTracker.BothCount();
		gRt.colTracker.OnOtherDispatch(readsSplat, unresolvedTable, gRt.sm.MutableRing());

		// If an already-committed slot switched to `both` mode mid-flight, sync its triplets immediately.
		if (gRt.colTracker.BothCount() != prevBoth && gRt.colTracker.HasActiveSlot())
			SyncAllSlotTriplets(gRt.colTracker.ActiveSlot());

		if (prevLearn != D3d12ColumnPolicy::LearnState::Disabled &&
		    gRt.colTracker.GetLearnState() == D3d12ColumnPolicy::LearnState::Disabled &&
		    !gRt.loggedColOff)
		{
			gRt.loggedColOff = true;
			EmitLog("column_splat_d3d12",
				std::string(R"({"state":"off","reason":")") + gRt.colTracker.LearnReason() + R"("})");
		}
	}
#endif
} // namespace

void SetLog(LogFunction log) noexcept
{
	gLog.store(log, std::memory_order_release);
}

void Configure(
	bool iniEnabled,
	bool isVulkanRoute,
	bool isXmxPort,
	const std::filesystem::path& deltaFgDir,
	const std::filesystem::path& latchDir,
	bool iniColumnSplat,
	bool iniSharpMotion) noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	gRt.configured = true;
	gRt.iniEnabled = iniEnabled;
	gRt.iniColumnSplat = iniColumnSplat;
	gRt.iniSharpMotion = iniSharpMotion;
	gRt.isVulkanRoute = isVulkanRoute;
	gRt.isXmxPort = isXmxPort;
	gRt.deltaFgDir = deltaFgDir;
	gRt.latchPath = latchDir / "optical_compose_d3d12_crash_latch.txt";
	gRt.probeActive = xefg_provider_desc::ProbeEnvEnabled();
#else
	(void)iniEnabled; (void)isVulkanRoute; (void)isXmxPort; (void)deltaFgDir; (void)latchDir;
	(void)iniColumnSplat; (void)iniSharpMotion;
#endif
}

Status GetStatus() noexcept
{
	Status s{};
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	s.enabled = gRt.enabled;
	s.active = gRt.enabled && gRt.psosReady.load(std::memory_order_acquire) &&
	           !gRt.sm.IsSessionDisabled() && !gRt.sm.IsNeverMatched();
	s.compiling = gRt.psosCompiling.load(std::memory_order_acquire);
	s.probeActive = gRt.probeActive;
	s.measureSuspended = gMeasureSuspended.load(std::memory_order_acquire);
	s.warps = gRt.sm.WarpCount();
	s.committed = gRt.sm.CommittedCount();
	s.abandoned = gRt.sm.AbandonedCount();
	s.quads = gRt.sm.QuadsCount();
	s.hdr = gRt.sm.HdrCount();
	s.reason = (gRt.enabled && gRt.isXmxPort) ? "xmx_port" : gRt.gateReason;
	s.lastReason = gRt.sm.LastReason();

	s.seenOtherWarpProgram = gRt.seenOtherWarpProgram;
	s.seenOtherWarpReason = gRt.seenOtherWarpReason;

	// ColumnSplat status (usable is independent of M1 suspend flag per Spec §7.1)
	const bool colReady = gRt.colSplatPsosReady.load(std::memory_order_acquire);
	const bool colCompiling = gRt.colSharpCompiling.load(std::memory_order_acquire);
	const auto learnState = gRt.colTracker.GetLearnState();
	s.columnSplatEnabled = gRt.columnSplatEnabled;
	s.columnSplatCompiling = gRt.columnSplatEnabled && colCompiling;
	s.columnSplatLearning = gRt.columnSplatEnabled && colReady &&
	                        !gRt.colTracker.IsSessionDisabled() &&
	                        learnState == D3d12ColumnPolicy::LearnState::Learning;
	s.columnSplatActive = gRt.columnSplatEnabled && s.active && colReady &&
	                      !gRt.colTracker.IsSessionDisabled() &&
	                      learnState == D3d12ColumnPolicy::LearnState::Learned;
	s.columnSplatUsable = gRt.columnSplatEnabled && s.active && colReady &&
	                      gRt.colTracker.IsUsableForMeasure();
	s.columnSplatMeasureSuspended = gColumnSplatMeasureSuspended.load(std::memory_order_acquire);
	s.columnSplatColumns = gRt.colTracker.ColumnsCount();
	s.columnSplatStock = gRt.colTracker.StockCount();
	s.columnSplatBoth = gRt.colTracker.BothCount();
	if (!gRt.columnSplatEnabled)
		s.columnSplatReason = gRt.columnSplatGateReason;
	else if (gRt.colTracker.IsSessionDisabled())
		s.columnSplatReason = gRt.colTracker.SessionReason();
	else if (colCompiling || !colReady)
		s.columnSplatReason = "compiling";
	else if (learnState == D3d12ColumnPolicy::LearnState::Learning)
		s.columnSplatReason = "learning";
	else if (learnState == D3d12ColumnPolicy::LearnState::Disabled)
		s.columnSplatReason = gRt.colTracker.LearnReason();
	else
		s.columnSplatReason = gRt.colTracker.LastReason();

	// SharpMotion status (usable is independent of M1 suspend flag per Spec §7.1)
	const bool sharpReady = gRt.sharpPsosReady.load(std::memory_order_acquire);
	s.sharpMotionEnabled = gRt.sharpMotionEnabled;
	s.sharpMotionActive = gRt.sharpMotionEnabled && s.active && sharpReady &&
	                      !gRt.colTracker.IsSessionDisabled() &&
	                      learnState == D3d12ColumnPolicy::LearnState::Learned;
	s.sharpMotionUsable = gRt.sharpMotionEnabled && s.active && sharpReady &&
	                      gRt.colTracker.IsUsableForMeasure();
	s.sharpMotionMeasureSuspended = gSharpMotionMeasureSuspended.load(std::memory_order_acquire);
	s.sharpMotionColumns = gRt.sharpColumnsCount;
	s.sharpMotionPlain = gRt.sharpPlainCount;
	if (!gRt.sharpMotionEnabled)
		s.sharpMotionReason = gRt.sharpMotionGateReason;
	else if (gRt.colTracker.IsSessionDisabled())
		s.sharpMotionReason = gRt.colTracker.SessionReason();
	else if (colCompiling || !sharpReady)
		s.sharpMotionReason = "compiling";
	else if (learnState == D3d12ColumnPolicy::LearnState::Learning)
		s.sharpMotionReason = "learning";
	else if (learnState == D3d12ColumnPolicy::LearnState::Disabled)
		s.sharpMotionReason = gRt.colTracker.LearnReason();
	else
		s.sharpMotionReason = (gRt.sharpLastReason == "none") ? "ok" : gRt.sharpLastReason;
#endif
	return s;
}

bool IsEnabledOrProbe() noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	return (gRt.enabled || gRt.probeActive) && !gRt.isXmxPort;
#else
	return false;
#endif
}

bool NeedsColumnSplat() noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	return NeedsColumnSplatLocked();
#else
	return false;
#endif
}

void SetMeasureSuspended(bool suspended) noexcept
{
	gMeasureSuspended.store(suspended, std::memory_order_release);
}

bool IsMeasureSuspended() noexcept
{
	return gMeasureSuspended.load(std::memory_order_acquire);
}

void SetColumnSplatMeasureSuspended(bool suspended) noexcept
{
	gColumnSplatMeasureSuspended.store(suspended, std::memory_order_release);
}

bool IsColumnSplatMeasureSuspended() noexcept
{
	return gColumnSplatMeasureSuspended.load(std::memory_order_acquire);
}

void SetSharpMotionMeasureSuspended(bool suspended) noexcept
{
	gSharpMotionMeasureSuspended.store(suspended, std::memory_order_release);
}

bool IsSharpMotionMeasureSuspended() noexcept
{
	return gSharpMotionMeasureSuspended.load(std::memory_order_acquire);
}

void SetForceDisableSharpForMeasure(bool forceDisable) noexcept
{
	gForceDisableSharpForMeasure.store(forceDisable, std::memory_order_release);
}

void OnCleanShutdown(bool deviceLost) noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	if (gRt.latchArmed && !gRt.latchCleared && !deviceLost)
		ClearCrashLatchLocked(/*markCleared=*/false);
#else
	(void)deviceLost;
#endif
}

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)

bool IsInternalPsoCreation() noexcept
{
	return gInternalPsoCreate;
}

void InitForDevice(ID3D12Device* device, uint32_t vendorId) noexcept
{
	if (!device) return;
	std::lock_guard lock(gRt.mutex);
	if (gRt.deviceInitialized)
		return;
	gRt.deviceInitialized = true;
	gRt.device = device;

	D3D12_FEATURE_DATA_SHADER_MODEL sm{ D3D_SHADER_MODEL_6_4 };
	const uint32_t highestSm = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm)))
		? static_cast<uint32_t>(sm.HighestShaderModel) : 0u;

	D3D12_FEATURE_DATA_D3D12_OPTIONS1 opt1{};
	const bool hasOpt1 = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &opt1, sizeof(opt1)));
	const uint32_t waveMin = hasOpt1 ? opt1.WaveLaneCountMin : 0u;
	const uint32_t waveMax = hasOpt1 ? opt1.WaveLaneCountMax : 0u;

	bool latched = false;
	if (Requested() && !gRt.latchPath.empty())
	{
		xefg_crash_latch::CrashLatchRecord stored{};
		if (std::ifstream in(gRt.latchPath); in)
		{
			std::ostringstream ss;
			ss << in.rdbuf();
			stored = xefg_crash_latch::ParseCrashLatchRecord(ss.str());
		}
		const auto decLatch = gRt.crashLatch.Begin(stored, BuildLatchKey(device), /*force=*/false);
		latched = (decLatch == xefg_crash_latch::CrashLatchDecision::LatchedOff);
	}

	// Read once and only when asked for: the worker below uses these bytes without the lock.
	if (Requested())
		LoadShaderBlobs(gRt.deltaFgDir, gRt.blobs);

	OpticalD3d12Policy::OpticalD3d12GateInputs in{};
	in.envOverride = ReadEnvSwitch(L"XEFG_OPTICAL_COMPOSE_D3D12");
	in.iniEnabled = gRt.iniEnabled;
	in.isVulkanRoute = gRt.isVulkanRoute;
	in.isXmxPort = gRt.isXmxPort;
	in.vendorId = vendorId;
	in.shaderModel = highestSm;
	in.waveLaneMin = waveMin;
	in.waveLaneMax = waveMax;
	in.crashLatched = latched;
	in.programsValid = gRt.blobs.valid;
	in.dispatchDumpEnabled = xefg_provider_desc::DispatchDumpEnvEnabled();
	in.d3d12OpticalVerified = gRt.blobs.verified;

	const auto dec = OpticalD3d12Policy::EvaluateOpticalD3d12Gate(in);
	gRt.enabled = dec.enabled;
	gRt.gateReason = dec.reason;
	EmitLog("optical_compose_d3d12",
		std::string(R"({"state":")") + (dec.enabled ? "on" : "off") + R"(","reason":")" + dec.reason + R"("})");

	// Evaluate ColumnSplat & SharpMotion gates (require W1d enabled + respective blobs).
	const bool wantColSplat = RequestedColumnSplat();
	const bool wantSharp = RequestedSharpMotion();
	if (!gRt.enabled)
	{
		gRt.columnSplatEnabled = false;
		gRt.columnSplatGateReason = wantColSplat ? "no_optical" : "off";
		gRt.sharpMotionEnabled = false;
		gRt.sharpMotionGateReason = wantSharp ? "no_optical" : "off";
	}
	else
	{
		if (!wantColSplat)
		{
			gRt.columnSplatEnabled = false;
			gRt.columnSplatGateReason = "off";
		}
		else if (!gRt.blobs.colSplatValid)
		{
			gRt.columnSplatEnabled = false;
			gRt.columnSplatGateReason = "no_program";
			EmitLog("column_splat_d3d12", R"({"state":"off","reason":"no_program"})");
		}
		else
		{
			gRt.columnSplatEnabled = true;
			gRt.columnSplatGateReason = gRt.blobs.colSharpVerified ? "learning" : "on_unverified";
		}

		if (!wantSharp)
		{
			gRt.sharpMotionEnabled = false;
			gRt.sharpMotionGateReason = "off";
		}
		else if (!gRt.blobs.sharpValid)
		{
			gRt.sharpMotionEnabled = false;
			gRt.sharpMotionGateReason = "no_program";
			EmitLog("sharp_motion", R"({"state":"off","reason":"no_program"})");
		}
		else
		{
			gRt.sharpMotionEnabled = true;
			gRt.sharpMotionGateReason = gRt.blobs.colSharpVerified ? "waiting" : "on_unverified";
		}
	}

	// Spec §3.2: install descriptor/placed hooks ONLY when W1d or probe is enabled at startup.
	if (gRt.enabled || gRt.probeActive)
	{
		if (!xefg_provider_desc::InstallDeviceHooks(device, gRt.enabled, gRt.probeActive))
		{
			if (gRt.enabled)
			{
				TurnOff("hook_failed");
			}
			return;
		}
	}

	if (!gRt.enabled)
		return;

	D3D12_INDIRECT_ARGUMENT_DESC arg{};
	arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
	D3D12_COMMAND_SIGNATURE_DESC sigDesc{};
	sigDesc.ByteStride = sizeof(D3D12_DISPATCH_ARGUMENTS);
	sigDesc.NumArgumentDescs = 1;
	sigDesc.pArgumentDescs = &arg;
	if (FAILED(device->CreateCommandSignature(&sigDesc, nullptr, IID_PPV_ARGS(&gRt.dispatchSig))) ||
	    !EnsureUploadRing(device))
	{
		TurnOff("init_failed");
		return;
	}

	if ((gRt.columnSplatEnabled || gRt.sharpMotionEnabled) && !EnsureDummyBuffer(device))
	{
		gRt.columnSplatEnabled = false;
		gRt.columnSplatGateReason = "alloc_failed";
		gRt.sharpMotionEnabled = false;
		gRt.sharpMotionGateReason = "alloc_failed";
	}

	if (FAILED(gRt.uploadRing->GetDevice(IID_PPV_ARGS(&gRt.ringDevice))))
	{
		TurnOff("init_failed");
		return;
	}

	// W16 lesson: arm crash latch before PSO creation, clear immediately when PSO creation finishes.
	ArmCrashLatchLocked();

	gRt.psosCompiling.store(true, std::memory_order_release);
	try
	{
		std::thread([keep = ComPtr<ID3D12Device>(device)]() { BuildPsosWorker(keep.Get()); }).detach();
	}
	catch (...)
	{
		ClearCrashLatchLocked(/*markCleared=*/false);
		gRt.psosCompiling.store(false, std::memory_order_release);
		TurnOff("init_failed");
	}
}

void TagProviderComputePso(ID3D12PipelineState* pso, const void* bytecode, SIZE_T bytecodeBytes) noexcept
{
	if (!pso || !bytecode || IsInternalPsoCreation())
		return;

	// Attach RTS0 table layout when ColumnSplat or SharpMotion is active/requested.
	if (NeedsColumnSplat())
	{
		const auto layout = D3d12ColumnPolicy::ParseDxbcRts0Tables(
			static_cast<const uint8_t*>(bytecode), bytecodeBytes);
		pso->SetPrivateData(kOpticalPsoRts0Guid, sizeof(layout), &layout);
	}

	uint32_t tag = 0u;
	if (bytecodeBytes == kWarp7430BytecodeSize)
	{
		tag = kPsoTagOtherWarp7430;
	}
	else if (bytecodeBytes == kWarp7421BytecodeSize)
	{
		tag = kPsoTagOtherWarp7421;
	}
	else if (bytecodeBytes == kWarpBytecodeSize ||
	         bytecodeBytes == kComposeBytecodeSize ||
	         bytecodeBytes == kSplatInvertedBytecodeSize ||
	         bytecodeBytes == kSplatStandardBytecodeSize ||
	         (bytecodeBytes >= 35000u && bytecodeBytes <= 55000u))
	{
		const std::string sha = Sha256Hex(static_cast<const uint8_t*>(bytecode), bytecodeBytes);
		if (bytecodeBytes == kWarpBytecodeSize && sha.rfind("4d0dee8a", 0) == 0)
			tag = kPsoTagWarp;
		else if (bytecodeBytes == kComposeBytecodeSize && sha.rfind("efc1536e", 0) == 0)
			tag = kPsoTagCompose;
		else if (bytecodeBytes == kSplatInvertedBytecodeSize && sha == kSplatInvertedSha256)
			tag = kPsoTagSplatInverted;
		else if (bytecodeBytes == kSplatStandardBytecodeSize && sha == kSplatStandardSha256)
			tag = kPsoTagSplatStandard;
		else if (sha.rfind("4008095b", 0) == 0)
			tag = kPsoTagOtherWarp7417;
		else if (sha.rfind("8c72d23e", 0) == 0)
			tag = kPsoTagOtherWarp7444;
		else if (sha.rfind("41fdd0aa", 0) == 0)
			tag = kPsoTagOtherWarp7420;
		else if (sha.rfind("e6800a53", 0) == 0)
			tag = kPsoTagOtherWarp7472;
		else if (sha.rfind("8cb7e938", 0) == 0)
			tag = kPsoTagOtherWarp7445;
		else if (sha.rfind("8bde7db0", 0) == 0)
			tag = kPsoTagOtherWarp7440;
		else if (sha.rfind("f5326c8b", 0) == 0)
			tag = kPsoTagOtherWarp7478;
	}

	if (tag != 0u)
		pso->SetPrivateData(kOpticalPsoTagGuid, sizeof(tag), &tag);
}

bool IsTaggedPso(ID3D12PipelineState* pso) noexcept
{
	const uint32_t tag = QueryPsoTag(pso);
	return tag >= kPsoTagWarp && tag <= kPsoTagSplatStandard;
}

void BeginExecute(
	void* contextKey,
	ID3D12Device* device,
	ID3D12GraphicsCommandList* /*list*/,
	ID3D12DescriptorHeap* fallbackHeap,
	uint32_t frameIndex,
	uint64_t completedFence,
	const char* routeName) noexcept
{
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive)
		return;
	if (device && !gRt.device)
		gRt.device = device;
	// The game made its device again: our objects belong to the old one.
	if (gRt.enabled && device && gRt.ringDevice)
	{
		ComPtr<IUnknown> ours, theirs;
		if (SUCCEEDED(gRt.ringDevice.As(&ours)) &&
		    SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&theirs))) && ours.Get() != theirs.Get())
		{
			TurnOff("device_changed");
			return;
		}
	}
	if (gRt.execContextKey != contextKey)
	{
		gRt.sm.OnContextChanged();
		gRt.colTracker.OnContextChanged();
		gRt.loggedColOn = false;
		gRt.loggedColOff = false;
	}
	gRt.execContextKey = contextKey;
	const uint64_t seq = ++gRt.execSeq;
	std::erase_if(gRt.retiredMaps, [seq](const auto& m) { return m.execSeq + kRetiredMapExecutes < seq; });
	gRt.execCompletedFence = (completedFence != 0) ? completedFence : (seq > 16ull ? seq - 16ull : 0ull);
	gRt.fallbackHeap = fallbackHeap;
	gRt.boundHeap = fallbackHeap;
	gRt.routeName = routeName ? routeName : "stock";
	gRt.execLastSplatResource = 0ull;

	// Spec §7.1: M1 suspend flags are read at Begin on real-frame boundaries only.
	if (frameIndex <= 1u)
	{
		gRt.latchedSuspend = gMeasureSuspended.load(std::memory_order_acquire);
		gRt.latchedColSuspend = gColumnSplatMeasureSuspended.load(std::memory_order_acquire);
		gRt.latchedSharpSuspend = gSharpMotionMeasureSuspended.load(std::memory_order_acquire);
		gRt.latchedForceDisableSharp = gForceDisableSharpForMeasure.load(std::memory_order_acquire);
	}

	gRt.sm.BeginExecute(gRt.latchedSuspend, reinterpret_cast<uint64_t>(gRt.boundHeap));
	if (NeedsColumnSplatLocked())
	{
		// Suspend ColumnSplat if either W1d itself is suspended or ColumnSplat M1 suspend is set (unless SharpMotion requires cols).
		const bool colSuspended = gRt.latchedSuspend || (gRt.latchedColSuspend && !gRt.sharpMotionEnabled);
		gRt.colTracker.BeginExecute(colSuspended);
	}
	gRt.probeArmed = false;
	gRt.probeBetween = 0;
	gRt.probeSrcTrans = 0;
	gRt.probeAliasing = 0;
	gRt.probeHeapChanged = false;
	gRt.probePlacedOverlap = false;
}

void EndExecute(ID3D12GraphicsCommandList* /*list*/, bool /*succeeded*/, uint64_t /*completedFence*/, uint64_t signalFence) noexcept
{
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive)
		return;
	const uint64_t effSignal = (signalFence != 0) ? signalFence : gRt.execSeq;
	gRt.sm.EndExecute(effSignal);

	if (NeedsColumnSplatLocked())
	{
		const auto prevLearn = gRt.colTracker.GetLearnState();
		gRt.colTracker.EndExecute();
		if (prevLearn == D3d12ColumnPolicy::LearnState::Learning &&
		    gRt.colTracker.GetLearnState() == D3d12ColumnPolicy::LearnState::Learned &&
		    !gRt.loggedColOn)
		{
			gRt.loggedColOn = true;
			const uint32_t lw = gRt.colTracker.LearnedW();
			const uint32_t lh = gRt.colTracker.LearnedH();
			char buf[256]{};
			std::snprintf(buf, sizeof(buf),
				R"({"state":"on","grid":"%ux%u","stock_bytes":%llu,"column_bytes":%llu,"clear_bytes":%llu})",
				lw, lh,
				static_cast<unsigned long long>(D3d12ColumnPolicy::StockSplatBytes(lw, lh)),
				static_cast<unsigned long long>(D3d12ColumnPolicy::ColumnSplatBytes(lw, lh)),
				static_cast<unsigned long long>(D3d12ColumnPolicy::StockSplatBytes(lw, lh)));
			EmitLog("column_splat_d3d12", buf);
		}
	}

	if (gRt.enabled && gRt.latchArmed && !gRt.latchCleared &&
	    gRt.sm.CommittedCount() >= OpticalD3d12Policy::kOpticalD3d12CrashLatchClearCommits)
	{
		ClearCrashLatchLocked(/*markCleared=*/true);
	}

	if (gRt.enabled && gRt.sm.WarpCount() >= gRt.lastStatsWarp + OpticalD3d12Policy::kOpticalD3d12StatsInterval)
	{
		gRt.lastStatsWarp = gRt.sm.WarpCount();
		char buf[256]{};
		std::snprintf(buf, sizeof(buf),
			R"({"committed":%llu,"abandoned":%llu,"last_reason":"%s","quads":%llu,"hdr":%llu})",
			static_cast<unsigned long long>(gRt.sm.CommittedCount()),
			static_cast<unsigned long long>(gRt.sm.AbandonedCount()),
			gRt.sm.LastReason(),
			static_cast<unsigned long long>(gRt.sm.QuadsCount()),
			static_cast<unsigned long long>(gRt.sm.HdrCount()));
		EmitLog("optical_compose_d3d12_stats", buf);
	}

	if (gRt.enabled && NeedsColumnSplatLocked() &&
	    gRt.sm.WarpCount() >= gRt.lastColStatsWarp + OpticalD3d12Policy::kOpticalD3d12StatsInterval)
	{
		gRt.lastColStatsWarp = gRt.sm.WarpCount();
		char buf[256]{};
		std::snprintf(buf, sizeof(buf),
			R"({"columns":%llu,"stock":%llu,"both":%llu,"last_reason":"%s"})",
			static_cast<unsigned long long>(gRt.colTracker.ColumnsCount()),
			static_cast<unsigned long long>(gRt.colTracker.StockCount()),
			static_cast<unsigned long long>(gRt.colTracker.BothCount()),
			gRt.colTracker.LastReason());
		EmitLog("column_splat_d3d12_stats", buf);
	}

	if (gRt.enabled && gRt.sharpMotionEnabled &&
	    gRt.sm.WarpCount() >= gRt.lastSharpStatsWarp + OpticalD3d12Policy::kOpticalD3d12StatsInterval)
	{
		gRt.lastSharpStatsWarp = gRt.sm.WarpCount();
		char buf[256]{};
		std::snprintf(buf, sizeof(buf),
			R"({"state":"on","columns":%llu,"plain":%llu,"reason":"%s"})",
			static_cast<unsigned long long>(gRt.sharpColumnsCount),
			static_cast<unsigned long long>(gRt.sharpPlainCount),
			gRt.sharpLastReason.c_str());
		EmitLog("sharp_motion", buf);
	}
}

void OnSetDescriptorHeap(ID3D12GraphicsCommandList* /*list*/, ID3D12DescriptorHeap* cbvSrvUavHeap) noexcept
{
	if (!cbvSrvUavHeap) return;
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive) return;
	if (gRt.probeArmed && cbvSrvUavHeap != gRt.boundHeap)
		gRt.probeHeapChanged = true;
	gRt.boundHeap = cbvSrvUavHeap;
	gRt.sm.OnSetDescriptorHeap(reinterpret_cast<uint64_t>(cbvSrvUavHeap));
}

void OnResourceBarrier(ID3D12GraphicsCommandList* /*list*/, UINT numBarriers, const D3D12_RESOURCE_BARRIER* barriers) noexcept
{
	if (gInternalBarrier || !barriers || numBarriers == 0u)
		return;
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive) return;
	const bool trackCol = NeedsColumnSplatLocked();
	for (UINT i = 0; i < numBarriers; ++i)
	{
		const auto& b = barriers[i];
		if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION)
		{
			const uint64_t r = reinterpret_cast<uint64_t>(b.Transition.pResource);
			const uint32_t before = static_cast<uint32_t>(b.Transition.StateBefore);
			const uint32_t after = static_cast<uint32_t>(b.Transition.StateAfter);
			if (gRt.probeArmed &&
			    (r == gRt.armedFlow.resource || r == gRt.armedFrameA.resource || r == gRt.armedFrameB.resource ||
			     r == gRt.armedMotion.resource || r == gRt.armedNoise.resource) &&
			    (after & OpticalD3d12Policy::kStateNonPixelShaderResource) == 0u)
			{
				++gRt.probeSrcTrans;
			}
			gRt.sm.OnBarrierTransition(r, before, after, false);
			if (trackCol)
			{
				const bool toUav = (after & static_cast<uint32_t>(D3D12_RESOURCE_STATE_UNORDERED_ACCESS)) != 0u;
				gRt.colTracker.OnBarrierAfterSplat(r, false, toUav, false);
			}
		}
		else if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV)
		{
			const uint64_t r = reinterpret_cast<uint64_t>(b.UAV.pResource);
			gRt.sm.OnBarrierUav(r, false);
		}
		else if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_ALIASING)
		{
			if (gRt.probeArmed) ++gRt.probeAliasing;
			gRt.sm.OnBarrierAliasing(false);
			if (trackCol)
				gRt.colTracker.OnBarrierAfterSplat(0ull, true, false, false);
		}
	}
}

void OnResetOrClearOrBundle(ID3D12GraphicsCommandList* /*list*/) noexcept
{
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive) return;
	gRt.sm.OnResetOrClearOrBundle();
	if (NeedsColumnSplatLocked())
		gRt.colTracker.OnOpticalAbandon();
	gRt.probeArmed = false;
}

bool OnClearUnorderedAccessViewUint(
	ID3D12GraphicsCommandList* list,
	const CmdListCallbacks& cb,
	ID3D12PipelineState* currentPso,
	const xefg_unet_chain::ComputeRootState& hostRootState,
	D3D12_GPU_DESCRIPTOR_HANDLE viewGpuHandleInCurrentHeap,
	D3D12_CPU_DESCRIPTOR_HANDLE viewCpuHandle,
	ID3D12Resource* pResource,
	const UINT values[4],
	UINT numRects,
	const D3D12_RECT* /*pRects*/) noexcept
{
	if (!list || !pResource)
		return false;
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled || !NeedsColumnSplatLocked())
		return false;

	ID3D12DescriptorHeap* heap = gRt.boundHeap ? gRt.boundHeap : gRt.fallbackHeap;
	OpticalD3d12Policy::D3d12DescriptorInfo dClear{};
	bool resolved = false;
	if (heap && gRt.device)
		resolved = xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, viewGpuHandleInCurrentHeap, 0u, dClear);
	if (!resolved)
		resolved = xefg_provider_desc::ResolveCpuHandle(viewCpuHandle, dClear);
	if (!resolved || !dClear.isBuffer || dClear.resource != reinterpret_cast<uint64_t>(pResource))
		return false;

	const D3d12ColumnPolicy::SplatBufferKey key{ dClear.resource, dClear.byteOffset };
	const bool allZero = values && values[0] == 0u && values[1] == 0u && values[2] == 0u && values[3] == 0u;
	const bool opticalActive = gRt.enabled && gRt.psosReady.load(std::memory_order_acquire) &&
	                           !gRt.sm.IsSessionDisabled() && !gRt.sm.IsNeverMatched();
	const bool programsReady = gRt.colSplatPsosReady.load(std::memory_order_acquire) &&
	                           gRt.splatRs && gRt.psoSplatClear && gRt.dummyBuf;

	const auto act = gRt.colTracker.OnClearUavUint(
		key,
		allZero,
		numRects,
		/*viewByteOffset=*/0ull,
		dClear.bytes,
		/*featureEnabled=*/true,
		opticalActive,
		programsReady,
		gRt.sm.MutableRing(),
		gRt.execCompletedFence);

	if (!act.replace)
		return false;

	if (!EnsureColsBuffer(gRt.device, gRt.colTracker.LearnedW(), gRt.colTracker.LearnedH()))
	{
		gRt.colTracker.OnOpticalAbandon();
		return false;
	}

	// Write initial slot triplets (ClearStock=real, ClearCols=0) into upload ring.
	const uint64_t slotOffset = uint64_t(act.slot) * kSlotStrideBytes;
	SyncAllSlotTriplets(act.slot);

	uint32_t clearStockConsts[12]{};
	uint32_t clearColsConsts[12]{};
	uint32_t dummyGx = 0, dummyGy = 0;
	OpticalD3d12Policy::PackD3d12SplatClearConstants(act.stockClearBytes, dummyGx, dummyGy, clearStockConsts);
	OpticalD3d12Policy::PackD3d12SplatClearConstants(act.colClearBytes, dummyGx, dummyGy, clearColsConsts);

	const D3D12_GPU_VIRTUAL_ADDRESS stockUavGpu = pResource->GetGPUVirtualAddress() + dClear.byteOffset;
	const D3D12_GPU_VIRTUAL_ADDRESS colsUavGpu = gRt.cols->GetGPUVirtualAddress();

	// Spec §4.2: emit ClearStock + ClearCols via ExecuteIndirect; restore only what XeFG had bound.
	cb.setRootSig(list, gRt.splatRs.Get());
	cb.setPso(list, gRt.psoSplatClear.Get());
	cb.setRootConsts(list, 2u, 12u, clearStockConsts, 0u);
	cb.setRootUav(list, 3u, stockUavGpu);
	cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
		slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::ClearStock),
		nullptr, 0u);

	cb.setRootConsts(list, 2u, 12u, clearColsConsts, 0u);
	cb.setRootUav(list, 3u, colsUavGpu);
	cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
		slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::ClearCols),
		nullptr, 0u);

	if (hostRootState.rootSig)
		ReplayRootState(list, cb, hostRootState);
	if (currentPso)
		cb.setPso(list, currentPso);
	return true;
}

bool OnDispatch(
	ID3D12GraphicsCommandList* list,
	const CmdListCallbacks& cb,
	ID3D12PipelineState* currentPso,
	const xefg_unet_chain::ComputeRootState& hostRootState,
	UINT x, UINT y, UINT z,
	bool paddedSplatActive) noexcept
{
	if (!list || !currentPso)
		return false;
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive)
		return false;

	const uint32_t tag = QueryPsoTag(currentPso);
	ID3D12DescriptorHeap* heap = gRt.boundHeap ? gRt.boundHeap : gRt.fallbackHeap;

	// Build 70 warp mismatch diagnostic (once per context, Spec §7.3)
	uint32_t otherProg = 0u;
	const char* otherReason = nullptr;
	if (LookupOtherWarpInfo(tag, otherProg, otherReason))
	{
		if (gRt.loggedOtherWarpContexts.insert(gRt.execContextKey).second)
		{
			gRt.seenOtherWarpProgram = otherProg;
			gRt.seenOtherWarpReason = otherReason;
			char buf[160]{};
			std::snprintf(buf, sizeof(buf), R"({"program":%u,"reason":"%s"})", otherProg, otherReason);
			EmitLog("optical_compose_d3d12_warp", buf);
		}
		CheckOtherReaderDispatchLocked(currentPso, heap, hostRootState);
		return false;
	}

	if (tag == 0u)
	{
		if (gRt.probeArmed) ++gRt.probeBetween;
		CheckOtherReaderDispatchLocked(currentPso, heap, hostRootState);
		return false;
	}

	if (!heap || !gRt.device)
		return false;

	// DX-C: Splat dispatch (4004B inverted or 4000B standard)
	if (tag == kPsoTagSplatInverted || tag == kPsoTagSplatStandard)
	{
		if (!gRt.enabled || !NeedsColumnSplatLocked())
			return false;

		D3d12ColumnPolicy::Rts0TableLayout layout{};
		if (!QueryPsoRts0(currentPso, layout) || !layout.valid)
			return false;

		uint8_t t0Param = 0, t1Param = 0, u0Param = 0;
		uint32_t t0Off = 0, t1Off = 0, u0Off = 0;
		if (!FindRts0RegisterBinding(layout, 0u, 0u, t0Param, t0Off) ||
		    !FindRts0RegisterBinding(layout, 0u, 1u, t1Param, t1Off) ||
		    !FindRts0RegisterBinding(layout, 1u, 0u, u0Param, u0Off))
			return false;

		if (hostRootState.params[t0Param].kind != xefg_unet_chain::ComputeRootState::Kind::Table ||
		    hostRootState.params[t1Param].kind != xefg_unet_chain::ComputeRootState::Kind::Table ||
		    hostRootState.params[u0Param].kind != xefg_unet_chain::ComputeRootState::Kind::Table)
			return false;

		OpticalD3d12Policy::D3d12DescriptorInfo dSplatU0{};
		if (!xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, hostRootState.params[u0Param].table, u0Off, dSplatU0) ||
		    !dSplatU0.isBuffer)
			return false;

		// Locate root constants parameter (XeFG splat passes 10 words; need at least 8)
		uint32_t splatWords[12]{};
		uint32_t pushWordCount = 0u;
		for (UINT p = 0; p < xefg_unet_chain::ComputeRootState::kMaxParams; ++p)
		{
			if (hostRootState.params[p].kind == xefg_unet_chain::ComputeRootState::Kind::Constants)
			{
				const uint64_t mask = hostRootState.params[p].validMask;
				uint32_t cnt = 0u;
				while (cnt < 12u && ((mask & (1ull << cnt)) != 0ull))
				{
					splatWords[cnt] = hostRootState.params[p].words[cnt];
					++cnt;
				}
				if (cnt > pushWordCount)
					pushWordCount = cnt;
			}
		}

		gRt.execLastSplatResource = dSplatU0.resource;

		D3d12ColumnPolicy::SplatCheckInputs sIn{};
		sIn.featureEnabled = true;
		sIn.suspended = gRt.latchedSuspend || (gRt.latchedColSuspend && !gRt.sharpMotionEnabled);
		sIn.opticalActive = gRt.enabled && gRt.psosReady.load(std::memory_order_acquire) &&
		                    !gRt.sm.IsSessionDisabled() && !gRt.sm.IsNeverMatched();
		sIn.programsReady = gRt.colSplatPsosReady.load(std::memory_order_acquire) &&
		                    gRt.splatRs && gRt.psoSplatInverted && gRt.psoSplatStandard &&
		                    gRt.warp2Rs && gRt.psoMotionMapColumns && gRt.cols && gRt.dummyBuf;
		sIn.paddedSplatActive = paddedSplatActive;
		sIn.pushWordCount = pushWordCount;
		sIn.inW = splatWords[0];
		sIn.inH = splatWords[1];
		sIn.outW = splatWords[2];
		sIn.outH = splatWords[3];
		sIn.key = { dSplatU0.resource, dSplatU0.byteOffset };
		sIn.groupX = x;
		sIn.groupY = y;
		sIn.groupZ = z;
		sIn.ringHasSlot = gRt.colTracker.HasActiveSlot();

		const auto sAct = gRt.colTracker.OnSplatDispatch(sIn, gRt.sm.MutableRing());
		if (!sAct.replace)
			return false;

		const UINT descInc = gRt.device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		D3D12_GPU_DESCRIPTOR_HANDLE t0Handle = hostRootState.params[t0Param].table;
		t0Handle.ptr += uint64_t(t0Off) * descInc;
		D3D12_GPU_DESCRIPTOR_HANDLE t1Handle = hostRootState.params[t1Param].table;
		t1Handle.ptr += uint64_t(t1Off) * descInc;

		const uint64_t slotOffset = uint64_t(sAct.slot) * kSlotStrideBytes;
		SyncAllSlotTriplets(sAct.slot);

		// Spec §4.3:
		//   UAV barrier on cols -> I splatCols -> restore host root + PSO -> I splatStock (stock splat LAST
		//   so XeFG's downstream barrier remains valid!).
		EmitColsUavBarrier(list, cb);
		cb.setRootSig(list, gRt.splatRs.Get());
		cb.setRootTable(list, 0u, t0Handle);
		cb.setRootTable(list, 1u, t1Handle);
		cb.setRootConsts(list, 2u, 12u, splatWords, 0u);
		cb.setRootUav(list, 3u, gRt.cols->GetGPUVirtualAddress());
		cb.setPso(list, (tag == kPsoTagSplatInverted) ? gRt.psoSplatInverted.Get() : gRt.psoSplatStandard.Get());
		cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
			slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::SplatCols),
			nullptr, 0u);

		ReplayRootState(list, cb, hostRootState);
		cb.setPso(list, currentPso);
		cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
			slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::SplatStock),
			nullptr, 0u);
		return true;
	}

	if (tag == kPsoTagWarp)
	{
		// Extract 51 root constants from param 6
		const auto& cParam = hostRootState.params[6];
		if (cParam.kind != xefg_unet_chain::ComputeRootState::Kind::Constants)
			return false;
		const uint64_t needMask = (1ull << 51u) - 1ull;
		if ((cParam.validMask & needMask) != needMask)
			return false;

		uint32_t w[51]{};
		std::memcpy(w, cParam.words.data(), sizeof(w));

		// Resolve descriptor tables 0..5
		D3D12_GPU_DESCRIPTOR_HANDLE tbl[6]{};
		for (UINT i = 0; i < 6; ++i)
		{
			if (hostRootState.params[i].kind != xefg_unet_chain::ComputeRootState::Kind::Table)
				return false;
			tbl[i] = hostRootState.params[i].table;
		}

		OpticalD3d12Policy::D3d12DescriptorInfo dFlow{}, dT8{}, dU0{}, dU[4]{}, dFrameA{}, dFrameB{}, dMotion{}, dDepth{}, dNoise{};
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[0], 0u, dFlow);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[0], 1u, dT8);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[0], 2u, dU0);
		for (uint32_t i = 0; i < 4u; ++i)
			xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[0], 3u + i, dU[i]);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[1], 0u, dFrameA);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[2], 0u, dFrameB);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[3], 0u, dMotion);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[4], 0u, dDepth);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, tbl[5], 4u, dNoise);

		VulkanPolicy::OpticalWarpInputs wIn{};
		wIn.x = x; wIn.y = y; wIn.z = z;
		wIn.w = w; wIn.pushWords = 51u;
		wIn.flow = OpticalD3d12Policy::ToOpticalResourceDesc(dFlow);
		wIn.frameA = OpticalD3d12Policy::ToOpticalResourceDesc(dFrameA);
		wIn.frameB = OpticalD3d12Policy::ToOpticalResourceDesc(dFrameB);
		wIn.u0 = OpticalD3d12Policy::ToOpticalResourceDesc(dU0);
		for (int i = 0; i < 4; ++i) {
			wIn.u[i] = OpticalD3d12Policy::ToOpticalResourceDesc(dU[i]);
			// XeFG's own images even when it did not place them in a heap (committed)
			wIn.u[i].external = dU[i].resource == dFrameA.resource || dU[i].resource == dFrameB.resource;
		}

		const bool mapReady = gRt.enabled ? EnsureMapBuffers(gRt.device, w[12], w[13]) : true;
		VulkanPolicy::OpticalMotionMapInputs mIn{};
		mIn.w = w; mIn.pushWords = 51u;
		mIn.pipelinesReady = gRt.enabled ? gRt.psosReady.load(std::memory_order_acquire) : true;
		mIn.mapImagesReady = mapReady;
		mIn.motion = OpticalD3d12Policy::ToOpticalResourceDesc(dMotion);
		mIn.depth = OpticalD3d12Policy::ToOpticalResourceDesc(dDepth);
		mIn.noise = OpticalD3d12Policy::ToOpticalResourceDesc(dNoise);
		mIn.proj = OpticalD3d12Policy::ToOpticalResourceDesc(dT8);

		const bool srcAliased = xefg_provider_desc::HasPlacedOverlap(dFlow.resource) ||
		                        xefg_provider_desc::HasPlacedOverlap(dNoise.resource) ||
		                        xefg_provider_desc::HasPlacedOverlap(dT8.resource);

		// Probe-only path (Spec §3.5)
		if (gRt.probeActive && !gRt.enabled)
		{
			const auto wr = VulkanPolicy::CheckOpticalWarp(wIn);
			const auto mr = VulkanPolicy::CheckMotionMap(mIn);
			gRt.probeWarpStatus = wr.reason;
			gRt.probeMapStatus = mr.reason;
			gRt.probeFmt = dFrameA.viewFormat;
			gRt.probeW = w[38];
			gRt.probeH = w[39];
			gRt.probePlacedOverlap = srcAliased;
			gRt.probeBetween = 0;
			gRt.probeSrcTrans = 0;
			gRt.probeAliasing = 0;
			gRt.probeHeapChanged = false;
			gRt.probeArmed = true;
			gRt.armedFlow = dFlow; gRt.armedFrameA = dFrameA; gRt.armedFrameB = dFrameB;
			gRt.armedMotion = dMotion; gRt.armedNoise = dNoise;
			for (int i = 0; i < 4; ++i) gRt.armedWarpU[i] = dU[i];
			return false;
		}

		if (!gRt.enabled)
			return false;

		// DX-C: notify ColumnSplatTracker before W1d OnWarp so preAcquiredSlot is reused.
		D3d12ColumnPolicy::WarpSplatAction colWarpAct{};
		if (NeedsColumnSplatLocked())
		{
			const D3d12ColumnPolicy::SplatBufferKey t8Key{ dT8.resource, dT8.byteOffset };
			colWarpAct = gRt.colTracker.OnWarp(t8Key, w[16], w[17]);
			if (colWarpAct.staleSplatTripped && !gRt.execSplatStaleTrippedLogged)
			{
				gRt.execSplatStaleTrippedLogged = true;
				EmitLog("column_splat_d3d12", R"({"state":"off","reason":"stale_splat"})");
			}
			else if (gRt.colTracker.GetLearnState() == D3d12ColumnPolicy::LearnState::Disabled && !gRt.loggedColOff)
			{
				gRt.loggedColOff = true;
				EmitLog("column_splat_d3d12",
					std::string(R"({"state":"off","reason":")") + gRt.colTracker.LearnReason() + R"("})");
			}
		}

		const bool compiling = gRt.psosCompiling.load(std::memory_order_acquire) || !gRt.psosReady.load(std::memory_order_acquire);
		const uint32_t preSlot = colWarpAct.useColumnsMotionMap ? colWarpAct.slot : ~0u;
		const auto act = gRt.sm.OnWarp(wIn, mIn, gRt.execCompletedFence, compiling, srcAliased, preSlot);
		if (!act.emitIndirect)
		{
			if (NeedsColumnSplatLocked())
				gRt.colTracker.OnOpticalAbandon();
			LogSkipOnce(act.skipReason);
			return false;
		}

		// Sync all 11 slot triplets (preserves Clear/Splat triplets if preAcquiredSlot was used).
		const uint64_t slotOffset = uint64_t(act.slot) * kSlotStrideBytes;
		uint8_t* slotBase = gRt.uploadPtr + slotOffset;
		SyncAllSlotTriplets(act.slot);

		uint32_t cbMotion[64]{};
		uint32_t cbWarp[64]{};
		OpticalD3d12Policy::PackD3d12MotionMapCbv(w, cbMotion);
		OpticalD3d12Policy::PackD3d12WarpMapCbv(w, cbWarp);
		std::memcpy(slotBase + kOffCbvWarp, cbMotion, sizeof(cbMotion));
		std::memcpy(slotBase + kOffCbvWarpMap, cbWarp, sizeof(cbWarp));

		std::memcpy(gRt.armedWarpWords, w, sizeof(w));
		for (UINT i = 0; i < 6; ++i) gRt.armedWarpTables[i] = tbl[i];
		for (int i = 0; i < 4; ++i) gRt.armedWarpU[i] = dU[i];
		gRt.armedFlow = dFlow; gRt.armedFrameA = dFrameA; gRt.armedFrameB = dFrameB;
		gRt.armedMotion = dMotion; gRt.armedNoise = dNoise;

		const D3D12_GPU_VIRTUAL_ADDRESS ringGpu = gRt.uploadRing->GetGPUVirtualAddress() + slotOffset;
		const D3D12_GPU_VIRTUAL_ADDRESS map0Gpu = gRt.map0->GetGPUVirtualAddress();
		const D3D12_GPU_VIRTUAL_ADDRESS map1Gpu = gRt.map1->GetGPUVirtualAddress();

		const bool useColsMap = colWarpAct.useColumnsMotionMap &&
		                        gRt.warp2Rs && gRt.psoMotionMapColumns && gRt.cols && gRt.dummyBuf;

		if (useColsMap)
		{
			// Spec §4.3: UAV barrier on cols + map0/map1, bind warp2Rs + D12MotionMapColumns.
			EmitColsUavBarrier(list, cb);
			EmitMapUavBarrier(list, cb);
			cb.setRootSig(list, gRt.warp2Rs.Get());
			for (UINT i = 0; i < 6; ++i) cb.setRootTable(list, i, tbl[i]);
			cb.setRootCbv(list, 6, ringGpu + kOffCbvWarp);
			cb.setRootUav(list, 7, map0Gpu);
			cb.setRootUav(list, 8, map1Gpu);
			cb.setRootUav(list, 9, gRt.cols->GetGPUVirtualAddress());
			const D3D12_GPU_VIRTUAL_ADDRESS dummyGpu = gRt.dummyBuf->GetGPUVirtualAddress();
			for (UINT u = 10u; u <= 20u; ++u) cb.setRootUav(list, u, dummyGpu);
			cb.setPso(list, gRt.psoMotionMapColumns.Get());
			cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
				slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::Map),
				nullptr, 0u);

			// warpNew keeps stock warpRs (Spec §4.3)
			EmitMapUavBarrier(list, cb);
			cb.setRootSig(list, gRt.warpRs.Get());
			for (UINT i = 0; i < 6; ++i) cb.setRootTable(list, i, tbl[i]);
			cb.setRootCbv(list, 6, ringGpu + kOffCbvWarpMap);
			cb.setRootUav(list, 7, map0Gpu);
			cb.setRootUav(list, 8, map1Gpu);
			cb.setPso(list, act.hdr ? gRt.psoWarpMapHdr.Get() : gRt.psoWarpMap.Get());
			cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
				slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::WarpNew),
				nullptr, 0u);
		}
		else
		{
			// Exact W1d 86eb7b4 emission order
			EmitMapUavBarrier(list, cb);
			cb.setRootSig(list, gRt.warpRs.Get());
			for (UINT i = 0; i < 6; ++i) cb.setRootTable(list, i, tbl[i]);
			cb.setRootCbv(list, 6, ringGpu + kOffCbvWarp);
			cb.setRootUav(list, 7, map0Gpu);
			cb.setRootUav(list, 8, map1Gpu);
			cb.setPso(list, gRt.psoMotionMap.Get());
			cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
				slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::Map),
				nullptr, 0u);

			EmitMapUavBarrier(list, cb);
			cb.setRootCbv(list, 6, ringGpu + kOffCbvWarpMap);
			cb.setPso(list, act.hdr ? gRt.psoWarpMapHdr.Get() : gRt.psoWarpMap.Get());
			cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
				slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::WarpNew),
				nullptr, 0u);
		}

		// Restore host root state (all 51 words!) + stock/W1b warp PSO and emit warpOld via ExecuteIndirect
		ReplayRootState(list, cb, hostRootState);
		cb.setPso(list, currentPso);
		cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(),
			slotOffset + kOffArgsBase + OpticalD3d12Policy::SlotTripletByteOffset(OpticalD3d12Policy::SlotTriplet::WarpOld),
			nullptr, 0u);
		return true;
	}

	if (tag == kPsoTagCompose)
	{
		// Composition has 8 descriptor tables (0..7) and 18 root constants at param 8
		const auto& cParam = hostRootState.params[8];
		if (cParam.kind != xefg_unet_chain::ComputeRootState::Kind::Constants)
			return false;
		const uint64_t needC = (1ull << 18u) - 1ull;
		if ((cParam.validMask & needC) != needC)
			return false;

		uint32_t c[18]{};
		std::memcpy(c, cParam.words.data(), sizeof(c));
		D3D12_GPU_DESCRIPTOR_HANDLE cTbl[8]{};
		for (UINT i = 0; i < 8; ++i)
		{
			if (hostRootState.params[i].kind != xefg_unet_chain::ComputeRootState::Kind::Table)
				return false;
			cTbl[i] = hostRootState.params[i].table;
		}

		OpticalD3d12Policy::D3d12DescriptorInfo dCompT[4]{}, dOutU0{}, dT0{};
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, cTbl[0], 0u, dT0);
		for (uint32_t i = 0; i < 4u; ++i)
			xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, cTbl[0], 1u + i, dCompT[i]);
		xefg_provider_desc::ResolveGpuHandle(gRt.device, heap, cTbl[2], 0u, dOutU0);

		VulkanPolicy::OpticalComposeInputs cIn{};
		cIn.x = x; cIn.y = y; cIn.z = z;
		cIn.c = c; cIn.pushWords = 18u;
		cIn.warpW = gRt.armedWarpWords[38];
		cIn.warpH = gRt.armedWarpWords[39];
		for (int i = 0; i < 4; ++i)
		{
			cIn.warpU[i] = OpticalD3d12Policy::ToOpticalResourceDesc(gRt.armedWarpU[i]);
			cIn.compT[i] = OpticalD3d12Policy::ToOpticalResourceDesc(dCompT[i]);
		}
		cIn.outU0 = OpticalD3d12Policy::ToOpticalResourceDesc(dOutU0);
		cIn.flow = OpticalD3d12Policy::ToOpticalResourceDesc(gRt.armedFlow);
		cIn.frameA = OpticalD3d12Policy::ToOpticalResourceDesc(gRt.armedFrameA);
		cIn.frameB = OpticalD3d12Policy::ToOpticalResourceDesc(gRt.armedFrameB);
		cIn.motion = OpticalD3d12Policy::ToOpticalResourceDesc(gRt.armedMotion);
		cIn.noise = OpticalD3d12Policy::ToOpticalResourceDesc(gRt.armedNoise);
		cIn.useMap = true;
		cIn.otherBindingsValid = true;

		// Probe-only output (Spec §3.5: max 8 lines per context)
		if (gRt.probeActive && !gRt.enabled)
		{
			if (gRt.probeArmed)
			{
				auto& cnt = gRt.probeLines[gRt.execContextKey];
				if (cnt < OpticalD3d12Policy::kOpticalD3d12ProbeMaxLinesPerContext)
				{
					++cnt;
					cIn.t0WrittenInWindow = true;
					const auto cr = VulkanPolicy::CheckOpticalComposition(cIn);
					const char* listType = (list->GetType() == D3D12_COMMAND_LIST_TYPE_COMPUTE) ? "compute" : "direct";
					char buf[512]{};
					std::snprintf(buf, sizeof(buf),
						R"({"warp":"%s","map":"%s","compose":"%s","fmt":%u,"w":%u,"h":%u,"between":%u,"src_transitions":%u,"aliasing":%u,"heap_changed":%u,"placed_overlap":%u,"route":"%s","list":"%s"})",
						gRt.probeWarpStatus.c_str(), gRt.probeMapStatus.c_str(), cr.reason,
						dOutU0.viewFormat, gRt.probeW, gRt.probeH,
						gRt.probeBetween, gRt.probeSrcTrans, gRt.probeAliasing,
						gRt.probeHeapChanged ? 1u : 0u, gRt.probePlacedOverlap ? 1u : 0u,
						gRt.routeName.c_str(), listType);
					EmitLog("optical_d3d12_probe", buf);
				}
				gRt.probeArmed = false;
			}
			return false;
		}

		if (!gRt.enabled)
			return false;

		const auto act = gRt.sm.OnCompose(cIn, dT0.resource);
		if (!act.emitNewCompose)
		{
			if (NeedsColumnSplatLocked())
				gRt.colTracker.OnOpticalAbandon();
			LogSkipOnce(act.skipReason);
			return false;
		}

		// Spec §4.5 step 3 exact order:
		// 1. Write compose CBV
		const uint64_t slotOffset = uint64_t(act.slot) * kSlotStrideBytes;
		uint8_t* slotBase = gRt.uploadPtr + slotOffset;
		uint32_t cbComp[64]{};
		OpticalD3d12Policy::PackD3d12ComposeMapCbv(c, gRt.armedWarpWords, cbComp);
		std::memcpy(slotBase + kOffCbvCompose, cbComp, sizeof(cbComp));

		// 2. Bind compose root sig, 13 tables, CBV, root UAVs, PSO (Spec §4.3 D12SharpQuads)
		const D3D12_GPU_VIRTUAL_ADDRESS ringGpu = gRt.uploadRing->GetGPUVirtualAddress() + slotOffset;
		const bool sharpWant = gRt.sharpMotionEnabled && !gRt.latchedSharpSuspend && !gRt.latchedForceDisableSharp;
		const bool sharpReady = sharpWant && gRt.sharpPsosReady.load(std::memory_order_acquire) &&
		                        gRt.compose2Rs && gRt.psoSharpQuads && gRt.cols && gRt.dummyBuf;
		const bool useSharpQuads = act.useQuads && sharpReady && gRt.colTracker.IsBound();

		if (useSharpQuads)
		{
			cb.setRootSig(list, gRt.compose2Rs.Get());
			for (UINT i = 0; i < 8; ++i) cb.setRootTable(list, i, cTbl[i]);
			cb.setRootTable(list, 8, gRt.armedWarpTables[0]);  // t17 flow
			cb.setRootTable(list, 9, gRt.armedWarpTables[1]);  // t20 frame A
			cb.setRootTable(list, 10, gRt.armedWarpTables[2]); // t21 frame B
			cb.setRootTable(list, 11, gRt.armedWarpTables[3]); // t29 motion
			cb.setRootTable(list, 12, gRt.armedWarpTables[5]); // t31 noise (offset 4)
			cb.setRootCbv(list, 13, ringGpu + kOffCbvCompose);
			cb.setRootUav(list, 14, gRt.map0->GetGPUVirtualAddress());
			cb.setRootUav(list, 15, gRt.map1->GetGPUVirtualAddress());
			cb.setRootUav(list, 16, gRt.cols->GetGPUVirtualAddress());
			const D3D12_GPU_VIRTUAL_ADDRESS dummyGpu = gRt.dummyBuf->GetGPUVirtualAddress();
			for (UINT u = 17u; u <= 21u; ++u) cb.setRootUav(list, u, dummyGpu);
			cb.setPso(list, gRt.psoSharpQuads.Get());

			EmitColsUavBarrier(list, cb);
			EmitMapUavBarrier(list, cb);
			cb.dispatch(list, act.composeArgs.x, act.composeArgs.y, act.composeArgs.z);
			++gRt.sharpColumnsCount;
			gRt.sharpLastReason = "ok";
		}
		else
		{
			if (gRt.sharpMotionEnabled)
			{
				++gRt.sharpPlainCount;
				if (!act.useQuads)
				{
					gRt.sharpLastReason = "not_quads";
					if (!gRt.loggedSharpNotQuads)
					{
						gRt.loggedSharpNotQuads = true;
						EmitLog("sharp_motion", R"({"state":"off","reason":"not_quads"})");
					}
				}
				else if (sharpReady && !gRt.colTracker.IsBound())
				{
					gRt.sharpLastReason = "sharp_no_columns";
					if (!gRt.loggedSharpNoColumns)
					{
						gRt.loggedSharpNoColumns = true;
						EmitLog("sharp_motion", R"({"state":"off","reason":"sharp_no_columns"})");
					}
				}
			}
			cb.setRootSig(list, gRt.composeRs.Get());
			for (UINT i = 0; i < 8; ++i) cb.setRootTable(list, i, cTbl[i]);
			cb.setRootTable(list, 8, gRt.armedWarpTables[0]);  // t17 flow
			cb.setRootTable(list, 9, gRt.armedWarpTables[1]);  // t20 frame A
			cb.setRootTable(list, 10, gRt.armedWarpTables[2]); // t21 frame B
			cb.setRootTable(list, 11, gRt.armedWarpTables[3]); // t29 motion
			cb.setRootTable(list, 12, gRt.armedWarpTables[5]); // t31 noise (offset 4)
			cb.setRootCbv(list, 13, ringGpu + kOffCbvCompose);
			cb.setRootUav(list, 14, gRt.map0->GetGPUVirtualAddress());
			cb.setRootUav(list, 15, gRt.map1->GetGPUVirtualAddress());
			cb.setPso(list, act.useQuads ? gRt.psoComposeQuads.Get() : gRt.psoComposeMap.Get());

			// 3. UAV barrier(map0, map1) + Dispatch new composition
			EmitMapUavBarrier(list, cb);
			cb.dispatch(list, act.composeArgs.x, act.composeArgs.y, act.composeArgs.z);
		}

		// 4. ONLY AFTER new composition dispatch: patch slot triplets (map/warpNew/warpOld + Clear/Splat)
		gRt.sm.CommitAfterNewComposeDispatch(act.useQuads);
		if (NeedsColumnSplatLocked())
			gRt.colTracker.OnOpticalCommit(gRt.sm.MutableRing());
		SyncAllSlotTriplets(act.slot);

		// W16 lesson: re-arm crash latch on first Execute commit (cleared after 600 commits or clean exit).
		if (!gRt.latchArmed && !gRt.latchCleared)
			ArmCrashLatchLocked();

		// 5. Restore host root state & stock composition PSO
		ReplayRootState(list, cb, hostRootState);
		cb.setPso(list, currentPso);
		return true;
	}

	return false;
}

#endif // _WIN32 || XEFG_LINUX_SYNTAX_CHECK

} // namespace xefg_optical_d3d12
