// SPDX-License-Identifier: GPL-3.0-or-later
#include "OpticalD3d12.h"
#include "ProviderDescriptors.h"
#include "CrashLatchPolicy.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <Windows.h>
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
	// PrivateData GUID attached to recognized warp (4d0dee8a) and composition (efc1536e) PSOs.
	constexpr GUID kOpticalPsoTagGuid = {0x9d4e72a1, 0x5c38, 0x4b91, {0xa2, 0x17, 0x6f, 0x3b, 0x8e, 0x44, 0x19, 0xd1}};
	constexpr uint32_t kPsoTagWarp = 1u;
	constexpr uint32_t kPsoTagCompose = 2u;
	constexpr SIZE_T kWarpBytecodeSize = 42068u;
	constexpr SIZE_T kComposeBytecodeSize = 6108u;

	constexpr uint32_t kSlotStrideBytes = 1024u; // 3*12 dispatch args + 2*256 CBVs (256B aligned)
	constexpr uint32_t kOffArgsMap = 0u;
	constexpr uint32_t kOffArgsWarpNew = 12u;
	constexpr uint32_t kOffArgsWarpOld = 24u;
	constexpr uint32_t kOffCbvWarp = 256u;
	constexpr uint32_t kOffCbvCompose = 512u;

	std::atomic<LogFunction> gLog{nullptr};
	std::atomic<bool> gMeasureSuspended{false};
	thread_local bool gInternalPsoCreate = false;
	thread_local bool gInternalBarrier = false;

	void EmitLog(const char* stage, const std::string& fields) noexcept
	{
		if (const auto fn = gLog.load(std::memory_order_acquire))
			fn(stage, fields);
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

	// Minimal SHA-256 for verifying D12*.dxil against manifest.json and tagging PSOs.
	std::string Sha256Hex(const uint8_t* data, size_t len) noexcept
	{
		static constexpr uint32_t kK[64] = {
			0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
			0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
			0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
			0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
			0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
			0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
			0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
			0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
		};
		auto rotr = [](uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); };
		uint32_t h[8] = {
			0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
		};
		const uint64_t bitLen = static_cast<uint64_t>(len) * 8ull;
		const size_t padLen = ((len + 9u + 63u) / 64u) * 64u;
		std::vector<uint8_t> buf(padLen, 0u);
		if (len > 0u) std::memcpy(buf.data(), data, len);
		buf[len] = 0x80u;
		for (int i = 0; i < 8; ++i)
			buf[padLen - 1u - i] = static_cast<uint8_t>((bitLen >> (i * 8)) & 0xFFu);

		for (size_t off = 0; off < padLen; off += 64u)
		{
			uint32_t w[64]{};
			for (int i = 0; i < 16; ++i)
			{
				w[i] = (uint32_t(buf[off + i * 4]) << 24) | (uint32_t(buf[off + i * 4 + 1]) << 16) |
				       (uint32_t(buf[off + i * 4 + 2]) << 8) | uint32_t(buf[off + i * 4 + 3]);
			}
			for (int i = 16; i < 64; ++i)
			{
				const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
				const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
				w[i] = w[i - 16] + s0 + w[i - 7] + s1;
			}
			uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
			for (int i = 0; i < 64; ++i)
			{
				const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
				const uint32_t ch = (e & f) ^ ((~e) & g);
				const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
				const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
				const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
				const uint32_t t2 = S0 + maj;
				hh = g; g = f; f = e; e = d + t1;
				d = c; c = b; b = a; a = t1 + t2;
			}
			h[0] += a; h[1] += b; h[2] += c; h[3] += d;
			h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
		}
		char hex[65]{};
		for (int i = 0; i < 8; ++i)
			std::snprintf(hex + i * 8, 9, "%08x", h[i]);
		return std::string(hex, 64);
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
		std::vector<uint8_t> motionMap;
		std::vector<uint8_t> warpMap;
		std::vector<uint8_t> warpMapHdr;
		std::vector<uint8_t> composeMap;
		std::vector<uint8_t> composeQuads;
		bool valid = false;
		bool verified = false;
	};

	struct RuntimeState
	{
		std::mutex mutex;
		bool configured = false;
		bool deviceInitialized = false;
		bool iniEnabled = false;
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

		ComPtr<ID3D12Resource> uploadRing;
		uint8_t* uploadPtr = nullptr;
		ComPtr<ID3D12Resource> map0;
		ComPtr<ID3D12Resource> map1;
		uint64_t map0Bytes = 0;
		uint64_t map1Bytes = 0;
		std::vector<ComPtr<ID3D12Resource>> retiredMaps;

		OpticalD3d12Policy::OpticalD3d12StateMachine sm{};
		std::unordered_set<std::string> loggedSkipReasons;
		uint64_t lastStatsWarp = 0;
		bool latchedSuspend = false;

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

	RuntimeState gRt;

	void LogSkipOnce(const char* reason) noexcept
	{
		if (!reason || std::strcmp(reason, "ok") == 0)
			return;
		if (gRt.loggedSkipReasons.insert(reason).second)
		{
			EmitLog("optical_compose_d3d12_skip", std::string(R"({"reason":")") + reason + R"("})");
		}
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
			return actualSha == expectedSha;
		};

		if (!loadOne("D12MotionMap", "D12MotionMap.dxil", out.motionMap)) return false;
		if (!loadOne("D12WarpMap", "D12WarpMap.dxil", out.warpMap)) return false;
		if (!loadOne("D12WarpMapHdr", "D12WarpMapHdr.dxil", out.warpMapHdr)) return false;
		if (!loadOne("D12ComposeMap", "D12ComposeMap.dxil", out.composeMap)) return false;
		if (!loadOne("D12ComposeQuads", "D12ComposeQuads.dxil", out.composeQuads)) return false;
		out.valid = true;
		return true;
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

		auto makeDefaultUavBuf = [&](uint64_t bytes, ComPtr<ID3D12Resource>& out) -> bool {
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
		};

		ComPtr<ID3D12Resource> n0, n1;
		if (!makeDefaultUavBuf(need0, n0) || !makeDefaultUavBuf(need1, n1))
			return false;
		if (gRt.map0) gRt.retiredMaps.push_back(std::move(gRt.map0));
		if (gRt.map1) gRt.retiredMaps.push_back(std::move(gRt.map1));
		gRt.map0 = std::move(n0);
		gRt.map1 = std::move(n1);
		gRt.map0Bytes = need0;
		gRt.map1Bytes = need1;
		return true;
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

		std::lock_guard lock(gRt.mutex);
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
		}
		else
		{
			gRt.enabled = false;
			gRt.gateReason = "pso_create_failed";
			EmitLog("optical_compose_d3d12", R"({"state":"off","reason":"pso_create_failed"})");
		}
		gRt.psosCompiling.store(false, std::memory_order_release);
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
	const std::filesystem::path& latchDir) noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	gRt.configured = true;
	gRt.iniEnabled = iniEnabled;
	gRt.isVulkanRoute = isVulkanRoute;
	gRt.isXmxPort = isXmxPort;
	gRt.deltaFgDir = deltaFgDir;
	gRt.latchPath = latchDir / "optical_compose_d3d12_crash_latch.txt";
	gRt.probeActive = xefg_provider_desc::ProbeEnvEnabled();
	LoadShaderBlobs(deltaFgDir, gRt.blobs);
#else
	(void)iniEnabled; (void)isVulkanRoute; (void)isXmxPort; (void)deltaFgDir; (void)latchDir;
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
	s.reason = gRt.gateReason;
	s.lastReason = gRt.sm.LastReason();
#endif
	return s;
}

bool IsEnabledOrProbe() noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	return gRt.enabled || gRt.probeActive;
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

void OnCleanShutdown(bool deviceLost) noexcept
{
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
	std::lock_guard lock(gRt.mutex);
	if (gRt.latchArmed && !gRt.latchCleared && !deviceLost)
	{
		std::error_code ec; std::filesystem::remove(gRt.latchPath, ec); gRt.crashLatch.Reset();
		gRt.latchCleared = true;
	}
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
	if (!gRt.latchPath.empty())
	{
		xefg_crash_latch::CrashLatchRecord stored{};
		if (std::ifstream in(gRt.latchPath); in)
		{
			std::ostringstream ss;
			ss << in.rdbuf();
			stored = xefg_crash_latch::ParseCrashLatch(ss.str());
		}
		xefg_crash_latch::CrashLatchKey key{};
		key.vendorId = vendorId;
		const auto decLatch = gRt.crashLatch.Begin(stored, key, /*force=*/false);
		latched = (decLatch == xefg_crash_latch::CrashLatchDecision::LatchedOff);
	}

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

	// Spec §3.2: install descriptor/placed hooks ONLY when W1d or probe is enabled at startup.
	if (gRt.enabled || gRt.probeActive)
	{
		if (!xefg_provider_desc::InstallDeviceHooks(device, gRt.enabled, gRt.probeActive))
		{
			if (gRt.enabled)
			{
				gRt.enabled = false;
				gRt.gateReason = "hook_failed";
				EmitLog("optical_compose_d3d12", R"({"state":"off","reason":"hook_failed"})");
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
		gRt.enabled = false;
		gRt.gateReason = "init_failed";
		EmitLog("optical_compose_d3d12", R"({"state":"off","reason":"init_failed"})");
		return;
	}

	gRt.psosCompiling.store(true, std::memory_order_release);
	std::thread([device]() { BuildPsosWorker(device); }).detach();
}

void TagProviderComputePso(ID3D12PipelineState* pso, const void* bytecode, SIZE_T bytecodeBytes) noexcept
{
	if (!pso || !bytecode || IsInternalPsoCreation())
		return;
	if (bytecodeBytes != kWarpBytecodeSize && bytecodeBytes != kComposeBytecodeSize)
		return;
	const std::string sha = Sha256Hex(static_cast<const uint8_t*>(bytecode), bytecodeBytes);
	uint32_t tag = 0u;
	if (bytecodeBytes == kWarpBytecodeSize && sha.rfind("4d0dee8a", 0) == 0)
		tag = kPsoTagWarp;
	else if (bytecodeBytes == kComposeBytecodeSize && sha.rfind("efc1536e", 0) == 0)
		tag = kPsoTagCompose;
	if (tag != 0u)
		pso->SetPrivateData(kOpticalPsoTagGuid, sizeof(tag), &tag);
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
	gRt.execContextKey = contextKey;
	const uint64_t seq = ++gRt.execSeq;
	gRt.execCompletedFence = (completedFence != 0) ? completedFence : (seq > 16ull ? seq - 16ull : 0ull);
	gRt.fallbackHeap = fallbackHeap;
	gRt.boundHeap = fallbackHeap;
	gRt.routeName = routeName ? routeName : "stock";

	// Spec §5: M1 suspend flag is read at Begin on real-frame boundaries only (frameIndex == 0).
	if (frameIndex == 0u)
		gRt.latchedSuspend = gMeasureSuspended.load(std::memory_order_acquire);

	if (gRt.enabled && !gRt.latchArmed && !gRt.latchPath.empty() && gRt.psosReady.load(std::memory_order_acquire))
	{
		const auto& rec = gRt.crashLatch.Arm();
		if (std::ofstream out(gRt.latchPath, std::ios::trunc); out)
			out << xefg_crash_latch::FormatCrashLatch(rec);
		gRt.latchArmed = true;
	}

	gRt.sm.BeginExecute(gRt.latchedSuspend, reinterpret_cast<uint64_t>(gRt.boundHeap));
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

	if (gRt.enabled && gRt.latchArmed && !gRt.latchCleared &&
	    gRt.sm.CommittedCount() >= OpticalD3d12Policy::kOpticalD3d12CrashLatchClearCommits)
	{
		std::error_code ec; std::filesystem::remove(gRt.latchPath, ec); gRt.crashLatch.Reset();
		gRt.latchCleared = true;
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
		}
		else if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_UAV)
		{
			gRt.sm.OnBarrierUav(reinterpret_cast<uint64_t>(b.UAV.pResource), false);
		}
		else if (b.Type == D3D12_RESOURCE_BARRIER_TYPE_ALIASING)
		{
			if (gRt.probeArmed) ++gRt.probeAliasing;
			gRt.sm.OnBarrierAliasing(false);
		}
	}
}

void OnResetOrClearOrBundle(ID3D12GraphicsCommandList* /*list*/) noexcept
{
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive) return;
	gRt.sm.OnResetOrClearOrBundle();
	gRt.probeArmed = false;
}

bool OnDispatch(
	ID3D12GraphicsCommandList* list,
	const CmdListCallbacks& cb,
	ID3D12PipelineState* currentPso,
	const xefg_unet_chain::ComputeRootState& hostRootState,
	UINT x, UINT y, UINT z) noexcept
{
	if (!list || !currentPso)
		return false;
	std::lock_guard lock(gRt.mutex);
	if (!gRt.enabled && !gRt.probeActive)
		return false;

	const uint32_t tag = QueryPsoTag(currentPso);
	if (tag == 0u)
	{
		if (gRt.probeArmed) ++gRt.probeBetween;
		return false;
	}

	ID3D12DescriptorHeap* heap = gRt.boundHeap ? gRt.boundHeap : gRt.fallbackHeap;
	if (!heap || !gRt.device)
		return false;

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
		for (int i = 0; i < 4; ++i) wIn.u[i] = OpticalD3d12Policy::ToOpticalResourceDesc(dU[i]);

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

		const bool compiling = gRt.psosCompiling.load(std::memory_order_acquire) || !gRt.psosReady.load(std::memory_order_acquire);
		const auto act = gRt.sm.OnWarp(wIn, mIn, gRt.execCompletedFence, compiling, srcAliased);
		if (!act.emitIndirect)
		{
			LogSkipOnce(act.skipReason);
			return false;
		}

		// Populate upload ring slot: initial args (map=0, warpNew=0, warpOld=real) and CBVs
		const uint64_t slotOffset = uint64_t(act.slot) * kSlotStrideBytes;
		uint8_t* slotBase = gRt.uploadPtr + slotOffset;
		D3D12_DISPATCH_ARGUMENTS initArgs[3] = {
			{0u, 0u, 0u},
			{0u, 0u, 0u},
			{act.warpOldArgs.x, act.warpOldArgs.y, act.warpOldArgs.z}
		};
		std::memcpy(slotBase + kOffArgsMap, initArgs, sizeof(initArgs));

		uint32_t cbMotion[64]{};
		uint32_t cbWarp[64]{};
		OpticalD3d12Policy::PackD3d12MotionMapCbv(w, cbMotion);
		OpticalD3d12Policy::PackD3d12WarpMapCbv(w, cbWarp);
		std::memcpy(slotBase + kOffCbvWarp, cbMotion, sizeof(cbMotion));
		// Store warp CBV right after compose CBV? Use 768 offset for WarpMap CBV (slot stride is 1024 B!)
		constexpr uint32_t kOffCbvWarpMap = 768u;
		std::memcpy(slotBase + kOffCbvWarpMap, cbWarp, sizeof(cbWarp));

		std::memcpy(gRt.armedWarpWords, w, sizeof(w));
		for (UINT i = 0; i < 6; ++i) gRt.armedWarpTables[i] = tbl[i];
		for (int i = 0; i < 4; ++i) gRt.armedWarpU[i] = dU[i];
		gRt.armedFlow = dFlow; gRt.armedFrameA = dFrameA; gRt.armedFrameB = dFrameB;
		gRt.armedMotion = dMotion; gRt.armedNoise = dNoise;

		const D3D12_GPU_VIRTUAL_ADDRESS ringGpu = gRt.uploadRing->GetGPUVirtualAddress() + slotOffset;
		const D3D12_GPU_VIRTUAL_ADDRESS map0Gpu = gRt.map0->GetGPUVirtualAddress();
		const D3D12_GPU_VIRTUAL_ADDRESS map1Gpu = gRt.map1->GetGPUVirtualAddress();

		// Spec §4.3 step 5 exact emission order:
		EmitMapUavBarrier(list, cb);
		cb.setRootSig(list, gRt.warpRs.Get());
		for (UINT i = 0; i < 6; ++i) cb.setRootTable(list, i, tbl[i]);
		cb.setRootCbv(list, 6, ringGpu + kOffCbvWarp);
		cb.setRootUav(list, 7, map0Gpu);
		cb.setRootUav(list, 8, map1Gpu);
		cb.setPso(list, gRt.psoMotionMap.Get());
		cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(), slotOffset + kOffArgsMap, nullptr, 0u);

		EmitMapUavBarrier(list, cb);
		cb.setRootCbv(list, 6, ringGpu + kOffCbvWarpMap);
		cb.setPso(list, act.hdr ? gRt.psoWarpMapHdr.Get() : gRt.psoWarpMap.Get());
		cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(), slotOffset + kOffArgsWarpNew, nullptr, 0u);

		// Restore host root state (all 51 words!) + stock/W1b warp PSO and emit warpOld via ExecuteIndirect
		ReplayRootState(list, cb, hostRootState);
		cb.setPso(list, currentPso);
		cb.executeIndirect(list, gRt.dispatchSig.Get(), 1u, gRt.uploadRing.Get(), slotOffset + kOffArgsWarpOld, nullptr, 0u);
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

		OpticalD3d12Policy::D3d12DescriptorInfo dCompT[4]{}, dOutU0{};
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

		const auto act = gRt.sm.OnCompose(cIn);
		if (!act.emitNewCompose)
		{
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

		// 2. Bind compose root sig, 13 tables, CBV, 2 root UAVs, PSO
		const D3D12_GPU_VIRTUAL_ADDRESS ringGpu = gRt.uploadRing->GetGPUVirtualAddress() + slotOffset;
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

		// 4. ONLY AFTER new composition dispatch: patch slot (map=real, warpNew=real, warpOld=0)
		gRt.sm.CommitAfterNewComposeDispatch(act.useQuads);
		const auto& committedSlot = gRt.sm.Ring().Slot(act.slot);
		D3D12_DISPATCH_ARGUMENTS finalArgs[3] = {
			{committedSlot.map.x, committedSlot.map.y, committedSlot.map.z},
			{committedSlot.warpNew.x, committedSlot.warpNew.y, committedSlot.warpNew.z},
			{0u, 0u, 0u} // warpOld = 0
		};
		std::memcpy(slotBase + kOffArgsMap, finalArgs, sizeof(finalArgs));

		// 5. Restore host root state & stock composition PSO
		ReplayRootState(list, cb, hostRootState);
		cb.setPso(list, currentPso);
		return true;
	}

	return false;
}

#endif // _WIN32 || XEFG_LINUX_SYNTAX_CHECK

} // namespace xefg_optical_d3d12
