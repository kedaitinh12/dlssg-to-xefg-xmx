// SPDX-License-Identifier: GPL-3.0-or-later
//
// Phase 1 D3D12 runtime for DP4A Performance (model 18, Port/dot4 only, NO WaveMatrix / matrix cores).
// In v17r65, shaderPackReady stays false unless xefg_mfg_programs\dp4a_performance\manifest.txt is present
// (populated in v17r66); dispatches pass straight through to XeFG stock shaders while classifying the
// model-18 graph and logging dp4a_performance "matrix":"off".

#include "Dp4aPort.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <Windows.h>

#include <array>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace xefg_dp4a_perf
{
namespace
{
	std::atomic<LogFn> gLog{ nullptr };
	std::mutex gPsoMutex;

	struct ShaderRecord
	{
		ID3D12Device* device = nullptr;
		Model18Layer layer = Model18Layer::Unknown;
		PortPart part = PortPart::None;
		uint32_t clamp = 0u;
	};

	std::unordered_map<ID3D12PipelineState*, ShaderRecord> gKnownPsos;

	std::atomic<uint32_t> gPartsReadyMask{ 0u };
	std::atomic<uint32_t> gPartsSeenMask{ 0u };
	std::atomic<uint32_t> gPartsPortedMask{ 0u };
	std::atomic<bool> gActiveFlag{ false };
	std::atomic<bool> gLoggedActivation{ false };
	std::atomic<bool> gLoggedGraph{ false };

	struct RecordingState
	{
		ID3D12GraphicsCommandList* list = nullptr;
		bool active = false;
		ID3D12RootSignature* rootSignature = nullptr;
		ID3D12PipelineState* pso = nullptr;
		ShaderRecord current{};
		std::array<uint32_t, kPortPartCount> partDispatches{};
		uint32_t flowUpDispatches = 0u;
	};

	thread_local RecordingState gRec{};

	void EmitLog(const char* stage, const std::string& fields) noexcept
	{
		if (const auto fn = gLog.load(std::memory_order_acquire))
			fn(stage, fields);
	}

	bool EnvEqualsZero(const wchar_t* name) noexcept
	{
		wchar_t buf[32]{};
		const DWORD n = GetEnvironmentVariableW(name, buf, static_cast<DWORD>(std::size(buf)));
		if (n == 0u || n >= std::size(buf))
			return false;
		size_t start = 0u;
		while (start < n && (buf[start] == L' ' || buf[start] == L'\t'))
			++start;
		size_t end = n;
		while (end > start && (buf[end - 1u] == L' ' || buf[end - 1u] == L'\t'))
			--end;
		if (end == start + 1u && buf[start] == L'0')
			return true;
		return false;
	}

	bool ProbeShaderPackManifest() noexcept
	{
		HMODULE self = nullptr;
		if (!GetModuleHandleExW(
				GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				reinterpret_cast<LPCWSTR>(&ProbeShaderPackManifest), &self) || !self)
			return false;

		wchar_t pathBuf[MAX_PATH]{};
		const DWORD len = GetModuleFileNameW(self, pathBuf, MAX_PATH);
		if (len == 0u || len >= MAX_PATH)
			return false;

		std::wstring dir(pathBuf, len);
		const size_t slash = dir.find_last_of(L"\\/");
		if (slash == std::wstring::npos)
			return false;
		dir.resize(slash + 1u);
		const std::wstring manifest = dir + L"xefg_mfg_programs\\dp4a_performance\\manifest.txt";
		std::error_code ec;
		return std::filesystem::is_regular_file(std::filesystem::path(manifest), ec) && !ec;
	}
} // namespace

void SetLogFunction(LogFn fn) noexcept
{
	gLog.store(fn, std::memory_order_release);
}

bool IsDisabledByEnv() noexcept
{
	static const bool sDisabled = EnvEqualsZero(L"XEFG_DP4A_PERF") || EnvEqualsZero(L"DLSSG_TO_XEFG_PORT");
	return sDisabled;
}

bool IsShaderPackAvailable() noexcept
{
	static const bool sAvailable = ProbeShaderPackManifest();
	return sAvailable;
}

RuntimeStats GetStats() noexcept
{
	RuntimeStats s{};
	s.active = gActiveFlag.load(std::memory_order_acquire);
	s.matrixOff = true;
	s.shaderPackReady = IsShaderPackAvailable();
	s.partsReadyMask = gPartsReadyMask.load(std::memory_order_acquire);
	s.partsSeenMask = gPartsSeenMask.load(std::memory_order_acquire);
	s.partsPortedMask = gPartsPortedMask.load(std::memory_order_acquire);
	{
		std::lock_guard lock(gPsoMutex);
		s.knownPsoCount = static_cast<uint32_t>(gKnownPsos.size());
	}
	return s;
}

void OnCreateComputePipelineState(ID3D12Device* device, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, void* pso) noexcept
{
	if (!device || !desc || !pso || !desc->CS.pShaderBytecode || desc->CS.BytecodeLength == 0u)
		return;
	const size_t sz = desc->CS.BytecodeLength;
	if (!IsKnownModel18ShaderSize(sz))
		return;

	const uint64_t hash = Fnv1a64(desc->CS.pShaderBytecode, sz);
	const KnownModel18Shader* match = ClassifyModel18Shader(sz, hash);
	if (!match)
		return;

	try
	{
		std::lock_guard lock(gPsoMutex);
		if (gKnownPsos.size() >= 1024u)
			return;
		gKnownPsos[static_cast<ID3D12PipelineState*>(pso)] = ShaderRecord{
			device, match->layer, PartOf(match->layer), match->clamp
		};
	}
	catch (...)
	{
	}
}

void BeginRecording(ID3D12GraphicsCommandList* list, bool active) noexcept
{
	gRec = RecordingState{};
	if (!list || !active || IsDisabledByEnv())
		return;

	gRec.list = list;
	gRec.active = true;
	gActiveFlag.store(true, std::memory_order_release);

	if (!gLoggedActivation.exchange(true, std::memory_order_acq_rel))
	{
		RouteInput in{};
		in.requestedPath = kPathDp4aPerformance;
		in.envDisabled = false;
		in.shaderPackReady = IsShaderPackAvailable();
		const auto decision = ResolveRoute(in);
		EmitLog("dp4a_performance", FormatRouteLogFields(decision,
			gPartsReadyMask.load(std::memory_order_acquire),
			gPartsSeenMask.load(std::memory_order_acquire)));
	}
}

void EndRecording(xefgd_result_t result) noexcept
{
	if (!gRec.active)
		return;

	uint32_t seenMask = 0u;
	for (uint32_t i = 0; i < kPortPartCount; ++i)
	{
		if (gRec.partDispatches[i] > 0u)
			seenMask |= (1u << i);
	}
	if (seenMask != 0u)
		gPartsSeenMask.fetch_or(seenMask, std::memory_order_acq_rel);

	if (result == XEFGD_RESULT_SUCCESS && seenMask != 0u &&
		!gLoggedGraph.exchange(true, std::memory_order_acq_rel))
	{
		std::string fields;
		fields.reserve(160u);
		fields += "\"matrix\":\"off\",\"parts_seen\":";
		fields += std::to_string(seenMask);
		fields += ",\"coarse_dispatches\":";
		fields += std::to_string(gRec.partDispatches[0]);
		fields += ",\"refine_dispatches\":";
		fields += std::to_string(gRec.partDispatches[1]);
		fields += ",\"unet_dispatches\":";
		fields += std::to_string(gRec.partDispatches[2]);
		fields += ",\"flow_up_dispatches\":";
		fields += std::to_string(gRec.flowUpDispatches);
		EmitLog("dp4a_performance_graph", fields);
	}

	gRec = RecordingState{};
}

void OnSetPipelineState(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pso) noexcept
{
	if (!gRec.active || gRec.list != list)
		return;
	gRec.pso = pso;
	gRec.current = ShaderRecord{};
	if (!pso)
		return;
	std::lock_guard lock(gPsoMutex);
	if (const auto it = gKnownPsos.find(pso); it != gKnownPsos.end())
		gRec.current = it->second;
}

void OnSetRootSignature(ID3D12GraphicsCommandList* list, ID3D12RootSignature* rs) noexcept
{
	if (!gRec.active || gRec.list != list)
		return;
	gRec.rootSignature = rs;
}

void OnSetRootDescriptorTable(ID3D12GraphicsCommandList* list, UINT, D3D12_GPU_DESCRIPTOR_HANDLE) noexcept
{
	if (!gRec.active || gRec.list != list)
		return;
}

void OnSetRoot32BitConstant(ID3D12GraphicsCommandList* list, UINT, UINT, UINT) noexcept
{
	if (!gRec.active || gRec.list != list)
		return;
}

void OnSetRoot32BitConstants(ID3D12GraphicsCommandList* list, UINT, UINT, const void*, UINT) noexcept
{
	if (!gRec.active || gRec.list != list)
		return;
}

void OnSetRootVirtualAddress(ID3D12GraphicsCommandList* list, UINT, D3D12_GPU_VIRTUAL_ADDRESS) noexcept
{
	if (!gRec.active || gRec.list != list)
		return;
}

bool OnDispatch(ID3D12GraphicsCommandList* list, UINT, UINT, UINT) noexcept
{
	if (!gRec.active || gRec.list != list)
		return false;

	if (gRec.current.layer == Model18Layer::FlowUp)
	{
		++gRec.flowUpDispatches;
		return false;
	}
	if (gRec.current.part != PortPart::None)
	{
		const uint32_t partIdx = static_cast<uint32_t>(gRec.current.part);
		if (partIdx < kPortPartCount)
			++gRec.partDispatches[partIdx];
	}
	// v17r65 (Phase 0+1): always passthrough to XeFG stock shaders until v17r66 populates the dot4 shader pack.
	return false;
}

void ReleaseDevice(ID3D12Device* device) noexcept
{
	if (!device)
		return;
	std::lock_guard lock(gPsoMutex);
	for (auto it = gKnownPsos.begin(); it != gKnownPsos.end(); )
	{
		if (it->second.device == device)
			it = gKnownPsos.erase(it);
		else
			++it;
	}
}

} // namespace xefg_dp4a_perf
#endif
