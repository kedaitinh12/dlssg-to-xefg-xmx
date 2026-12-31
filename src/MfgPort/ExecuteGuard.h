#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cwctype>
#include <mutex>
#include <string>
#include <string_view>

#include "../StallWatchdog.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <Windows.h>
#include <psapi.h>
#include "MinHook.h"
#include "../CurvedFrames.h"
#include "../XeFG.h"
#include "Dp4aNetworkPort.h"
#include "WarpTimes.h"
#include "Cuda/cuda_route.h"
#include "Wmma/wmma_route.h"
#include "OpticalD3d12.h"
#include "ProviderDescriptors.h"
#endif

namespace ExecuteGuard
{
enum class ShareFlowsMode : uint8_t
{
	PerFrame = 0, // DX12 nvngx: each frame in a batch shares flows per Execute call
	PerBatch = 1, // Vulkan (and DX12 host): share flows across a batch
};

inline constexpr ShareFlowsMode SelectShareFlowsMode(bool isVulkan, bool isDx12Host) noexcept
{
	return (isVulkan || isDx12Host) ? ShareFlowsMode::PerBatch : ShareFlowsMode::PerFrame;
}

inline bool MatchForeignMfgModule(std::wstring_view pathOrName) noexcept
{
	const size_t slash = pathOrName.find_last_of(L"\\/");
	const std::wstring_view base = (slash != std::wstring_view::npos) ? pathOrName.substr(slash + 1u) : pathOrName;
	if (base.empty())
		return false;

	std::array<wchar_t, 260> lower{};
	const size_t len = std::min(base.size(), lower.size() - 1u);
	for (size_t i = 0; i < len; ++i)
		lower[i] = static_cast<wchar_t>(std::towlower(base[i]));
	const std::wstring_view name(lower.data(), len);

	constexpr std::array<std::wstring_view, 9> kForeignTokens = {{
		L"mfgunlocker",
		L"rtxmfg",
		L"rtx_mfg",
		L"rtx-mfg",
		L"mfgunlock-standalone",
		L"mfgunlock_standalone",
		L"rtx-encore",
		L"rtx_encore",
		L"dlssg-transfusion",
	}};
	for (const auto token : kForeignTokens)
	{
		if (name.find(token) != std::wstring_view::npos)
			return true;
	}
	return false;
}

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
using LogFunction = void (*)(const char* stage, const std::string& fields) noexcept;
using HostPrepareFunction = bool (*)(xefgd_handle_t context, ID3D12GraphicsCommandList* cmdList,
	const xefgd_exec_params_t* params, struct CallContext& outCtx) noexcept;
using HostPostExecuteFunction = void (*)(xefgd_handle_t context, ID3D12GraphicsCommandList* cmdList,
	const xefgd_exec_params_t* origParams, xefgd_result_t result, const struct CallContext& ctx) noexcept;

struct CallContext
{
	uint32_t model = 0;
	uint32_t route = 0;
	uint32_t frameIndex = 0;
	uint32_t frameCount = 0;
	uint32_t pairFirst = 1, pairFrames = 1; // xefg_dp4a_port::BeginPairFrames
	float flowTime = 0.0f;
	bool adoptCuda = false;
	bool tryDot4 = false;
	bool padSplat = false;
	bool dp4aDotPort = false;
	uint32_t dp4aDotWaveSize = 32;
	uint8_t dp4aPortBackend = 1u;
	uint8_t dp4aLinAlgShape = 0u;
	bool dp4aLinAlgRtx50 = false;
	bool shareFlows = false;
	bool opticalD3d12 = false;
	bool warpTimes = false; // the rewritten warp and XeFG's take turns, or XeFG's stays (WarpTimes.h)
	uint32_t realPair = 0;
	bool pairReset = false;
	bool runCleanerUi = false;
	bool runCleanerUiProbe = false;
	bool cleanerUiLayer = true;
	ID3D12Resource* cleanerUiPictures[2]{}; // xefg_optical_d3d12::SetCleanerUiPictures
	bool cleanerUiPicturesByAlpha = false;  // and whether they are HudByAlpha's
	ID3D12Resource* cleanerUiShown[2]{};    // the same, if XeFG has the ones above in their place
	ID3D12Resource* gameOutput = nullptr;   // xefg_optical_d3d12::OfferOutput
	bool wroteGameOutput = false;           // and whether it has this frame
	uint64_t composedBefore = 0;            // host route: this mod's compositions up to this Execute
	uint64_t cleanerUiFramesBefore = 0; // host route: whether this Execute had Cleaner UI in it
	ShareFlowsMode shareFlowsMode = ShareFlowsMode::PerFrame;
	uint64_t shareGeneration = 0;

	bool usedDot4 = false;
	const char* dot4SkipReason = nullptr;
	bool ranInDetour = false;
	bool guardException = false;
	bool hasPatchedExecParams = false;
	xefgd_exec_params_t patchedExecParams{};
	bool runHostHudPost = false;
	bool hostPerfRequested = false;
	bool hostPerfActive = false;
};

namespace detail
{
using ExecuteFn = xefgd_result_t (*)(xefgd_handle_t, ID3D12GraphicsCommandList*, const xefgd_exec_params_t*);

inline std::atomic<LogFunction> gLog{ nullptr };
inline std::atomic<HostPrepareFunction> gHostPrepare{ nullptr };
inline std::atomic<HostPostExecuteFunction> gHostPostExecute{ nullptr };
inline std::atomic<ExecuteFn> gHostAround{ nullptr };
inline std::mutex gMutex;
inline void* gTarget = nullptr;
inline ExecuteFn gOrigExecute = nullptr;
inline std::array<uint8_t, 8> gPatchedPrologue{};
inline bool gHasPatchedPrologue = false;
inline std::atomic_bool gInstalled{ false };
inline std::atomic_bool gYielded{ false };
inline std::string gYieldReason;
inline thread_local CallContext* gActiveContext = nullptr;

inline void EmitLog(const char* stage, const std::string& fields) noexcept
{
	if (const auto fn = gLog.load(std::memory_order_acquire))
		fn(stage, fields);
}

inline std::string WideToUtf8(std::wstring_view w) noexcept
{
	if (w.empty())
		return {};
	try
	{
		const int needed = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
		if (needed <= 0)
			return {};
		std::string out(static_cast<size_t>(needed), '\0');
		WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), out.data(), needed, nullptr, nullptr);
		return out;
	}
	catch (...)
	{
		return {};
	}
}

inline void RunBefore(CallContext& ctx, xefgd_handle_t context, ID3D12GraphicsCommandList* cmdList,
	const xefgd_exec_params_t* params) noexcept
{
	if (params)
		CurvedFrames::Begin(params->prev.viewMatrix, params->next.viewMatrix, params->next.projectionMatrix, params->next.resetHistory != 0u);
	{
		xefg_deep_reuse::Frame first;
		first.place = ctx.pairFirst;
		first.count = ctx.pairFrames;
		first.of = reinterpret_cast<uintptr_t>(context);
		if (params)
		{
			const CurvedFrames::Turn turn = CurvedFrames::TurnOf(params->prev.viewMatrix, params->next.viewMatrix);
			first.turn = turn.known ? static_cast<float>(std::sqrt(turn.right * turn.right + turn.down * turn.down + turn.ahead * turn.ahead)) : 0.0f;
			first.cut = params->next.resetHistory != 0u;
		}
		xefg_dp4a_port::BeginPairFrames(first);
	}
	if (ctx.opticalD3d12)
	{
		xefg_optical_d3d12::SetCleanerUiPictures(ctx.cleanerUiPictures[0], ctx.cleanerUiPictures[1], ctx.cleanerUiShown[0], ctx.cleanerUiShown[1],
			ctx.cleanerUiPicturesByAlpha);
		xefg_optical_d3d12::OfferOutput(ctx.gameOutput);
	}
	if (ctx.adoptCuda)
	{
		xefg_cuda::Adopt(cmdList);
		xefg_cuda::BeginEval(cmdList, ctx.padSplat, context);
		if (ctx.opticalD3d12)
			xefg_wmma::BeginOverCuda(context, cmdList, ctx.frameIndex, ctx.frameCount, ctx.realPair, ctx.pairReset, ctx.runCleanerUi, ctx.runCleanerUiProbe, ctx.cleanerUiLayer);
	}
	else if (ctx.tryDot4 && params)
	{
		xefg_wmma::BeginDot4(context, cmdList, *params, ctx.flowTime, ctx.frameIndex, ctx.frameCount, ctx.padSplat, ctx.opticalD3d12, ctx.realPair, ctx.pairReset, ctx.runCleanerUi, ctx.runCleanerUiProbe, ctx.cleanerUiLayer,
			ctx.dp4aDotPort, ctx.dp4aDotWaveSize, ctx.dp4aPortBackend, ctx.dp4aLinAlgShape, ctx.dp4aLinAlgRtx50);
	}
	else if (ctx.warpTimes = xefg_warp_times::Wants(); ctx.flowTime > 0.0f || ctx.padSplat || ctx.dp4aDotPort || ctx.opticalD3d12 || ctx.warpTimes)
	{
		xefg_wmma::BeginFallbackFlowScale(context, cmdList, ctx.flowTime, ctx.frameIndex, ctx.frameCount,
			ctx.shareFlows, ctx.shareGeneration, ctx.shareFlowsMode == ShareFlowsMode::PerBatch, ctx.padSplat,
			ctx.dp4aDotPort, ctx.dp4aDotWaveSize, ctx.dp4aPortBackend, ctx.dp4aLinAlgShape, ctx.dp4aLinAlgRtx50,
			ctx.opticalD3d12, ctx.realPair, ctx.pairReset, ctx.runCleanerUi, ctx.runCleanerUiProbe, ctx.cleanerUiLayer);
	}
}

inline void RunAfter(CallContext& ctx, xefgd_result_t result) noexcept
{
	if (ctx.adoptCuda)
	{
		if (ctx.opticalD3d12)
			xefg_wmma::EndFallbackFlowScale(result);
		xefg_cuda::EndEval();
	}
	else if (ctx.tryDot4)
		xefg_wmma::EndDot4(result, ctx.usedDot4, ctx.dot4SkipReason);
	else if (ctx.flowTime > 0.0f || ctx.padSplat || ctx.dp4aDotPort || ctx.opticalD3d12 || ctx.warpTimes)
		xefg_wmma::EndFallbackFlowScale(result);
	if (ctx.opticalD3d12)
	{
		xefg_optical_d3d12::SetCleanerUiPictures(nullptr, nullptr);
		ctx.wroteGameOutput = xefg_optical_d3d12::TakeOutputWritten();
	}
	CurvedFrames::End();
}

inline xefgd_result_t InvokeOrigExecuteSafe(ExecuteFn fn, xefgd_handle_t context,
	ID3D12GraphicsCommandList* cmdList, const xefgd_exec_params_t* params, bool& outException) noexcept
{
	outException = false;
	// C++ exceptions only (catch (...) under /EHsc does not catch SEH). An access violation inside XeFG or
	// the driver is left to crash as before, so the minidump, DRED attribution and the crash-latch see it.
	try
	{
		return fn(context, cmdList, params);
	}
	catch (...)
	{
		outException = true;
		return XEFGD_RESULT_ERROR_NOT_IMPLEMENTED;
	}
}

inline xefgd_result_t DetourExecute(xefgd_handle_t context, ID3D12GraphicsCommandList* cmdList,
	const xefgd_exec_params_t* params)
{
	StallWatchdog::ScopedExecute stallExecuteScope;
	xefg_provider_desc::ScopedProviderCall providerCallScope;
	CallContext* ctx = gActiveContext;
	CallContext hostCtx{};
	if (!ctx)
	{
		if (const auto hostCb = gHostPrepare.load(std::memory_order_acquire))
		{
			if (hostCb(context, cmdList, params, hostCtx))
				ctx = &hostCtx;
		}
	}
	const xefgd_exec_params_t* execParams = (ctx && ctx->hasPatchedExecParams) ? &ctx->patchedExecParams : params;
	if (ctx)
	{
		ctx->ranInDetour = true;
		RunBefore(*ctx, context, cmdList, execParams);
	}
	bool caughtException = false;
	const auto around = gActiveContext ? nullptr : gHostAround.load(std::memory_order_acquire);
	const xefgd_result_t result = InvokeOrigExecuteSafe(around ? around : gOrigExecute, context, cmdList, execParams, caughtException);
	if (ctx)
	{
		ctx->guardException = caughtException;
		RunAfter(*ctx, result);
		if (!gActiveContext && (ctx->runHostHudPost || ctx->hostPerfRequested || ctx->runCleanerUi))
		{
			if (const auto postCb = gHostPostExecute.load(std::memory_order_acquire))
				postCb(context, cmdList, params, result, *ctx);
		}
	}
	return result;
}
} // namespace detail

inline void SetLog(LogFunction log) noexcept
{
	detail::gLog.store(log, std::memory_order_release);
}

inline void SetHostPrepare(HostPrepareFunction fn) noexcept
{
	detail::gHostPrepare.store(fn, std::memory_order_release);
}

inline void SetHostPostExecute(HostPostExecuteFunction fn) noexcept
{
	detail::gHostPostExecute.store(fn, std::memory_order_release);
}

// What XeFG's own swap chain gets in place of Execute, null: Execute. It calls Original
inline void SetHostAround(detail::ExecuteFn fn) noexcept
{
	detail::gHostAround.store(fn, std::memory_order_release);
}

inline bool HasHostAround() noexcept { return detail::gHostAround.load(std::memory_order_acquire) != nullptr; }

inline xefgd_result_t Original(xefgd_handle_t context, ID3D12GraphicsCommandList* cmdList, const xefgd_exec_params_t* params)
{
	return detail::gOrigExecute(context, cmdList, params);
}

inline bool IsInstalled() noexcept
{
	return detail::gInstalled.load(std::memory_order_acquire);
}

inline bool IsYielded() noexcept
{
	return detail::gYielded.load(std::memory_order_acquire);
}

inline bool CheckForeignMods() noexcept
{
	static std::once_flag sScanned;
	std::call_once(sScanned, []() noexcept {
		try
		{
			std::array<HMODULE, 1024> modules{};
			DWORD needed = 0;
			if (!EnumProcessModules(GetCurrentProcess(), modules.data(),
				static_cast<DWORD>(modules.size() * sizeof(HMODULE)), &needed))
				return;

			const size_t count = std::min<size_t>(modules.size(), needed / sizeof(HMODULE));
			HMODULE self = nullptr;
			GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				reinterpret_cast<LPCWSTR>(&CheckForeignMods), &self);

			for (size_t i = 0; i < count; ++i)
			{
				const HMODULE mod = modules[i];
				if (!mod || mod == self)
					continue;
				wchar_t path[MAX_PATH]{};
				const DWORD len = GetModuleFileNameW(mod, path, MAX_PATH);
				if (len == 0 || len >= MAX_PATH)
					continue;
				const std::wstring_view full(path, len);
				if (MatchForeignMfgModule(full))
				{
					const size_t slash = full.find_last_of(L"\\/");
					const std::wstring_view base = (slash != std::wstring_view::npos) ? full.substr(slash + 1u) : full;
					std::lock_guard lock(detail::gMutex);
					detail::gYieldReason = detail::WideToUtf8(base);
					detail::gYielded.store(true, std::memory_order_release);
					detail::EmitLog("mfgport_yield", "\"reason\":\"" + detail::gYieldReason + "\"");
					return;
				}
			}
		}
		catch (...)
		{
		}
	});
	return detail::gYielded.load(std::memory_order_acquire);
}

inline bool Install(void* executeAddr) noexcept
{
	if (!executeAddr)
		return false;

	std::lock_guard lock(detail::gMutex);
	if (detail::gInstalled.load(std::memory_order_acquire))
	{
		if (detail::gTarget == executeAddr)
		{
			// If libxess_fg.dll unloaded and reloaded at the exact same address, verify MinHook's
			// trampoline prologue is still intact; otherwise remove the stale hook and re-install.
			bool trampolineIntact = true;
			if (detail::gHasPatchedPrologue)
			{
				std::array<uint8_t, 8> current{};
				SIZE_T bytesRead = 0;
				trampolineIntact =
					ReadProcessMemory(GetCurrentProcess(), executeAddr, current.data(), current.size(), &bytesRead) != FALSE &&
					bytesRead == current.size() &&
					current == detail::gPatchedPrologue;
			}
			if (trampolineIntact)
				return true;
		}
		if (detail::gTarget)
		{
			MH_DisableHook(detail::gTarget);
			MH_RemoveHook(detail::gTarget);
		}
		detail::gTarget = nullptr;
		detail::gOrigExecute = nullptr;
		detail::gHasPatchedPrologue = false;
		detail::gInstalled.store(false, std::memory_order_release);
	}

	const MH_STATUS initStatus = MH_Initialize();
	if (initStatus != MH_OK && initStatus != MH_ERROR_ALREADY_INITIALIZED)
	{
		detail::EmitLog("execute_guard", "\"installed\":false,\"reason\":\"mh_init\"");
		return false;
	}

	void* orig = nullptr;
	if (MH_CreateHook(executeAddr, reinterpret_cast<void*>(&detail::DetourExecute), &orig) != MH_OK || !orig)
	{
		detail::EmitLog("execute_guard", "\"installed\":false,\"reason\":\"mh_create\"");
		return false;
	}

	if (MH_EnableHook(executeAddr) != MH_OK)
	{
		MH_RemoveHook(executeAddr);
		detail::EmitLog("execute_guard", "\"installed\":false,\"reason\":\"mh_enable\"");
		return false;
	}

	detail::gTarget = executeAddr;
	detail::gOrigExecute = reinterpret_cast<detail::ExecuteFn>(orig);
	{
		SIZE_T bytesRead = 0;
		detail::gHasPatchedPrologue =
			ReadProcessMemory(GetCurrentProcess(), executeAddr, detail::gPatchedPrologue.data(),
				detail::gPatchedPrologue.size(), &bytesRead) != FALSE &&
			bytesRead == detail::gPatchedPrologue.size();
	}
	detail::gInstalled.store(true, std::memory_order_release);
	detail::EmitLog("execute_guard", "\"installed\":true");
	return true;
}

class CallScope
{
public:
	CallScope(CallContext& ctx, xefgd_handle_t context, ID3D12GraphicsCommandList* cmdList,
		const xefgd_exec_params_t& params) noexcept
		: m_ctx(ctx), m_prev(detail::gActiveContext)
	{
		detail::gActiveContext = &m_ctx;
		if (!IsInstalled())
			detail::RunBefore(m_ctx, context, cmdList, &params);
	}

	CallScope(const CallScope&) = delete;
	CallScope& operator=(const CallScope&) = delete;

	void Finish(xefgd_result_t result) noexcept
	{
		if (!m_finished)
		{
			m_finished = true;
			if (!m_ctx.ranInDetour)
				detail::RunAfter(m_ctx, result);
		}
	}

	~CallScope() noexcept
	{
		if (!m_finished && !m_ctx.ranInDetour)
			detail::RunAfter(m_ctx, XEFGD_RESULT_ERROR_NOT_IMPLEMENTED);
		detail::gActiveContext = m_prev;
	}

private:
	CallContext& m_ctx;
	CallContext* m_prev{};
	bool m_finished = false;
};
#else
using LogFunction = void (*)(const char* stage, const std::string& fields) noexcept;
inline void SetLog(LogFunction) noexcept {}
inline bool IsInstalled() noexcept { return false; }
inline bool IsYielded() noexcept { return false; }
inline bool CheckForeignMods() noexcept { return false; }
inline bool Install(void*) noexcept { return false; }
#endif // _WIN32 || XEFG_LINUX_SYNTAX_CHECK
} // namespace ExecuteGuard
