// SPDX-License-Identifier: GPL-3.0-or-later
//
// Lightweight runtime status, crash-latch lifecycle, Execute error fallback, and one-shot
// structured logging for Model-18 DP4A paths (DP4A Performance vs conservative Fallback, NO matrix cores).

#include "Dp4aPort.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <Windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>

namespace xefg_dp4a_perf
{
namespace
{
	using Microsoft::WRL::ComPtr;

	std::atomic<LogFn> gLog{ nullptr };
	std::atomic<uint8_t> gObservedBits{ 0u }; // bit0=observed, bit1=shareFlows, bit2=flowUp, bit3=paddedSplat, bit4=dotPortActive, bits5..6=dotPortParts(0..3)
	std::atomic<bool> gLoggedDp4aPerf{ false };
	std::atomic<uint32_t> gLoggedDp4aDotPortParts{ 0u };
	std::atomic<bool> gLoggedFallback{ false };
	std::atomic<bool> gLatchedOff{ false };
	std::atomic<bool> gFallenBack{ false };
	std::atomic<bool> gLoggedFellBack{ false };

	std::mutex gLatchMutex;
	bool gLatchInitialized = false;
	xefg_crash_latch::CrashLatchSession gLatchSession{};
	std::atomic<bool> gCountPending{ false };
	LatchTracker gLatchTracker{};
	std::string gFallbackReason;
	uint32_t gConsecutiveFailures = 0u;   // guarded by gLatchMutex
	constexpr uint32_t kExecuteFailStreak = 3u;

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
		return (end == start + 1u && buf[start] == L'0');
	}

	std::filesystem::path CrashLatchPath() noexcept
	{
		try
		{
			wchar_t localAppData[MAX_PATH]{};
			const DWORD len = GetEnvironmentVariableW(L"LOCALAPPDATA", localAppData, MAX_PATH);
			if (len == 0 || len >= MAX_PATH)
				return {};
			std::filesystem::path dir = std::filesystem::path(localAppData) / L"dlssg-to-xefg";
			std::error_code ec;
			std::filesystem::create_directories(dir, ec);
			return dir / L"dp4a_perf_crash_latch.txt";
		}
		catch (...)
		{
			return {};
		}
	}

	std::string QueryAdapterDriverVersion(const LUID& luid) noexcept
	{
		try
		{
			ComPtr<IDXGIFactory4> factory;
			if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || !factory)
				return "unknown";
			ComPtr<IDXGIAdapter1> adapter;
			if (FAILED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) || !adapter)
				return "unknown";
			LARGE_INTEGER umd{};
			if (FAILED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd)))
				return "unknown";
			return xefg_crash_latch::FormatDriverVersion(static_cast<uint64_t>(umd.QuadPart));
		}
		catch (...)
		{
			return "unknown";
		}
	}

	void WriteCrashLatchFile(const xefg_crash_latch::CrashLatchRecord& rec) noexcept
	{
		try
		{
			const auto path = CrashLatchPath();
			if (path.empty())
				return;
			std::ofstream out(path, std::ios::trunc);
			if (out.is_open())
			{
				const std::string body = xefg_crash_latch::FormatCrashLatchRecord(rec);
				out.write(body.data(), static_cast<std::streamsize>(body.size()));
				out.flush();
			}
		}
		catch (...)
		{
		}
	}

	void DeleteCrashLatchFile() noexcept
	{
		try
		{
			const auto path = CrashLatchPath();
			if (!path.empty())
				DeleteFileW(path.c_str());
		}
		catch (...)
		{
		}
	}
} // namespace

void SetLogFunction(LogFn fn) noexcept
{
	gLog.store(fn, std::memory_order_release);
}

bool IsDisabledByEnv() noexcept
{
	static const bool sDisabled = EnvEqualsZero(L"XEFG_DP4A_PERF");
	return sDisabled;
}

bool IsPortDisabledByEnv() noexcept
{
	static const bool sPortDisabled = EnvEqualsZero(L"XEFG_DP4A_PORT") || EnvEqualsZero(L"DLSSG_TO_XEFG_PORT");
	return sPortDisabled;
}

void InitCrashLatch(const LUID& adapterLuid, uint32_t deviceId) noexcept
{
	try
	{
		std::scoped_lock lock(gLatchMutex);
		if (gLatchInitialized || !deviceId)
			return;
		gLatchInitialized = true;

		xefg_crash_latch::CrashLatchKey curKey{};
		curKey.build = std::string(__DATE__) + " " + std::string(__TIME__);
		curKey.deviceId = deviceId;
		curKey.driverVersion = QueryAdapterDriverVersion(adapterLuid);

		wchar_t forceBuf[16]{};
		const DWORD forceLen = GetEnvironmentVariableW(
			L"XEFG_DP4A_PERFORMANCE_FORCE", forceBuf, static_cast<DWORD>(std::size(forceBuf)));
		const bool forceOverride = (forceLen > 0 && forceLen < std::size(forceBuf)) &&
			xefg_crash_latch::IsForceOverrideEnvValue(std::wstring_view(forceBuf, forceLen));

		xefg_crash_latch::CrashLatchRecord stored{};
		const auto latchPath = CrashLatchPath();
		if (!latchPath.empty())
		{
			std::ifstream in(latchPath);
			if (in.is_open())
			{
				std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
				stored = xefg_crash_latch::ParseCrashLatchRecord(content);
			}
		}

		const auto decision = gLatchSession.Begin(stored, curKey, forceOverride);
		if (decision == xefg_crash_latch::CrashLatchDecision::LatchedOff)
		{
			char devHex[16]{};
			std::snprintf(devHex, sizeof(devHex), "0x%04x", curKey.deviceId);
			gCountPending.store(!gLatchSession.Hard(), std::memory_order_release);
			gLatchedOff.store(true, std::memory_order_release);
			EmitLog("dp4a_performance",
				FormatDp4aPerfStateLog("latched_off", "previous_session_crashed") + gLatchSession.Fields() +
				",\"device\":\"" + std::string(devHex) + "\",\"driver\":\"" + curKey.driverVersion + "\"");
			return;
		}
		if (decision == xefg_crash_latch::CrashLatchDecision::AutoRetry)
			EmitLog("dp4a_performance", "\"state\":\"auto_retry\"" + gLatchSession.Fields());
		if (decision == xefg_crash_latch::CrashLatchDecision::ForceOverride)
		{
			EmitLog("dp4a_performance", FormatDp4aPerfStateLog("force_override", "xefg_dp4a_performance_force"));
		}

		// Do NOT arm the latch file yet — it arms only on the first Execute with at least one active feature.
	}
	catch (...)
	{
	}
}

bool IsLatchedOff() noexcept
{
	return gLatchedOff.load(std::memory_order_acquire);
}

bool IsFallenBack() noexcept
{
	return gFallenBack.load(std::memory_order_acquire);
}

bool IsDegradedToFallback() noexcept
{
	return IsLatchedOff() || IsFallenBack();
}

bool RetryAfterLatch() noexcept
{
	bool wasLatched = false;
	bool wasFallenBack = false;
	{
		std::scoped_lock lock(gLatchMutex);
		wasLatched = gLatchedOff.load(std::memory_order_acquire);
		wasFallenBack = gFallenBack.load(std::memory_order_acquire);
		if (!wasLatched && !wasFallenBack)
			return false;
		gCountPending.store(false, std::memory_order_release);
		gLatchSession.Reset();
		DeleteCrashLatchFile();
		gLatchedOff.store(false, std::memory_order_release);
		gFallenBack.store(false, std::memory_order_release);
		gFallbackReason.clear();
		gConsecutiveFailures = 0u;
		gLatchTracker = LatchTracker{};
		gLoggedDp4aPerf.store(false, std::memory_order_release);
		gLoggedDp4aDotPortParts.store(0u, std::memory_order_release);
		gLoggedFellBack.store(false, std::memory_order_release);
		gObservedBits.store(0u, std::memory_order_release);
	}
	try
	{
		EmitLog("dp4a_performance",
			FormatDp4aPerfStateLog("retry_requested", wasLatched ? "menu_retry_latch" : "menu_retry_fallback"));
	}
	catch (...)
	{
	}
	return true;
}

void NoteExecuteOutcome(bool dp4aPerfActive, bool anyFeatureActive, bool executeFailed, bool guardException) noexcept
{
	if (!dp4aPerfActive)
	{
		// Called only for a requested Performance path degraded to Fallback.
		if (gCountPending.exchange(false, std::memory_order_acq_rel))
		{
			std::scoped_lock lock(gLatchMutex);
			gLatchSession.CountFallback(WriteCrashLatchFile);
		}
		return;
	}

	LatchAction action = LatchAction::None;
	ExecuteFallbackDecision fb{};
	{
		std::scoped_lock lock(gLatchMutex);
		// A single error code can be transient (resize, a context being rebuilt): only a streak of
		// kExecuteFailStreak failed Executes in a row, or a C++ exception, drops the path to Fallback.
		gConsecutiveFailures = executeFailed ? gConsecutiveFailures + 1u : 0u;
		fb = EvaluateExecuteFallback(dp4aPerfActive, executeFailed && gConsecutiveFailures >= kExecuteFailStreak,
			guardException);
		if (fb.shouldFallBack)
		{
			gFallenBack.store(true, std::memory_order_release);
			if (gFallbackReason.empty() && fb.reason)
				gFallbackReason = fb.reason;
		}
		action = gLatchTracker.OnExecute(anyFeatureActive, fb.shouldFallBack);
		if (action == LatchAction::Arm && gLatchSession.record.key.Valid())
			WriteCrashLatchFile(gLatchSession.Arm());
		else if (action == LatchAction::Disarm)
		{
			DeleteCrashLatchFile();
			gLatchSession.Reset();
		}
	}

	if (fb.shouldFallBack && !gLoggedFellBack.exchange(true, std::memory_order_acq_rel))
	{
		try
		{
			EmitLog("dp4a_performance", FormatDp4aPerfStateLog("fell_back", fb.reason ? fb.reason : "execute_error"));
		}
		catch (...)
		{
		}
	}
}

void NotifyCleanExit() noexcept
{
	std::scoped_lock lock(gLatchMutex);
	if (gLatchTracker.OnCleanExit() == LatchAction::Disarm)
	{
		DeleteCrashLatchFile();
		gLatchSession.Reset();
	}
}

void UpdateRuntimeStatus(bool shareFlows, bool flowUp, bool paddedSplat,
	bool dotPortActive, uint32_t dotPortParts) noexcept
{
	const uint32_t clampedParts = dotPortParts > kDotPortTotalParts ? kDotPortTotalParts : dotPortParts;
	const uint8_t bits = static_cast<uint8_t>(
		0x1u |
		(shareFlows ? 0x2u : 0u) |
		(flowUp ? 0x4u : 0u) |
		(paddedSplat ? 0x8u : 0u) |
		(dotPortActive ? 0x10u : 0u) |
		((clampedParts & 0x3u) << 5u));
	gObservedBits.store(bits, std::memory_order_release);
}

void RecordDp4aPerfRuntime(bool shareFlows, bool flowUp, bool paddedSplat,
	bool dotPortActive, uint32_t dotPortParts) noexcept
{
	const uint32_t clampedParts = dotPortParts > kDotPortTotalParts ? kDotPortTotalParts : dotPortParts;
	UpdateRuntimeStatus(shareFlows, flowUp, paddedSplat, dotPortActive, clampedParts);

	if (!gLoggedDp4aPerf.exchange(true, std::memory_order_acq_rel))
	{
		if (dotPortActive && clampedParts > 0u)
			gLoggedDp4aDotPortParts.store(clampedParts, std::memory_order_release);
		try
		{
			EmitLog("dp4a_performance",
				FormatDp4aPerfLogFields(shareFlows, flowUp, paddedSplat, dotPortActive, clampedParts));
		}
		catch (...)
		{
		}
	}
	else if (dotPortActive)
	{
		uint32_t prevParts = gLoggedDp4aDotPortParts.load(std::memory_order_acquire);
		while (ShouldLogDp4aDotPortProgress(prevParts, dotPortActive, clampedParts))
		{
			if (gLoggedDp4aDotPortParts.compare_exchange_weak(
				prevParts, clampedParts, std::memory_order_acq_rel, std::memory_order_acquire))
			{
				try
				{
					EmitLog("dp4a_performance", FormatDp4aDotPortFields(clampedParts));
				}
				catch (...)
				{
				}
				break;
			}
		}
	}
}

void RecordFallbackRuntime(bool shareFlows, bool flowUp, bool paddedSplat, bool conservative) noexcept
{
	if (!gLoggedFallback.exchange(true, std::memory_order_acq_rel))
	{
		try
		{
			EmitLog("fallback", FormatFallbackLogFields(shareFlows, flowUp, paddedSplat, conservative));
		}
		catch (...)
		{
		}
	}
}

RuntimeStatus GetRuntimeStatus() noexcept
{
	const uint8_t bits = gObservedBits.load(std::memory_order_acquire);
	RuntimeStatus s{};
	s.observed = (bits & 0x1u) != 0u;
	s.shareFlows = (bits & 0x2u) != 0u;
	s.flowUp = (bits & 0x4u) != 0u;
	s.paddedSplat = (bits & 0x8u) != 0u;
	s.dotPortActive = (bits & 0x10u) != 0u;
	s.dotPortParts = static_cast<uint32_t>((bits >> 5u) & 0x3u);
	return s;
}

std::string GetMenuHint() noexcept
{
	try
	{
		const bool latched = IsLatchedOff();
		const bool fellBack = IsFallenBack();
		if (latched)
		{
			std::scoped_lock lock(gLatchMutex);
			return gLatchSession.Hard() ? "DP4A Performance paused (crashed again, press Retry)"
				: "DP4A Performance paused (retrying after 2 sessions)";
		}
		if (fellBack)
		{
			std::scoped_lock lock(gLatchMutex);
			return FormatDegradedMenuHint(false, true, gFallbackReason);
		}
		const auto st = GetRuntimeStatus();
		if (st.observed)
			return FormatDisabledFeaturesHint(st.shareFlows, st.flowUp, st.paddedSplat);
	}
	catch (...)
	{
	}
	return {};
}

} // namespace xefg_dp4a_perf
#endif
