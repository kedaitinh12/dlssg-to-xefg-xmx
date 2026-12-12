// SPDX-License-Identifier: GPL-3.0-or-later
//
// Lightweight runtime status & one-shot structured logging for Model-18 DP4A paths
// (DP4A Performance vs conservative Fallback, NO matrix cores).

#include "Dp4aPort.h"

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK)
#include <Windows.h>

#include <atomic>
#include <iterator>
#include <string>

namespace xefg_dp4a_perf
{
namespace
{
	std::atomic<LogFn> gLog{ nullptr };
	std::atomic<uint8_t> gObservedBits{ 0u }; // bit0=observed, bit1=shareFlows, bit2=flowUp, bit3=paddedSplat
	std::atomic<bool> gLoggedDp4aPerf{ false };
	std::atomic<bool> gLoggedFallback{ false };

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

void RecordDp4aPerfRuntime(bool shareFlows, bool flowUp, bool paddedSplat) noexcept
{
	const uint8_t bits = static_cast<uint8_t>(
		0x1u |
		(shareFlows ? 0x2u : 0u) |
		(flowUp ? 0x4u : 0u) |
		(paddedSplat ? 0x8u : 0u));
	gObservedBits.store(bits, std::memory_order_release);

	if (!gLoggedDp4aPerf.exchange(true, std::memory_order_acq_rel))
	{
		try
		{
			EmitLog("dp4a_performance", FormatDp4aPerfLogFields(shareFlows, flowUp, paddedSplat));
		}
		catch (...)
		{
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
	return s;
}

} // namespace xefg_dp4a_perf
#endif
