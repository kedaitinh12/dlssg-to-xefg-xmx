#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Lightweight runtime status, crash-latch lifecycle, Execute error fallback, and one-shot
// structured logging for Model-18 DP4A paths (DP4A Performance vs conservative Fallback, NO matrix cores).

#include "Dp4aPerformancePolicy.h"

#include <cstdint>
#include <string>

#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK) || defined(VK_USE_PLATFORM_WIN32_KHR)
#include <Windows.h>
#endif

namespace xefg_dp4a_perf
{

using LogFn = void (*)(const char* stage, const std::string& fields) noexcept;

struct RuntimeStatus
{
	bool observed = false;
	bool shareFlows = false;
	bool flowUp = false;
	bool paddedSplat = false;
	bool dotPortActive = false;
	uint32_t dotPortParts = 0u;
};

void SetLogFunction(LogFn fn) noexcept;
bool IsDisabledByEnv() noexcept;
bool IsPortDisabledByEnv() noexcept;
#if defined(_WIN32) || defined(XEFG_LINUX_SYNTAX_CHECK) || defined(VK_USE_PLATFORM_WIN32_KHR)
void InitCrashLatch(const LUID& adapterLuid, uint32_t deviceId) noexcept;
#endif
bool IsLatchedOff() noexcept;
bool IsFallenBack() noexcept;
bool IsDegradedToFallback() noexcept;
bool RetryAfterLatch() noexcept;
void NoteExecuteOutcome(bool dp4aPerfActive, bool anyFeatureActive, bool executeFailed, bool guardException) noexcept;
void NotifyCleanExit() noexcept;
void UpdateRuntimeStatus(bool shareFlows, bool flowUp, bool paddedSplat,
	bool dotPortActive = false, uint32_t dotPortParts = 0u) noexcept;
void RecordDp4aPerfRuntime(bool shareFlows, bool flowUp, bool paddedSplat,
	bool dotPortActive = false, uint32_t dotPortParts = 0u) noexcept;
void RecordFallbackRuntime(bool shareFlows, bool flowUp, bool paddedSplat, bool conservative) noexcept;
RuntimeStatus GetRuntimeStatus() noexcept;
std::string GetMenuHint() noexcept;

} // namespace xefg_dp4a_perf
