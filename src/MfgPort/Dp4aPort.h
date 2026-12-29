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

// Which of the mod's kernels the driver crashed in (KernelLatchSession in CrashLatchPolicy.h), so that the next session does without that one and the
// path stays on. Its file is beside the path's. Any thread.
// Asked where the kernel would be made or run, since it counts the session. False: it's left out
bool KernelAllowed(const std::string& name) noexcept;
// Around what the driver could crash in: making a pipeline, and the first recordings that run it
void KernelEnter(const std::string& name) noexcept;
void KernelLeave(const std::string& name) noexcept;
std::string KernelsLeftOut() noexcept; // for the menu, empty: none
void RetryKernels() noexcept;          // all of them are allowed again, from the next start on

} // namespace xefg_dp4a_perf
