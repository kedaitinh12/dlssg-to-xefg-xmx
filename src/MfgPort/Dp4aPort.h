#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Lightweight runtime status & one-shot structured logging for Model-18 DP4A paths
// (DP4A Performance vs conservative Fallback, NO matrix cores).

#include "Dp4aPerformancePolicy.h"

#include <string>

namespace xefg_dp4a_perf
{

using LogFn = void (*)(const char* stage, const std::string& fields) noexcept;

struct RuntimeStatus
{
	bool observed = false;
	bool shareFlows = false;
	bool flowUp = false;
	bool paddedSplat = false;
};

void SetLogFunction(LogFn fn) noexcept;
bool IsDisabledByEnv() noexcept;
void RecordDp4aPerfRuntime(bool shareFlows, bool flowUp, bool paddedSplat) noexcept;
void RecordFallbackRuntime(bool shareFlows, bool flowUp, bool paddedSplat, bool conservative) noexcept;
RuntimeStatus GetRuntimeStatus() noexcept;

} // namespace xefg_dp4a_perf
