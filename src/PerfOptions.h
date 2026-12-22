#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// P1-A: Pure "Performance (same image)" option bundle and ApplyRecommended helper.

#include <cstdint>

namespace xefg_perf
{

struct PerfOptions
{
	int32_t overlapMode = 2;
	bool rewrittenWarp = true;
	bool rewrittenWarpD3d12 = false;
	bool opticalCompose = false;
	bool skipWaits = false;
	bool fastNetworks = false;
};

constexpr void ApplyRecommended(PerfOptions& opts) noexcept
{
	opts.overlapMode = 2;
	opts.rewrittenWarp = true;
	opts.rewrittenWarpD3d12 = true;
	opts.opticalCompose = true;
	opts.skipWaits = true;
	opts.fastNetworks = true;
}

constexpr bool operator==(const PerfOptions& a, const PerfOptions& b) noexcept
{
	return a.overlapMode == b.overlapMode &&
		a.rewrittenWarp == b.rewrittenWarp &&
		a.rewrittenWarpD3d12 == b.rewrittenWarpD3d12 &&
		a.opticalCompose == b.opticalCompose &&
		a.skipWaits == b.skipWaits &&
		a.fastNetworks == b.fastNetworks;
}

} // namespace xefg_perf
