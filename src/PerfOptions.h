#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// P1-A: Pure "Performance (same image)" option bundle and ApplyRecommended helper.

#include <cstdint>
#include <string_view>

namespace xefg_perf
{

struct PerfOptions
{
	int32_t overlapMode = 2;
	bool rewrittenWarp = true;
	bool rewrittenWarpD3d12 = false;
	bool opticalCompose = false;
	bool opticalComposeD3d12 = false;
	bool skipWaits = false;
	bool fastNetworks = false;
	bool columnSplat = false;
	bool columnSplatD3d12 = false;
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
		a.opticalComposeD3d12 == b.opticalComposeD3d12 &&
		a.skipWaits == b.skipWaits &&
		a.fastNetworks == b.fastNetworks &&
		a.columnSplat == b.columnSplat &&
		a.columnSplatD3d12 == b.columnSplatD3d12;
}

// XEFG_SKIP_WAITS / XEFG_FAST_NETWORKS: -1 = unset or not understood, 0 = off, 1 = on.
constexpr int ParseSwitch(std::wstring_view v) noexcept
{
	if (v == L"0" || v == L"off" || v == L"OFF" || v == L"false" || v == L"FALSE")
		return 0;
	if (v == L"1" || v == L"on" || v == L"ON" || v == L"true" || v == L"TRUE")
		return 1;
	return -1;
}

} // namespace xefg_perf
