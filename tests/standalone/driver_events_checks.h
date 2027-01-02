// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/DriverEvents.h asks this Windows' own log. No graphics driver has hung here, so the ones that are asked for are Windows' own, which write at every start.
// Included by standalone_test.cpp.

#include "../../src/DriverEvents.h"

#include <chrono>

namespace driver_events_checks
{
inline void Run()
{
	constexpr uint64_t kMonths = 90ull * 24u * 3600u * 1000u;
	const auto began = std::chrono::steady_clock::now();
	const auto lines = DriverEvents::Recent(kMonths, 3u, { L"Service Control Manager", L"EventLog", L"Microsoft-Windows-Kernel-General" });
	const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - began).count();
	bool whole = !lines.empty() && lines.size() <= 3u;
	for (const std::string& line : lines)
		whole = whole && line.size() > 30u && line.starts_with("20") && line.find(" UTC, ") == 19u && line.find('?') > 25u && line.find('<') == std::string::npos;
	Check("Driver events: Windows' log is read, a line for each", whole, std::to_string(lines.size()) + " in " + std::to_string(took) + " ms" + (lines.empty() ? std::string() : ": " + lines[0]));
	Check("Driver events: nobody else's", DriverEvents::Recent(kMonths, 3u, { L"XeMFG-nobody" }).empty());
	(void)DriverEvents::Recent(DriverEvents::kBefore); // as the mod asks
}
} // namespace driver_events_checks
