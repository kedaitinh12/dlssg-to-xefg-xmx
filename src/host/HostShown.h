#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// What Intel's swap chain says that it showed for each of the game's pictures. The multiplier in the menu is what was asked for: whether the frames came is
// another matter, and a game that is shown alone now and then looks like stutter. After OrangTua's XeFG for EngineHook (GPL-3.0-or-later), whose figures go
// by what was presented. No code of it is here. No Windows headers: tests/vulkan_runtime/policy_test.cpp has it too.

#include <cstdint>

namespace xefg_host_shown
{
struct Count
{
	uint32_t pictures = 0u; // of the game's, while frame generation was on
	uint32_t shown = 0u;    // with the generated ones
	uint32_t alone = 0u;    // pictures without a generated one
	int32_t why = 0;        // what Intel's library gave for the last of them
	double Each() const noexcept { return pictures ? static_cast<double>(shown) / pictures : 0.0; }
};

class Counter
{
public:
	static constexpr uint32_t kFirst = 16u, kWindow = 240u;
	static constexpr uint32_t kMostLines = 12u;

	enum class Says : uint8_t { Nothing, First, Gaps }; // for the log: the first count, and a window in which one picture in ten or more was alone

	// presented, result and on: xefg_swapchain_present_status_t, of the picture before
	Says Add(uint32_t presented, int32_t result, bool on) noexcept
	{
		if (!on || presented == 0u || presented > 16u)
			return Says::Nothing;
		++now.pictures;
		now.shown += presented;
		if (presented == 1u)
		{
			++now.alone;
			now.why = result;
		}
		if (now.pictures < (counted ? kWindow : kFirst))
			return Says::Nothing;
		last = now;
		now = {};
		const bool first = !counted;
		counted = true;
		if (lines >= kMostLines || (!first && last.alone * 10u < last.pictures))
			return Says::Nothing;
		++lines;
		return first ? Says::First : Says::Gaps;
	}
	// A new swap chain
	void Reset() noexcept { now = last = {}, counted = false; }
	const Count& Last() const noexcept { return last; } // none yet: no pictures

private:
	Count now, last;
	bool counted = false;
	uint32_t lines = 0u;
};
} // namespace xefg_host_shown
