#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// On a card that isn't Intel's, Intel's swap chain goes by the time that the game took for a picture (frameRenderTime) to space the frames that it
// makes. One hitch in there puts the frames after it out of step. This is that time without the hitches: a picture counts for a quarter more or
// less than the last ones at most, and for an eighth of what it differs by. The rule and its numbers are those of Tequila (GPL-3.0,
// crates/larp-gpu/src/pacing.rs), see NOTICE.md; the code is this mod's. No Windows headers: tests/vulkan_runtime/policy_test.cpp has it too.

#include <algorithm>
#include <cmath>

namespace xefg_host_frame_time
{
class Smoother
{
public:
	static constexpr double kPauseMs = 250.0; // a loading screen, a menu: what was before says nothing about what comes
	static constexpr double kReach = 1.25;
	static constexpr double kShare = 0.125;

	// ms: what the game says, now: when. 0 stays 0: OptiScaler can be told to say nothing
	float Next(float ms, double now) noexcept
	{
		const bool goesOn = known && now >= before && now - before <= kPauseMs;
		before = now;
		if (!(ms > 0.0f) || !std::isfinite(ms))
			return ms;
		if (ms > kPauseMs)
		{
			known = false;
			return ms;
		}
		if (goesOn)
			usual += (std::clamp(static_cast<double>(ms), usual / kReach, usual * kReach) - usual) * kShare;
		else
			usual = ms;
		known = true;
		return static_cast<float>(usual);
	}
	void Reset() noexcept { known = false; }

private:
	bool known = false;
	double usual = 0.0, before = 0.0;
};
} // namespace xefg_host_frame_time
