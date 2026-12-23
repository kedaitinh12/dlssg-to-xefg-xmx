#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// When the standalone host shows each frame. No Windows types: tests/standalone/pacer_test.cpp runs it against made-up games.
//
// A game's pictures come unevenly, and the frames made between two of them are ready some time after the second. Shown as they come, they
// would stutter. So the pacer keeps two slow numbers: the beat of the game (its period and phase, followed by a filter that lets little of
// the jitter through) and the lead, how long after the beat the first frame of a group is ready at worst lately. A group starts at beat +
// lead and its frames are a period / frames apart. FSR 3's frame pacing works from a moving average and a safety margin as well, and
// Delta-FG and MFG-Unlocker follow the game's beat; this is written from the idea.
//
// The gains were chosen on made-up games: jitter around a steady beat, long and short frames in turn, hitches, and frame rates that change.
// Pictures that come now early, now late are jitter and hardly move the beat. Several on the same side are a change, which it follows faster.

#include <algorithm>
#include <array>
#include <cstdint>

namespace xemfg_standalone
{

struct GroupPlan
{
	int64_t first = 0; // when the first frame is due
	int64_t step = 0;  // from one frame to the next
	bool restarted = false; // the beat was lost (a pause, a hitch): nothing before this group counts
};

class Pacer
{
public:
	explicit Pacer(int64_t ticksPerSecond) noexcept : second(ticksPerSecond > 0 ? ticksPerSecond : 1) {}

	void Reset() noexcept
	{
		valid = false;
		intervals = 0u;
		lead = 0.0;
	}

	// The game showed the newer picture of a group at `at`, the group's first frame can be shown from `ready` on
	GroupPlan Plan(int64_t at, int64_t ready, uint32_t frames) noexcept
	{
		frames = frames ? frames : 1u;
		ready = (std::max)(ready, at);
		GroupPlan plan{};
		const double interval = static_cast<double>(at - lastAt);
		const bool pause = valid && (interval <= 0.0 || interval > static_cast<double>(second) * kPauseSeconds);
		if (!valid || pause)
		{
			// One period to go by is all there is, or none: show it as soon as it's there
			const double known = pause || intervals == 0u ? 0.0 : period;
			valid = true;
			lastAt = at;
			intervals = 0u;
			period = known > 0.0 ? known : static_cast<double>(second) / 60.0;
			beat = static_cast<double>(at);
			lead = static_cast<double>(ready - at) + Margin();
			side = spread = 0.0;
			plan.restarted = true;
			return Finish(plan, ready, frames);
		}

		Measure(interval);
		lastAt = at;

		// The beat goes on by a period and gives in to where the picture really came a little at a time
		beat += period;
		const double off = static_cast<double>(at) - beat;
		if (off > period * kLost || off < -period * kLost)
		{
			beat = static_cast<double>(at); // a hitch, or a frame rate that changed at once
			lead = static_cast<double>(ready - at) + Margin();
			side = spread = 0.0;
			plan.restarted = true;
			return Finish(plan, ready, frames);
		}
		side += (off - side) * kSideGain;
		spread += ((off < 0.0 ? -off : off) - spread) * kSideGain;
		const double same = spread > 0.0 ? (std::min)((side < 0.0 ? -side : side) / spread, 1.0) : 0.0; // 0: both sides alike, 1: all on one
		beat += off * (kBeatGain + (kBeatGainChange - kBeatGain) * same * same);
		period += off * kPeriodGain;

		// The lead goes up at once and comes down slowly: a frame that isn't ready in time is worse than one that waits
		const double needed = static_cast<double>(ready) - beat + Margin();
		if (needed > lead)
			lead += (needed - lead) * kLeadUp;
		else
			lead += (needed - lead) * kLeadDown;
		return Finish(plan, ready, frames);
	}

	double PeriodTicks() const noexcept { return valid ? period : 0.0; }

private:
	static constexpr double kPauseSeconds = 0.25;
	static constexpr double kLost = 0.6;
	static constexpr double kBeatGain = 0.03;
	static constexpr double kBeatGainChange = 0.20;
	static constexpr double kSideGain = 0.15;
	static constexpr double kPeriodGain = 0.01;
	static constexpr double kMedianGain = 0.03;
	static constexpr double kLeadUp = 0.7;
	static constexpr double kLeadDown = 0.015;

	double Margin() const noexcept { return static_cast<double>(second) * 0.0004; } // to copy it and hand it to the display

	// The period is the median of the last intervals, so one long frame doesn't move it, smoothed. Two in a row that agree on another
	// frame rate are believed
	void Measure(double interval) noexcept
	{
		history[intervals % history.size()] = interval;
		++intervals;
		const uint32_t n = (std::min)(intervals, static_cast<uint32_t>(history.size()));
		std::array<double, 7> sorted{};
		for (uint32_t i = 0u; i < n; ++i)
		{
			uint32_t at = i;
			for (; at > 0u && sorted[at - 1u] > history[i]; --at)
				sorted[at] = sorted[at - 1u];
			sorted[at] = history[i];
		}
		const double median = sorted[n / 2u];
		if (intervals == 1u)
		{
			period = interval;
			return;
		}
		const double last = history[(intervals - 2u) % history.size()];
		const bool faster = interval < period * 0.75 && last < period * 0.75, slower = interval > period * 1.33 && last > period * 1.33;
		if (faster || slower)
		{
			period = (interval + last) * 0.5;
			history.fill(period);
			intervals = static_cast<uint32_t>(history.size());
			return;
		}
		period += (median - period) * kMedianGain;
	}

	GroupPlan Finish(GroupPlan plan, int64_t ready, uint32_t frames) noexcept
	{
		const double step = period / static_cast<double>(frames);
		double first = beat + lead;
		// Not before it exists, and not on top of the last group
		first = (std::max)(first, static_cast<double>(ready));
		if (!plan.restarted || lastFrame != 0)
			first = (std::max)(first, static_cast<double>(lastFrame) + (plan.restarted ? step * 0.5 : step * 0.6));
		plan.first = static_cast<int64_t>(first);
		plan.step = static_cast<int64_t>(step);
		lastFrame = plan.first + plan.step * static_cast<int64_t>(frames - 1u);
		return plan;
	}

	int64_t second;
	bool valid = false;
	uint32_t intervals = 0u;
	int64_t lastAt = 0, lastFrame = 0;
	double period = 0.0, beat = 0.0, lead = 0.0;
	double side = 0.0, spread = 0.0; // of the pictures against the beat, lately: the mean and the mean distance
	std::array<double, 7> history{};
};

// The game's side: keeps its frames at least `minimum` apart, so that the frames made from them fit the display. Returns when the frame
// that is about to be shown may go on
class Limiter
{
public:
	int64_t Next(int64_t now, int64_t minimum) noexcept
	{
		if (minimum <= 0)
		{
			due = 0;
			return now;
		}
		// Late frames don't earn a burst: at most an eighth of an interval is made up for
		const int64_t earliest = due != 0 ? due : now;
		const int64_t at = (std::max)(now, earliest);
		due = (std::max)(at, now - minimum / 8) + minimum;
		if (at - now > minimum) // the clock jumped, or the limit changed
		{
			due = now + minimum;
			return now;
		}
		return at;
	}

private:
	int64_t due = 0;
};

} // namespace xemfg_standalone
