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
// The gains were searched for on made-up games: jitter around a steady beat, frame times that vary on their own (the beat then wanders), long
// and short frames in turn, hitches, and frame rates that drift or change at once. A picture close to the beat hardly moves it, one that is
// far off moves it a lot more, so it follows a change without starting over, which every viewer would see.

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
			plan.restarted = true;
			return Finish(plan, ready, frames, 0.0);
		}

		const bool changed = Measure(interval);
		last = interval;
		lastAt = at;

		// The beat goes on by a period and gives in to where the picture really came a little at a time
		beat += period;
		const double off = static_cast<double>(at) - beat;
		if (changed || off > period * kLost || off < -period * kLost)
		{
			beat = static_cast<double>(at); // another frame rate at once, or a hitch
			lead = static_cast<double>(ready - at) + Margin();
			plan.restarted = true;
			return Finish(plan, ready, frames, 0.0);
		}
		beat += off * Gain(off);
		period += off * kPeriodGain;

		// The lead goes up at once and comes down slowly: a frame that isn't ready in time is worse than one that waits
		const double needed = static_cast<double>(ready) - beat + Margin();
		if (needed > lead)
			lead += (needed - lead) * kLeadUp;
		else
			lead += (needed - lead) * kLeadDown;

		// What the beat will give in by next time is shared out over this group's frames instead of falling between two groups
		const double left = static_cast<double>(at) - beat;
		return Finish(plan, ready, frames, left * Gain(left));
	}

	double PeriodTicks() const noexcept { return valid ? period : 0.0; }

private:
	static constexpr double kPauseSeconds = 0.25;
	static constexpr double kLost = 1.2; // of a period
	static constexpr double kBeatGain = 0.045;
	static constexpr double kBeatGainFar = 2.5;
	static constexpr double kBeatGainMost = 0.4;
	static constexpr double kPeriodGain = 0.10;
	static constexpr double kMedianGain = 0.07;
	static constexpr double kAgree = 0.05;
	static constexpr double kLeadUp = 0.2;
	static constexpr double kLeadDown = 0.005;
	static constexpr double kWaitMost = 0.8; // of a period, or of one and a half of the last interval
	static constexpr double kStepMost = 1.5; // of the time between the two pictures

	double Margin() const noexcept { return static_cast<double>(second) * 0.0004; } // to copy it and hand it to the display

	// How much of its distance to a picture the beat gives in
	double Gain(double off) const noexcept
	{
		const double share = off / period;
		return (std::min)(kBeatGain + kBeatGainFar * share * share, kBeatGainMost);
	}

	// The period is the median of the last intervals, so one long frame doesn't move it, smoothed. Two in a row that agree on another
	// frame rate are believed: true
	bool Measure(double interval) noexcept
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
			return false;
		}
		const double before = history[(intervals - 2u) % history.size()];
		const bool faster = interval < period * 0.75 && before < period * 0.75, slower = interval > period * 1.33 && before > period * 1.33;
		if ((faster || slower) && (std::max)(interval, before) - (std::min)(interval, before) < (interval + before) * 0.5 * kAgree)
		{
			period = (interval + before) * 0.5;
			history.fill(period);
			intervals = static_cast<uint32_t>(history.size());
			return true;
		}
		period += (median - period) * kMedianGain;
		return false;
	}

	GroupPlan Finish(GroupPlan plan, int64_t ready, uint32_t frames, double more) noexcept
	{
		double span = period + more, first = beat + lead;
		if (!plan.restarted)
		{
			// Whatever the beat says: a group doesn't wait for long, and isn't drawn out over much more time than its pictures are apart
			span = (std::min)(span, last * kStepMost);
			first = (std::min)(first, static_cast<double>(ready) + (std::min)(period, last * 1.5) * kWaitMost);
		}
		const double step = span / static_cast<double>(frames);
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
	double period = 0.0, beat = 0.0, lead = 0.0, last = 0.0;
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
