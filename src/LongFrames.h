#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The few frames that took far longer than those before them, and how much of that was this mod's own work. A player feels these and not the average, and
// a log that only has the average can't say whether the mod, the game or something else was slow. The idea is Bloody's (hustler-pc's render/slow.rs,
// GPL-3.0-or-later). Without Windows, so that CI tests it.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

class LongFrames
{
public:
	struct Long
	{
		bool is = false;
		double tookMs = 0.0, usualMs = 0.0, ownMs = 0.0; // own: of tookMs, the time in this mod's calls
		uint32_t others = 0u;                            // long ones since the last that was told of
	};

	// A call of the game's into this mod, or OptiScaler's: from when to when, in ms. first: the first for one of the game's frames
	Long Call(bool first, double from, double to) noexcept
	{
		Long said;
		if (first)
		{
			const double took = from - last, own = std::exchange(spent, 0.0);
			if (last > 0.0 && took > 0.0 && took < kPause)
				said = Frame(took, (std::min)(own, took), from);
			else
				count = 0u; // a menu, a loading screen: another scene comes
			last = from;
		}
		spent += (std::max)(to - from, 0.0);
		return said;
	}

private:
	Long Frame(double took, double own, double now) noexcept
	{
		Long said;
		if (count >= kLeast)
		{
			auto sorted = lately;
			const size_t n = (std::min)(count, kKept);
			std::nth_element(sorted.begin(), sorted.begin() + n / 2u, sorted.begin() + n);
			const double usual = sorted[n / 2u];
			if (took > (std::max)(usual * kTimes, usual + kMore))
			{
				if (told < kMostTold && now - toldAt >= kApart)
				{
					said = { true, took, usual, own, others };
					others = 0u;
					toldAt = now;
					++told;
				}
				else
					++others;
			}
		}
		lately[count++ % kKept] = took;
		return said;
	}

	static constexpr double kPause = 2000.0, kTimes = 2.5, kMore = 20.0, kApart = 5000.0; // ms
	static constexpr size_t kKept = 63u, kLeast = 30u;
	static constexpr uint32_t kMostTold = 60u; // in a run
	std::array<double, kKept> lately{};
	size_t count = 0u;
	double last = 0.0, spent = 0.0, toldAt = -kApart;
	uint32_t others = 0u, told = 0u;
};
