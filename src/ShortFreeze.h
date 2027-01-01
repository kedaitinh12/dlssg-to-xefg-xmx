#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A game that stands still for a moment: from a fifth of a second to two seconds without a frame, and then it goes on. A long frame's line in the log
// (LongFrames.h) can't say what it waited for, as that is over by then. So the threads are looked at while it stands (ThreadStacks.h), and what they did
// is only told if the game goes on in time: a menu or a loading screen has no frames either, but for longer. Without Windows, so that CI tests it.

#include <algorithm>
#include <cstdint>
#include <utility>

class ShortFreeze
{
public:
	static constexpr uint32_t kLook = 50u; // ms from one look to the next
	enum class Do : uint8_t
	{
		Nothing,
		Take, // it stands still now: see what the threads do, and keep that
		Tell, // it went on: what was kept goes into the log
		Drop, // it was something else
	};

	// now, last: ms of one clock, and when the game's last frame was, 0 for none
	Do Look(uint64_t now, uint64_t last) noexcept
	{
		if (last == 0u || last < seen || now < last)
		{
			seen = since = 0u;
			return std::exchange(taken, false) ? Do::Drop : Do::Nothing;
		}
		if (last != seen)
		{
			stood = seen != 0u ? last - seen : kLong;
			seen = last;
			if (stood >= kLong)
			{
				since = last;
				usual = 0.0;
				return std::exchange(taken, false) ? Do::Drop : Do::Nothing;
			}
			if (!std::exchange(taken, false))
			{
				usual += (static_cast<double>(stood) - usual) / 8.0;
				return Do::Nothing;
			}
			++told;
			return Do::Tell;
		}
		const uint64_t still = now - seen;
		if (taken)
			return still < kLong ? Do::Nothing : (taken = false, Do::Drop);
		if (still < kShort || still >= kLong || static_cast<double>(still) < 3.0 * usual || seen - since < kSteady || told >= kMostTold || takes >= kMostTaken ||
			(takes != 0u && now - takenAt < kApart))
			return Do::Nothing;
		taken = true;
		++takes;
		takenAt = now;
		into = still;
		return Do::Take;
	}
	uint64_t Stood() const noexcept { return stood; } // with Tell: how long, to about a look
	uint64_t Into() const noexcept { return into; }   // and how long it had stood when it was looked at

private:
	static constexpr uint64_t kShort = 200u, kLong = 2000u, kSteady = 5000u, kApart = 10000u; // ms. kSteady: after a menu or a load a game still stutters
	static constexpr uint32_t kMostTold = 10u, kMostTaken = 60u;                               // in a run
	uint64_t seen = 0u, since = 0u, stood = 0u, into = 0u, takenAt = 0u;
	double usual = 0.0; // from one frame to the next, as far as the looks can tell
	uint32_t told = 0u, takes = 0u;
	bool taken = false;
};
