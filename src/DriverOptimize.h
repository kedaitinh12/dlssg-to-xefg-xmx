#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// NVIDIA's driver watches new shaders run and compiles them again in the background with what it saw, but gives up while it thinks that the CPU
// has no time for it. The same shaders then stay slow for as long as the game runs, a rewritten warp above all. Asked for measurements at any
// cost it doesn't give up. That holds for the whole device, the game's shaders too, so it's only asked while a rewritten warp runs, and then for as
// long as frames are generated: left to the driver again an RTX card took 0.95 ms for what had been 0.66 ms within four seconds, and it never came
// down (Valarck's log of such a card). His v24 didn't ask any more, and an RTX 5080 took 0.86 ms for a generated frame instead of 0.56: 205 FPS
// instead of 210 at 3X, though 147 instead of 145 at 2X. So v24.1 asks again, with a switch, and so does this mod.
// After Valarck82/Delta-FG (Build 98, v22 and v25, GPL-3.0), see NOTICE.md. No Windows headers: tests/vulkan_runtime/policy_test.cpp has it too.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

// How many pipelines of the generator were created, XeFG's own (one for a context) and the mod's
inline std::atomic<uint32_t> xefg_pipelines_created{ 0u };

class DriverOptimize
{
public:
	static constexpr uint64_t kIntervalMs = 1000u;  // the driver is asked once a second,
	static constexpr uint64_t kQuietMs = 30000u;    // until it wanted no more frames for this long
	static constexpr uint64_t kLongestMs = 120000u; // or this has gone by
	static constexpr uint64_t kWatchMs = 60000u;    // and the generator's time is in the log for this long after
	static constexpr uint64_t kIdleMs = 10000u;     // no frame for this long: a game may stop generating them without a word

	enum class Call : uint8_t
	{
		None,
		Ask,   // for measurements at any cost
		Leave  // it to the driver again
	};

	// For a frame. created: xefg_pipelines_created, a new one starts it again. hold: a rewritten warp runs, and it goes on for as long as that is so
	Call Next(uint64_t now, bool enabled, uint32_t created, bool hold = false) noexcept
	{
		if (!usable)
			return Call::None;
		if (holds && !hold) // from here on as without one
			wanted = false;
		holds = hold;
		lastFrame = now;
		if (!begun || seen != created || !enabled)
		{
			begun = true;
			seen = created;
			wanted = true;
			since = moreAt = now;
		}
		if (enabled && (wanted || hold))
			return on && now - at < kIntervalMs ? Call::None : Call::Ask;
		return on ? Call::Leave : Call::None;
	}

	// What came of the call. more: the driver wants to see more frames. Whether that is news
	bool Answer(uint64_t now, Call call, bool worked, bool more) noexcept
	{
		const bool nowOn = call == Call::Ask && worked;
		const bool news = !worked || nowOn != on || (nowOn && more != wantsMore);
		usable = worked;
		on = nowOn;
		wantsMore = more;
		at = now;
		if (!on)
			return news;
		if (news || wanted) // not for as long as it's held: that has the graphics card timed all along
			watchUntil = now + kWatchMs;
		if (more)
			moreAt = now;
		if (now - moreAt >= kQuietMs || now - since >= kLongestMs)
			wanted = false;
		return news;
	}

	// It isn't this device's or driver's to give
	void Never() noexcept { usable = false; }
	// The frames have stopped: it's the driver's again until the next one
	bool Idle(uint64_t now) const noexcept { return on && now > lastFrame && now - lastFrame >= kIdleMs; }
	bool On() const noexcept { return on; }
	bool Watches(uint64_t now) const noexcept { return now < watchUntil; }

private:
	bool usable = true, begun = false, on = false, wanted = false, wantsMore = false, holds = false;
	uint32_t seen = 0u;
	uint64_t at = 0u, since = 0u, moreAt = 0u, watchUntil = 0u, lastFrame = 0u;
};

// The graphics card's time for a generated frame, told when it isn't what it was any more
class TimeChange
{
public:
	static constexpr uint32_t kFrames = 60u;
	static constexpr double kChange = 0.1;

	// Of one frame. 0, or the average of the last ones once that is a tenth off what was told before
	double Add(double ms) noexcept
	{
		if (!(ms > 0.0) || !std::isfinite(ms))
			return 0.0;
		sum += ms;
		if (++frames < kFrames)
			return 0.0;
		const double average = sum / frames;
		sum = 0.0;
		frames = 0u;
		if (told > 0.0 && std::fabs(average / told - 1.0) <= kChange)
			return 0.0;
		return told = average;
	}

private:
	double sum = 0.0, told = 0.0;
	uint32_t frames = 0u;
};
