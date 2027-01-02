#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// When the standalone host shows each frame. No Windows types: tests/standalone/pacer_test.cpp runs it against made-up games.
//
// A game's pictures come unevenly, and the frames made between two of them are ready some time after the second. Shown as they come, they
// would stutter. So the pacer keeps two slow numbers: the beat of the game (its period and phase, followed by a filter that lets little of
// the jitter through) and the lead, how long after the beat the first frame of a group is ready at worst lately. A group starts at beat +
// lead and its frames are a period / frames apart.
//
// The gains were searched for on made-up games: jitter around a steady beat, frame times that vary on their own (the beat then wanders), long
// and short frames in turn, hitches, and frame rates that drift or change at once. A picture close to the beat hardly moves it, one that is
// far off moves it a lot more, so it follows a change without starting over, which every viewer would see.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>

namespace xemfg_standalone
{

// The game's beat: its period and when the next picture is due, by the pictures that came
class Beat
{
public:
	explicit Beat(int64_t ticksPerSecond) noexcept : second(ticksPerSecond > 0 ? ticksPerSecond : 1) {}

	void Reset() noexcept
	{
		valid = false;
		intervals = 0u;
	}

	// The game showed a picture at `at`. False: the beat was lost (the first one, a pause, a hitch, another frame rate), nothing before counts
	bool Follow(int64_t at) noexcept
	{
		const double interval = static_cast<double>(at - lastAt);
		const bool pause = valid && (interval <= 0.0 || interval > static_cast<double>(second) * kPauseSeconds);
		if (!valid || pause)
		{
			// One period to go by is all there is, or none
			const double known = pause || intervals == 0u ? 0.0 : period;
			valid = true;
			lastAt = at;
			intervals = 0u;
			period = known > 0.0 ? known : static_cast<double>(second) / 60.0;
			beat = static_cast<double>(at);
			return false;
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
			return false;
		}
		beat += off * Gain(off);
		period += off * kPeriodGain;
		return true;
	}

	double At() const noexcept { return beat; }       // when the last picture was due
	double Period() const noexcept { return period; }
	double Interval() const noexcept { return last; } // between the last two pictures
	bool Known() const noexcept { return valid; }
	int64_t Second() const noexcept { return second; }

	// How much of its distance to a picture the beat gives in
	double Gain(double off) const noexcept
	{
		const double share = off / period;
		return (std::min)(kBeatGain + kBeatGainFar * share * share, kBeatGainMost);
	}

private:
	static constexpr double kPauseSeconds = 0.25;
	static constexpr double kLost = 1.2; // of a period
	static constexpr double kBeatGain = 0.045;
	static constexpr double kBeatGainFar = 2.5;
	static constexpr double kBeatGainMost = 0.4;
	static constexpr double kPeriodGain = 0.10;
	static constexpr double kMedianGain = 0.07;
	static constexpr double kAgree = 0.05;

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

	int64_t second;
	bool valid = false;
	uint32_t intervals = 0u;
	int64_t lastAt = 0;
	double period = 0.0, beat = 0.0, last = 0.0;
	std::array<double, 7> history{};
};

// How long after the beat what is shown can be ready. It goes up at once and comes down slowly: a frame that isn't ready in time is worse than
// one that waits
class Lead
{
public:
	void Set(double needed) noexcept { lead = needed; }
	// most: no more than this is needed, and likely less
	void Follow(double needed, bool most = false) noexcept { lead += (needed - lead) * (needed > lead ? kUp : most ? kDownQuick : kDown); }
	double Get() const noexcept { return lead; }
	// To copy a frame and hand it to the display
	static double Margin(int64_t ticksPerSecond) noexcept { return static_cast<double>(ticksPerSecond) * 0.0004; }

private:
	static constexpr double kUp = 0.2, kDown = 0.005, kDownQuick = 0.06;
	double lead = 0.0;
};

// The copy of a frame into the display's buffer takes longer at one time than at another, and what follows it is shown that much later. So it is
// made ahead of the frame's moment, and all that is left to do then is to hand it over. This is how far ahead: as long as it took lately at most,
// and a little more
class CopyRoom
{
public:
	explicit CopyRoom(int64_t ticksPerSecond) noexcept : second(static_cast<double>(ticksPerSecond > 0 ? ticksPerSecond : 1)) {}

	// took: from its beginning until the graphics card was through with it. Not there in time: how long it had
	void Took(int64_t took, bool inTime) noexcept
	{
		const double t = inTime ? static_cast<double>(took) : (std::max)(longest, static_cast<double>(took)) * 1.5;
		longest = (std::min)(t > longest ? t : longest + (t - longest) * kDown, second * kMost);
	}
	int64_t Get() const noexcept { return static_cast<int64_t>(std::clamp(longest + second * kMore, second * kLeast, second * kMost)); }

private:
	static constexpr double kLeast = 0.001, kMost = 0.006, kMore = 0.0003, kDown = 0.02;
	double second, longest = 0.0;
};

// How far frame index of count even steps is. The far half is what's left of the near one's mirror to the last bit, so two frames that are made together
// (Generator::MakePair) are the same as one by one
constexpr float EvenShare(uint32_t index, uint32_t count) noexcept
{
	const auto far_ = [count](uint32_t i) { return static_cast<float>(i) / static_cast<float>(count + 1u); };
	return index * 2u > count ? far_(index) : 1.0f - far_(count + 1u - index);
}

// The frame that is made in one pass with frame index of count even steps: the one as far from the newer picture as that one is from the older. 0: none.
// Two at once are quicker than one after the other, but the nearer one is there later. pairs: FrayxelPairs in the ini. 1: the first frame, which
// is waited for, is made alone. 2: every pair
constexpr uint32_t PartnerOf(uint32_t index, uint32_t count, uint32_t pairs) noexcept
{
	const uint32_t other = count + 1u - index;
	return index < other && pairs != 0u && (index != 1u || pairs > 1u) ? other : 0u;
}

struct GroupPlan
{
	int64_t first = 0; // when the first frame is due
	int64_t step = 0;  // from one frame to the next
	bool restarted = false; // the beat was lost (a pause, a hitch): nothing before this group counts
};

class Pacer
{
public:
	explicit Pacer(int64_t ticksPerSecond) noexcept : beat(ticksPerSecond) {}

	void Reset() noexcept
	{
		beat.Reset();
		lead.Set(0.0);
	}

	// The game showed the newer picture of a group at `at`, the group's first frame can be shown from `ready` on. waited: it was waited for. Else it was there already when the last group
	// was through, nobody knows since when, and what is shown is later than it has to be: after a game's hitch that went on for half a minute
	GroupPlan Plan(int64_t at, int64_t ready, uint32_t frames, bool waited = true) noexcept
	{
		frames = frames ? frames : 1u;
		ready = (std::max)(ready, at);
		GroupPlan plan{};
		const double margin = Lead::Margin(beat.Second());
		if (!beat.Follow(at))
		{
			lead.Set(static_cast<double>(ready - at) + margin); // show it as soon as it's there
			plan.restarted = true;
			fresh = kFresh;
			neededBefore = 0.0;
			return Finish(plan, ready, frames, 0.0);
		}
		// The picture that the beat starts with often stands alone, and is there much sooner than one with frames before it. Following from there
		// takes twenty groups, and all of them are shown as they come meanwhile
		const double needed = static_cast<double>(ready) - beat.At() + margin;
		if (fresh != 0u && needed > lead.Get())
			lead.Set(needed);
		else if ((std::min)(needed, neededBefore) > lead.Get() + beat.Period() * kFar)
			lead.Set((std::min)(needed, neededBefore)); // more than the first few were that quick, or the work has become heavier: two in a row are believed
		else
			lead.Follow(needed, !waited);
		neededBefore = needed;
		fresh -= fresh != 0u;

		// What the beat will give in by next time is shared out over this group's frames instead of falling between two groups
		const double left = static_cast<double>(at) - beat.At();
		return Finish(plan, ready, frames, left * beat.Gain(left));
	}

	double PeriodTicks() const noexcept { return beat.Known() ? beat.Period() : 0.0; }

private:
	static constexpr double kWaitMost = 0.8; // of a period, or of one and a half of the last interval
	static constexpr double kStepMost = 1.5; // of the time between the two pictures
	static constexpr uint32_t kFresh = 3u;
	static constexpr double kFar = 0.2; // of a period: the beat itself is off by less

	GroupPlan Finish(GroupPlan plan, int64_t ready, uint32_t frames, double more) noexcept
	{
		const double period = beat.Period(), last = beat.Interval();
		double span = period + more, first = beat.At() + lead.Get();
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

	Beat beat;
	Lead lead;
	int64_t lastFrame = 0;
	uint32_t fresh = 0u; // of the first groups of a beat, how many are left
	double neededBefore = 0.0; // the group before this one
};

// The other way to do it (PaceByGame): not an even beat, but every frame as long after the moment of the game's time that it shows as every other one.
// What a game moves between two pictures goes by how long the first one took, so where its pictures take long and short in turn, frames that come evenly
// show a motion that isn't even. This only works if that moment is known: the game began to work on the picture then.
//
// The delay is what nearly all of the last pictures needed until their frames were there. A single late one doesn't raise it, that one comes late and the
// next are where they should be. Several late ones in a row do: then the work has become more. After FgClock of ORBITA-FG (GPL-3.0)
class MomentPacer
{
public:
	explicit MomentPacer(int64_t ticksPerSecond) noexcept : ms(static_cast<double>(ticksPerSecond > 0 ? ticksPerSecond : 1) / 1000.0) {}

	void Reset() noexcept { count = next = late = 0u; }

	// The two pictures' moments, and from when on the group's first frame can be shown
	GroupPlan Plan(int64_t before, int64_t moment, int64_t ready, uint32_t frames) noexcept
	{
		GroupPlan plan{};
		const double interval = static_cast<double>(moment - before), share = interval / static_cast<double>(frames ? frames : 1u);
		if (frames == 0u || interval <= 0.0 || interval > kPauseMs * ms) // a pause or a cut: as they come
		{
			Reset();
			plan.first = (std::max)(ready, lastFrame);
			plan.step = static_cast<int64_t>(std::clamp(share, 0.0, 20.0 * ms));
			plan.restarted = true;
			lastFrame = plan.first + plan.step * static_cast<int64_t>(frames ? frames - 1u : 0u);
			return plan;
		}
		const double need = static_cast<double>(ready - before) - share;
		needs[next] = need;
		next = (next + 1u) % kKept;
		if (count == 0u)
			delay = need + kMarginMs * ms;
		count = (std::min)(count + 1u, kKept);
		late = need > delay ? late + 1u : 0u;
		if (late >= kBelieved)
		{
			double most = need;
			for (uint32_t i = 1u; i < (std::min)(late, count); ++i)
				most = (std::max)(most, needs[(next + 2u * kKept - 1u - i) % kKept]);
			needs[0] = most;
			next = count = 1u;
			late = 0u;
		}
		// A little at a time: the motion is slower or quicker by a hundredth then, and nothing jumps
		const double was = delay;
		delay = std::clamp(Wanted(), delay - interval * kDown, delay + interval * kUp);
		const double first = static_cast<double>(before) + share + was + (delay - was) / static_cast<double>(frames);
		plan.step = static_cast<int64_t>(share + (delay - was) / static_cast<double>(frames));
		// Not before it's there, and not on top of the frame before
		plan.first = (std::max)({ static_cast<int64_t>(first), ready, lastFrame + static_cast<int64_t>((std::min)(share * 0.25, ms)) });
		if (static_cast<double>(plan.first) > first + 0.5) // a late one: those behind it are where they belong again
			plan.step = frames > 1u ? (std::max)(static_cast<int64_t>((first + static_cast<double>(plan.step) * (frames - 1u) - static_cast<double>(plan.first)) / (frames - 1u)),
				static_cast<int64_t>((std::min)(share * 0.25, ms))) : plan.step;
		lastFrame = plan.first + plan.step * static_cast<int64_t>(frames - 1u);
		return plan;
	}
	double DelayMs() const noexcept { return count != 0u ? delay / ms : 0.0; }

private:
	static constexpr uint32_t kKept = 48u, kBelieved = 3u;
	static constexpr double kPauseMs = 150.0, kMarginMs = 0.3, kMostOverMs = 2.0, kInTime = 0.97, kDown = 0.01, kUp = 0.1;

	double Wanted() const noexcept
	{
		std::array<double, kKept> s = needs;
		std::sort(s.begin(), s.begin() + count);
		const double usual = s[count / 2u], most = s[(std::min)(count - 1u, static_cast<uint32_t>(kInTime * count))];
		return (std::min)(most, usual + kMostOverMs * ms) + kMarginMs * ms;
	}

	double ms;
	std::array<double, kKept> needs{};
	uint32_t count = 0u, next = 0u, late = 0u;
	double delay = 0.0;
	int64_t lastFrame = 0;
};

// Frames at a rate of their own instead of a number for each picture: one every `step`, whatever the game manages, each made for the moment
// that it is shown at.
//
// A picture is due a period after the one before it, so every moment between the two has a frame. That costs up to a step more latency than a
// fixed number of frames, where the first one is never needed at once. While the game's rate goes into the wanted one a whole number of times,
// pictures and moments are brought together: then the game's own pictures are shown again, and the step isn't needed
class SteadyPacer
{
public:
	static constexpr uint32_t kMost = 6u;
	struct Frame
	{
		double share = 1.0; // of the way from the picture before to this one. 1: this one itself
		int64_t due = 0;
	};
	struct Plan
	{
		std::array<Frame, kMost> frames{};
		uint32_t count = 0u; // 0: the game is quicker than the frames are wanted, this picture falls between two of them
		bool restarted = false;
	};

	explicit SteadyPacer(int64_t ticksPerSecond) noexcept : beat(ticksPerSecond) {}

	void Reset() noexcept
	{
		beat.Reset();
		shownTo = next = usual = 0.0;
		together = false;
	}

	// The game showed a picture at `at`. work: how long the last ones took until their first frame was ready. step: from one frame to the next.
	// most: frames for one picture. flash: a moment at which the display takes a new frame, 0 when it isn't known or the step isn't the
	// display's. alone: nothing is to be made between this picture and the one before it
	Plan Next(int64_t at, int64_t work, double step, uint32_t most, int64_t flash, bool alone) noexcept
	{
		most = (std::max)(1u, (std::min)(most, kMost));
		Plan plan{};
		const double margin = Lead::Margin(beat.Second()), ready = static_cast<double>(at + work) + margin;
		if (!beat.Follow(at) || alone || shownTo == 0.0)
		{
			lead.Set(static_cast<double>(work) + margin);
			offset = usual = 0.0;
			together = false;
			plan.restarted = true;
			plan.count = 1u;
			next = (std::max)(ready, next);
			plan.frames[0] = { 1.0, static_cast<int64_t>(next) };
			shownTo = next;
			next += step;
			return plan;
		}
		const double period = beat.Period();
		lead.Follow(ready - beat.At());
		const bool all = step * static_cast<double>(most) < period; // as many as there may be, which goes with the beat
		if (all)
		{
			step = period / static_cast<double>(most);
			flash = 0;
		}
		if (flash != 0) // between two of the display's moments, so that a frame that is a little early or late still falls on the same one
			next -= Nearest(next - static_cast<double>(flash) - step * 0.5, step) * kGain;

		const double ratio = period / step;
		usual += (ratio - usual) * (usual > 0.0 ? 0.03 : 1.0);
		const double whole = std::floor(usual + 0.5);
		together = whole >= 1.0 && std::fabs(usual - whole) < whole * (together ? 0.015 : 0.007);
		const double from = shownTo, due = beat.At() + lead.Get() + period;
		double to = due + offset;
		if (together)
		{
			const double off = Nearest(to - next, step); // of the picture to the nearest moment
			if (flash == 0)
			{
				next += off * (all ? 0.3 : kGain);
				offset += (-0.9 * step - offset) * kGain;
			}
			else
			{
				// The moments are the display's, so it is the picture that moves: to one of them within a step before it would be due
				double wanted = offset - off;
				if (wanted > 0.1 * step)
					wanted -= step;
				else if (wanted < -step)
					wanted += step;
				offset += (wanted - offset) * kGain;
			}
			if (std::fabs(off) < 0.35 * step)
				to = next + step * std::floor((to - next) / step + 0.5);
		}
		else
			offset -= offset * 0.1;
		to = (std::max)(to, from + period * 0.25);

		next = (std::max)(next, from + step * 0.05);
		for (; next <= to + step * 0.001 && plan.count < most; next += step)
		{
			const double share = (next - from) / (to - from);
			plan.frames[plan.count++] = { share > 1.0 - kOwn ? 1.0 : share, static_cast<int64_t>(next) };
		}
		if (next <= to)
			next += step * (std::floor((to - next) / step) + 1.0);
		shownTo = to;
		return plan;
	}

private:
	static constexpr double kGain = 0.05;
	static constexpr double kOwn = 0.04; // of the way: nearer than that the game's own picture is as good

	// How far something is from the nearest of the steps
	static double Nearest(double off, double step) noexcept { return off - step * std::floor(off / step + 0.5); }

	Beat beat;
	Lead lead;
	double shownTo = 0.0; // when the last picture is, or would be, on the display
	double next = 0.0;    // when the next frame is due
	double offset = 0.0;  // of the pictures, while they are together with the moments: down to a step sooner
	double usual = 0.0;   // frames for a picture, slowly
	bool together = false;
};

// A picture that comes long after the one before it: whatever moved is too far off for frames between the two, and they'd only make a late
// picture later. It is shown alone. Two in a row at most: after that the game is slow, and gets its frames again. The rule is Longshot's
// (gpu/vk/framegen_auto.h, GPL-3.0-or-later)
class Hitch
{
public:
	bool Is(double intervalMs) noexcept
	{
		if (!(intervalMs > 0.0))
			return false;
		const bool late = usual > 0.0 && intervalMs > kLeastMs && intervalMs > usual * 2.0;
		if (late && inARow < kMostInARow)
		{
			++inARow;
			return true;
		}
		inARow = 0u;
		usual += (intervalMs - usual) * (usual > 0.0 && !late ? 0.125 : 1.0); // slow now, not in a while: the next ones aren't late again
		return false;
	}
	void Reset() noexcept { *this = {}; }

private:
	static constexpr double kLeastMs = 50.0;
	static constexpr uint32_t kMostInARow = 2u;
	double usual = 0.0;
	uint32_t inARow = 0u;
};

// A game that stood still for a moment has more pictures ready than can be shown behind it, and every one of them gets its frames and its place in the line: where the graphics card only
// just keeps up, the line never gets shorter, and what the player does is seen a tenth of a second late from then on. So a picture that has a newer one behind it already is shown by
// itself, and the time that its frames would have had brings the next ones forward. Never two in a row, so that there is motion between the pictures meanwhile.
// It's for what a stop leaves behind, so there are only so many of them, and a new one every now and then: a card that is too slow all the time has one waiting behind every picture, and
// half of them would have no frames
class CatchUp
{
public:
	// waiting: pictures that the game has finished since this one
	bool Is(uint32_t waiting) noexcept
	{
		left = (std::min)(left + kBack, kMost);
		last = waiting != 0u && !last && left >= 1.0;
		left -= last ? 1.0 : 0.0;
		return last;
	}
	void Reset() noexcept { last = false; }

private:
	static constexpr double kMost = 12.0, kBack = 1.0 / 30.0; // for each picture
	double left = kMost;
	bool last = false;
};

// Under so many pictures a second, ten if nothing else is asked for, nothing is made between them. What moved is somewhere else entirely by then, and a frame would show it for longer
// than the eye needs to see that it's wrong. A single long picture is no slow game: the next ones have their frames again at once
class Crawl
{
public:
	// True: nothing between this picture and the one before it. least: pictures a second, 0 for never
	bool Is(double intervalMs, uint32_t least = 10u) noexcept
	{
		if (!(intervalMs > 0.0) || least == 0u)
			return false;
		const double most = 1000.0 / least;
		if (intervalMs > most)
		{
			slow += slow < kSlowInARow ? 1u : 0u;
			quick = 0u;
			return true;
		}
		quick = intervalMs < 0.9 * most ? quick + 1u : 0u; // about as many as that isn't to and fro
		if (slow >= kSlowInARow && quick < kQuickInARow)
			return true;
		slow = 0u;
		return false;
	}
	void Reset() noexcept { *this = {}; }

private:
	static constexpr uint32_t kSlowInARow = 2u, kQuickInARow = 4u;
	uint32_t slow = 0u, quick = 0u;
};

// The multiplier by itself: as many frames as the display can show of what the game manages, fewer when the graphics card can't make them
// in time. A change waits until it has been the right one for a while, longer after a step up that had to be taken back. After Longshot's
// Auto (gpu/vk/framegen_auto.h and framegen_rows.h, GPL-3.0-or-later)
class AutoMultiplier
{
public:
	static constexpr uint32_t kLeast = 2u, kMost = 4u;

	uint32_t Current() const noexcept { return now; }
	void Reset() noexcept { *this = {}; }

	// intervalMs: between the last two pictures of the game. heldMs: how much of it the limiter held the game back. workMs: what the graphics
	// card took to make the last group's frames, 0: not known. slowed: the limiter may slow the game down a little for the next multiplier
	uint32_t Next(double intervalMs, double heldMs, double workMs, double refreshHz, bool slowed) noexcept
	{
		if (!(intervalMs > 0.0) || intervalMs > 250.0)
			return now;
		Smooth(interval, intervalMs);
		Smooth(own, (std::max)(intervalMs - (std::max)(heldMs, 0.0), 1.0));
		if (workMs > 0.0)
			Smooth(cost, workMs / static_cast<double>(now - 1u));
		if (sinceUp < kQuickMs)
			sinceUp += intervalMs;
		else
			patience = 1.0;

		const double refresh = refreshHz >= 20.0 && refreshHz <= 1000.0 ? refreshHz : 60.0;
		const double fits = refresh * (slowed ? 1.1 : 1.005) * own / 1000.0;
		const auto share = [&](uint32_t frames) { return cost * static_cast<double>(frames - 1u) / interval; };
		uint32_t wanted = now;
		const bool busy = share(now) > kTooMuch;
		if (busy || fits < static_cast<double>(now))
			wanted = (std::max)(now - 1u, kLeast);
		else if (fits >= static_cast<double>(now + 1u) && share(now + 1u) < kEnough)
			wanted = (std::min)(now + 1u, kMost);
		if (wanted == now)
		{
			waited = 0.0;
			return now;
		}
		if (wanted != next)
			waited = 0.0;
		next = wanted;
		waited += intervalMs;
		if (waited < (wanted < now ? kDownMs : kUpMs * patience))
			return now;
		if (wanted < now && busy && sinceUp < kQuickMs)
			patience = (std::min)(patience * 2.0, 8.0);
		sinceUp = wanted > now ? 0.0 : kQuickMs;
		waited = 0.0;
		now = wanted;
		return now;
	}

private:
	static constexpr double kTooMuch = 0.72, kEnough = 0.6; // of the time between two pictures
	static constexpr double kDownMs = 500.0, kUpMs = 2000.0, kQuickMs = 4000.0;

	static void Smooth(double& value, double sample) noexcept { value += (sample - value) * (value > 0.0 ? 0.125 : 1.0); }

	uint32_t now = kLeast, next = kLeast;
	double interval = 0.0, own = 0.0, cost = 0.0, waited = 0.0, sinceUp = kQuickMs, patience = 1.0;
};

// The game's shortest frame, in ticks, while frames are wanted `step` apart: no more pictures than frames, and a picture that is nearly a whole
// number of steps long is made one, so that the game's own pictures are shown. own: what the game needs for a picture when nothing holds it
inline double SteadyInterval(double step, double own) noexcept
{
	const double whole = std::ceil(own / step - 0.0005);
	return whole > 1.0 && whole * step <= own * 1.04 ? whole * step : step;
}

// At a steady rate (TargetFps): a game that is quick enough by itself needs no frames, which would take the graphics card's time and a whole picture of delay for nothing. It's
// told by what the game needs for a picture when nothing holds it, so the limit of the display doesn't hide it. A little to spare, for a while: each change back and forth is a small jolt
class OwnPace
{
public:
	// own: what the game needs for a picture, on average. step: from one wanted frame to the next. interval: between the last two pictures. last: what the game needed for the last one,
	// 0 when it isn't known. All in ms. True: the game does it alone
	bool Next(double own, double step, double interval, double last = 0.0) noexcept
	{
		if (!(own > 0.0) || !(step > 0.0) || !(interval > 0.0))
			return alone;
		// An average takes dozens of pictures to follow a game that is slower all at once, at 5 of them a second that's for seconds. So pictures that are too slow one after another
		// count too, where one long one by itself is only a hitch
		const double quick = step / (alone ? (std::max)(own, last) : own);
		waited = (alone ? quick < kLeave : quick > kEnter) ? waited + (alone ? (std::min)(interval, kLeaveMs * 0.5) : interval) : 0.0;
		lasted += interval;
		if (waited < (alone ? kLeaveMs : kEnterMs * patience))
			return alone;
		if (alone) // it was wrong soon: the next time it takes longer to be believed
			patience = lasted < kSoonMs ? (std::min)(patience * 2.0, kMostPatience) : 1.0;
		alone = !alone;
		waited = lasted = 0.0;
		return alone;
	}
	bool Alone() const noexcept { return alone; }
	void Reset() noexcept { *this = {}; }

private:
	static constexpr double kEnter = 1.03, kLeave = 0.99, kEnterMs = 1500.0, kLeaveMs = 250.0, kSoonMs = 15000.0, kMostPatience = 16.0;
	double waited = 0.0, lasted = 0.0, patience = 1.0;
	bool alone = false;
};

// Which pictures are compared with the one before. A game that is held to 30 pictures a second often shows each of them twice, and frames
// between two that are the same stand still, then the next ones jump. Looking at every picture costs a wait for the graphics card, so it is only
// done all the time while there are such pictures: 16 in a row without one, and it looks for a few now and then. The rule is Magpie's dynamic
// detection (src/Magpie.Core/FrameSourceBase.cpp, GPL-3.0)
class RepeatWatch
{
public:
	bool Looks() const noexcept { return looking; } // whether the next picture is to be compared with this one

	// After every picture. same: it was compared, and is the one before
	void Next(bool same) noexcept
	{
		if (same)
		{
			looking = true;
			left = kLooks;
			skips = 1u;
			++times;
			return;
		}
		each[pictures++ % each.size()] = times;
		times = 1u;
		if (--left != 0u)
			return;
		looking = !looking;
		if (looking)
			left = (78u - 4u * skips) / 7u; // 10 at first, 2 in the end
		else
		{
			left = skips;
			skips = (std::min)(skips + 1u, kSkips);
		}
	}

	// How often the game shows a picture, at least. A scene that stands still for a while isn't such a game
	uint32_t Times() const noexcept
	{
		return *std::min_element(each.begin(), each.end());
	}

	void Reset() noexcept { *this = {}; }

private:
	static constexpr uint32_t kLooks = 16u, kSkips = 16u;
	bool looking = true;
	uint32_t left = kLooks, skips = 1u, times = 1u, pictures = 0u;
	std::array<uint32_t, 4> each{ 1u, 1u, 1u, 1u };
};

// Whether the graphics card has room for the frames beside the game. One slow scene isn't worth a word
class Overload
{
public:
	// intervalMs: between two pictures. workMs: how long the graphics card was at the frames between them. True: it is too much from now on
	bool Next(double intervalMs, double workMs) noexcept
	{
		if (!(intervalMs > 0.0) || intervalMs > 250.0)
			return false;
		share += (workMs / intervalMs - share) * (std::min)(intervalMs / 500.0, 1.0);
		const bool other = over ? share < kRoom : share > kFull;
		waited = other ? waited + intervalMs : 0.0;
		if (waited < kWaitMs)
			return false;
		waited = 0.0;
		over = !over;
		return over;
	}
	bool Is() const noexcept { return over; }
	double Share() const noexcept { return share; } // of the time between two pictures
	void Reset() noexcept { *this = {}; }

private:
	static constexpr double kFull = 0.9, kRoom = 0.75, kWaitMs = 3000.0;
	double share = 0.0, waited = 0.0;
	bool over = false;
};

// How many frames may be made between two pictures, by what the last groups cost. The first frame of a group costs more than the others: groups of
// different numbers show how much, and until there are some every frame is taken to cost the same
class FrameBudget
{
public:
	static constexpr uint32_t kLeast = 2u, kMost = 5u;

	void Next(double intervalMs, double workMs, uint32_t frames) noexcept
	{
		if (!(intervalMs > 0.0) || intervalMs > 250.0 || !(workMs > 0.0) || frames == 0u || frames > kMost)
			return;
		interval += (intervalMs - interval) * (interval > 0.0 ? 0.1 : 1.0);
		double& c = cost[frames];
		c += (workMs - c) * (c > 0.0 ? (workMs > c ? 0.3 : 0.1) : 1.0); // too many are worse than too few
		last = frames;
	}
	uint32_t Most() const noexcept
	{
		if (last == 0u)
			return kLeast;
		uint32_t low = last, high = last;
		for (uint32_t i = 1u; i <= kMost; ++i)
			if (cost[i] > 0.0)
			{
				low = (std::min)(low, i);
				high = (std::max)(high, i);
			}
		const double even = cost[last] / static_cast<double>(last);
		const double each = high > low ? (std::max)((cost[high] - cost[low]) / static_cast<double>(high - low), even * 0.2) : even;
		const double more = std::floor((interval * kRoom - cost[last]) / each);
		return static_cast<uint32_t>(std::clamp(static_cast<double>(last) + more, static_cast<double>(kLeast), static_cast<double>(kMost)));
	}
	void Reset() noexcept { *this = {}; }

private:
	static constexpr double kRoom = 0.85; // of the time between two pictures
	std::array<double, kMost + 1u> cost{};
	double interval = 0.0;
	uint32_t last = 0u;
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

// The same limit, waited for at the start of a picture. Limiter waits with a picture that is finished, and what the player did lies in it for as long.
// Here the game goes on just so long before the next picture is due as it needs for one, and what is left before that is due is kept small: `lead`
// comes down a little at a time while every one of the last pictures had more than that left, and goes up at once when one comes too late. The
// distance of the pictures stays Limiter's. A game that needs all of its time is never held here.
// After xiaohu-launcher's reflex/start.rs (larpxiaohu, GPL-3.0), which keeps a game's tick in step with the flip its frame will take
class LimitStart
{
public:
	explicit LimitStart(int64_t ticksPerSecond) noexcept : second(ticksPerSecond > 0 ? ticksPerSecond : 1) {}

	// A picture is finished at `now`. When it may be shown
	int64_t Shown(int64_t now, int64_t minimum) noexcept
	{
		const int64_t early = due - now; // below 0: too late
		if (minimum <= 0 || due == 0 || early > minimum || -early > second / 4 || minimum > interval + interval / 8 || minimum < interval - interval / 8)
		{
			due = minimum > 0 ? now + minimum : 0;
			interval = lead = (std::max)(minimum, int64_t{ 0 });
			count = 0u;
			return now;
		}
		interval = minimum;
		if (early < 0)
		{
			lead += std::clamp(second / kGoal - early, second / kUpLeast, second / kUpMost);
			count = 0u; // what was left before says nothing for the new lead
		}
		else
		{
			left[count++ % kPictures] = early;
			if (count >= kPictures)
			{
				const int64_t more = *std::min_element(left.begin(), left.end()) - second / kGoal;
				const int64_t down = more > second / kRoom ? (std::min)(more / 8, second / kDownMost) : 0;
				lead -= down;
				for (int64_t& l : left)
					l -= down;
			}
		}
		lead = std::clamp(lead, int64_t{ 0 }, minimum);
		const int64_t at = (std::max)(now, due);
		due = (std::max)(due, now - minimum / 8) + minimum; // late pictures don't earn a burst, as with Limiter
		return at;
	}
	// When the game may go on with its next picture
	int64_t GoesOn(int64_t now) const noexcept { return due == 0 ? now : (std::max)(now, due - lead); }
	double Lead() const noexcept { return static_cast<double>(lead) / static_cast<double>(second); }

private:
	// Parts of a second: 1.5 ms are to be left, more than 0.5 on top of that is taken away, up to 1 ms a picture. A late one adds 1 to 4 ms
	static constexpr int64_t kGoal = 667, kRoom = 2000, kDownMost = 1000, kUpLeast = 1000, kUpMost = 250;
	static constexpr size_t kPictures = 32u;
	std::array<int64_t, kPictures> left{};
	int64_t second, due = 0, interval = 0, lead = 0;
	size_t count = 0u;
};

// A game can wait before each picture until fewer than so many of its pictures are on their way to the display (DXGI's frame latency waitable object). With
// room for a single one it begins a picture only when the display has taken the one before, and it takes them at its own moments. The standalone holds a
// picture back until any moment between two of those, so what is left until the next one is lost to the game on top of that: the limit is missed now and
// then, and the game is slower than the limit and uneven. With a second picture on its way it isn't, and a third changes nothing more.
// When the game gets that one: with LowLatency at once, as the game can't work ahead by more than a picture there. Else when the limit holds some of its
// pictures back and others miss it. A game that the limit never touches is as fast as it is by itself, and one that never misses it has nothing to win:
// both stay as they are, as another picture on its way can be another picture of delay. Once it has it, it keeps it until the limit holds hardly any of
// its pictures, as in a scene that is too much for the graphics card: a few still come quickly there, behind a slow one.
// That the game waits for a picture that is held back, and that one more is enough, is DLSSNR-AMD's (nr_frame_latency.hpp, mochizuki0323, MIT)
class OneMore
{
public:
	static constexpr uint32_t kRoom = 2u; // pictures on their way that a game has room for then

	// With every picture that the front takes. limited: there is a shortest time for it. late: it came when that was over
	void Next(bool limited, bool late, bool oneAhead) noexcept
	{
		ahead = oneAhead;
		if (!limited)
		{
			misses = false;
			known = lates = 0u;
			return;
		}
		lates = lates << 1 | (late ? 1u : 0u);
		if (known < kPictures)
			++known;
		if (misses)
		{
			held += late ? 0u : 1u;
			if (++since < kForgets)
				return;
			misses = held >= kSome;
		}
		else
		{
			const auto n = static_cast<uint32_t>(std::popcount(lates));
			misses = known == kPictures && n >= kSome && n <= kPictures - kSome;
		}
		since = held = 0u;
	}
	bool Wanted() const noexcept { return ahead || misses; }

private:
	static constexpr uint32_t kPictures = 32u, kSome = 4u, kForgets = 128u;
	uint32_t lates = 0u, known = 0u; // a bit for each of the last pictures
	uint32_t since = 0u, held = 0u;  // once it is wanted: of up to kForgets pictures
	bool ahead = false, misses = false;
};

// The game's side as well: a game whose pictures take short and long in turn, as with a shadow map in every second one, is shown evenly but moves
// unevenly, as far in the short time as in the long one. Its short pictures are held back a little then: by a part of what they are short of, so
// that it costs two in a hundred pictures at most. Other games aren't touched. As the source pacing for Vulkan (src/vulkan/VulkanPolicy.h)
class Evener
{
public:
	explicit Evener(int64_t ticksPerSecond) noexcept : second(static_cast<double>(ticksPerSecond > 0 ? ticksPerSecond : 1)) {}

	// The game shows a picture and could go on at `now`. When it may
	int64_t Next(int64_t now) noexcept
	{
		const double took = static_cast<double>(now - last);
		const bool pause = last == 0 || took <= 0.0 || took > second * kPause;
		if (pause || (usual > 0.0 && took > usual * kHitch))
		{
			usual = pause ? 0.0 : usual * (1.0 + kGain * kHitch); // or the game is that slow from now on
			turns = 0u;
			side = 0;
			last = now;
			return now;
		}
		if (usual == 0.0)
			usual = took;
		const int here = took < usual * (1.0 - kSwing) ? -1 : took > usual * (1.0 + kSwing) ? 1 : 0;
		turns = here != 0 && here == -side ? turns + 1u : 0u;
		side = here;
		double hold = 0.0;
		if (turns >= kTurns && here < 0)
			hold = (std::min)({ usual - took, usual * kMost, second * kMostSeconds });
		last = now + static_cast<int64_t>(hold);
		usual += (took + hold - usual) * kGain;
		return last;
	}

private:
	static constexpr double kPause = 0.25, kHitch = 2.0;
	static constexpr double kSwing = 0.075;         // of the usual time: short or long
	static constexpr double kMost = 0.04, kMostSeconds = 0.0025;
	static constexpr double kGain = 0.06;
	static constexpr uint32_t kTurns = 4u;
	double second, usual = 0.0;
	int64_t last = 0;
	int side = 0;
	uint32_t turns = 0u;
};

// Room for a graphics card that is full. A picture that takes it longer than the others is late then, as nothing is left to make up for it, and the game
// stutters. A little slower and the pictures wait in its queue instead of the game for them. So the game is held to five in a hundred pictures
// less, again and again while it goes on, and gets them back one step after the other once it is calm. Two things have to come together: a card
// that works all the time, and pictures that come late. A full card alone is what a game without a limit looks like, and to hold it back would
// only cost pictures. Both are HSF's experience, as is the size of a step. Whether it helps is found out by trying: after two steps that didn't,
// the game has everything back and is left alone for a while
class EaseOff
{
public:
	// intervalMs: between two pictures of the game, 0: this one doesn't count. busy: the share of its time that the graphics card works, below 0
	// when it isn't known. How far the pictures are to be apart, in ms. 0: as the game likes
	double Next(double intervalMs, double busy) noexcept
	{
		if (!(intervalMs > 0.0) || intervalMs > kPauseMs)
		{
			if (intervalMs > kPauseMs) // a menu, or it loads
				window = {};
			return limit;
		}
		window.late += usual > 0.0 && intervalMs > usual * kLate && intervalMs > usual + kLateMs ? 1u : 0u;
		usual = usual == 0.0 ? intervalMs : usual + ((std::min)(intervalMs, usual * kLate) - usual) * kGain;
		++window.pictures;
		window.ms += intervalMs;
		window.busy += busy;
		window.known &= busy >= 0.0;
		if (window.ms >= kWindowMs && window.pictures >= kFewest)
			Judge(std::exchange(window, {}));
		return limit;
	}
	void Reset() noexcept { *this = {}; }

private:
	struct Window
	{
		double ms = 0.0, busy = 0.0;
		uint32_t pictures = 0u, late = 0u;
		bool known = true;
	};

	void Judge(const Window& w) noexcept
	{
		const double mean = w.ms / w.pictures, share = static_cast<double>(w.late) / w.pictures;
		const bool uneven = w.late >= kLateLeast && share >= kUneven;
		const bool full = w.known && w.busy / w.pictures >= (limit > 0.0 ? kStillFull : kFull);
		sinceUp += w.ms;
		if (limit == 0.0)
		{
			rest -= w.ms;
			bad = uneven && full && rest <= 0.0 ? bad + 1u : 0u;
			if (bad >= kInARow)
			{
				if (sinceUp > kLongAgoMs)
					patience = kPatienceMs;
				else
					patience = (std::min)(patience * 2.0, kPatienceMostMs);
				before = share;
				Down(mean);
			}
			return;
		}
		if (mean < limit * 0.97) // nobody holds the game: not from outside of it
		{
			GiveBack();
			rest = 1e300;
			return;
		}
		if (uneven)
		{
			calm = 0.0;
			if (++bad < kInARow)
				return;
			if (full && steps < kMostSteps && (steps < 2u || share < before * kHelps))
				Down((std::max)(mean, limit));
			else
				GiveBack();
			return;
		}
		bad = 0u;
		calm += w.ms;
		if (steps == 0u || calm < patience)
			return;
		calm = sinceUp = 0.0;
		--steps;
		limit = steps == 0u ? 0.0 : limit * kStep;
	}
	void Down(double ms) noexcept
	{
		limit = ms / kStep;
		++steps;
		bad = 0u;
		calm = 0.0;
	}
	void GiveBack() noexcept
	{
		limit = calm = 0.0;
		steps = bad = 0u;
		rest = restNext;
		restNext = (std::min)(restNext * 2.0, kRestMostMs);
	}

	static constexpr double kPauseMs = 250.0;
	static constexpr double kLate = 1.25, kLateMs = 2.0, kGain = 0.1; // a picture is late: against the usual time
	static constexpr double kWindowMs = 2500.0;                       // the card's load is known once a second, and for the second before
	static constexpr uint32_t kFewest = 40u, kLateLeast = 3u, kInARow = 2u, kMostSteps = 3u;
	static constexpr double kUneven = 0.04;                 // of the pictures are late
	static constexpr double kFull = 0.95, kStillFull = 0.85; // a game that is held already has some room
	static constexpr double kStep = 0.95, kHelps = 0.7;
	static constexpr double kPatienceMs = 10'000.0, kPatienceMostMs = 160'000.0, kLongAgoMs = 60'000.0; // before a step is taken back
	static constexpr double kRestMs = 60'000.0, kRestMostMs = 960'000.0;                               // after steps that didn't help
	Window window;
	double limit = 0.0, usual = 0.0, before = 0.0, calm = 0.0, sinceUp = 1e300, patience = kPatienceMs, rest = 0.0, restNext = kRestMs;
	uint32_t steps = 0u, bad = 0u;
};

// The game's side with LowLatency. Where the graphics card is what holds a game up, the game works ahead of it: what the player did waits in the
// graphics card's queue with the picture. Nothing is lost if the game begins its next picture later, as long as that picture's work is there when the
// graphics card is through with the one before. So where the game's call comes back it is held for a part of the time that its pictures wait. How long
// is learned from picture to picture, from what every API has: when the game went on, and when the graphics card was through with the picture that it
// had just shown. How much of the wait stays and how fast it follows are what LarpSandwich Native found (GPL-3.0-or-later).
// It goes up slowly and down at once: a graphics card that was through before the game even went on had nothing to do meanwhile, and every picture
// that is held then is one that is missing. After a pause or a hitch it doesn't go up until a few pictures have come as they usually do.
// What moves in the game moves by the time between two of these moments, and no pacer behind it makes that even again. The graphics card is through
// a little sooner or later each time, so a held game doesn't follow that at once: it goes on where the last pictures' beat has it, and is half as
// far off that as the hold would have it. That a held game keeps a beat is Tequila's idea (GPL-3.0-or-later)
class Holder
{
public:
	explicit Holder(int64_t ticksPerSecond) noexcept : second(static_cast<double>(ticksPerSecond > 0 ? ticksPerSecond : 1)) {}

	// The graphics card was through with a picture at `at`. 0: nobody saw when
	void Through(uint64_t number, int64_t at) noexcept
	{
		const Past& p = past[number % kPast];
		if (number == 0u || p.number != number || at == 0 || works <= 0.0)
			return;
		const double early = static_cast<double>(at - p.wentOn), wanted = (std::max)(works * kLead, second * kLeastSeconds);
		if (rest != 0u && early > wanted)
			return;
		hold = std::clamp(hold + (early - wanted) * (early < 0.0 ? 1.0 : kGain), 0.0, second * kMostSeconds);
	}

	// The game called for this picture at `called`, and could go on with the next one at `now`. When it is to
	int64_t Next(uint64_t number, int64_t called, int64_t now) noexcept
	{
		const double took = static_cast<double>(called - wentOn);
		if (wentOn == 0 || took < 0.0 || took > second * kPauseSeconds)
		{
			hold = works = 0.0;
			steps = 0u;
			rest = wentOn == 0 ? 0u : kRest;
		}
		else if (works > 0.0 && took > works * kHitch && hitches < kHitches) // more of them, and the game is that slow now
		{
			rest = kRest;
			++hitches;
		}
		else
		{
			works += (took - works) * (works == 0.0 ? 1.0 : kGain);
			rest -= rest != 0u;
			hitches = 0u;
		}
		const int64_t before = wentOn;
		wentOn = now + static_cast<int64_t>(hold);
		if (steps >= kSteps && hold > 0.0 && rest == 0u)
		{
			const double beat = Beat(), off = static_cast<double>(wentOn - before) - beat;
			if (off > -kFarSeconds * second) // else the scene has become that much lighter: nothing is kept waiting for the old beat
				wentOn = (std::max)(now, before + static_cast<int64_t>(beat + off * kFollows));
		}
		if (before != 0)
			apart[steps++ % kSteps] = static_cast<double>(wentOn - before);
		past[number % kPast] = { number, wentOn };
		return wentOn;
	}
	double Seconds() const noexcept { return hold / second; }

private:
	static constexpr double kLead = 0.85, kLeastSeconds = 0.004; // of the game's own time for a picture: that much before the graphics card needs it, it goes on
	static constexpr double kGain = 0.15;
	static constexpr double kMostSeconds = 0.15, kPauseSeconds = 0.25, kHitch = 3.0;
	static constexpr double kFollows = 0.5, kFarSeconds = 0.008;
	static constexpr uint32_t kRest = 4u, kHitches = 3u;
	static constexpr size_t kPast = 8u, kSteps = 9u;
	// Between the last pictures, without the two longest and the two shortest
	double Beat() const noexcept
	{
		auto of = apart;
		std::sort(of.begin(), of.end());
		return (of[2] + of[3] + of[4] + of[5] + of[6]) / 5.0;
	}
	struct Past
	{
		uint64_t number;
		int64_t wentOn;
	};
	std::array<Past, kPast> past{};
	std::array<double, kSteps> apart{};
	size_t steps = 0u; // since the last pause
	double second, hold = 0.0, works = 0.0;
	int64_t wentOn = 0;
	uint32_t rest = 0u, hitches = 0u;
};

// The same from outside the game, which can't be held back there. When its pictures come much sooner than `minimum` apart, only every second,
// third, ... one is taken, so that those which are stay as even as the game's
class Thinner
{
public:
	// at: when the picture was there. False: it is left out
	bool Take(int64_t at, int64_t minimum) noexcept
	{
		const int64_t since = at - last;
		const bool goesOn = last != 0 && since > 0 && (apart == 0.0 || static_cast<double>(since) < 4.0 * apart); // else a pause
		last = at;
		if (goesOn)
			apart = apart == 0.0 ? static_cast<double>(since) : apart + (static_cast<double>(since) - apart) / 16.0;
		else
			count = 0u;
		const double fits = minimum > 0 && apart > 0.0 ? static_cast<double>(minimum) / apart : 1.0;
		// A little too quick is the display's to drop. Half as quick again and it is one out of two. Not to and fro between two of them
		if (std::fabs(fits - each) > 0.6)
		{
			each = static_cast<uint32_t>((std::clamp)(fits + 0.5, 1.0, 16.0));
			count = 0u;
		}
		return count++ % each == 0u;
	}
	uint32_t OneOf() const noexcept { return each; }

private:
	int64_t last = 0;
	double apart = 0.0;
	uint32_t each = 1u, count = 0u;
};

} // namespace xemfg_standalone
