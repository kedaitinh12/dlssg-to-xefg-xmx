// SPDX-License-Identifier: GPL-3.0-or-later
//
// The standalone host's pacing (src/standalone/PacerPolicy.h) on made-up games: how even the shown frames come out, how much later than
// they could be, and what a hitch or another frame rate does. Build: g++ -std=c++20 -O2 -I ../../src pacer_test.cpp
#include "standalone/CardPolicy.h"
#include "standalone/HostSettings.h"
#include "standalone/InterfacePolicy.h"
#include "standalone/MeasurePolicy.h"
#include "standalone/PacerPolicy.h"
#include "standalone/SceneTally.h"
#include "standalone/front/FsrCards.h"
#include "standalone/front/OldPixels.h"
#include "standalone/TestRunPolicy.h"
#include "Timing/HolderPolicy.h"
#include "standalone/outside/OutsidePolicy.h"
#include "standalone/scene/KnownTaa.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <random>
#include <tuple>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace xemfg_standalone;

namespace
{
int gChecks = 0, gFailed = 0;
#define CHECK(c) do { ++gChecks; if (!(c)) { ++gFailed; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

constexpr int64_t kSecond = 10'000'000; // as QueryPerformanceCounter has it

struct Result
{
	double unevenPercent = 0.0; // spread of the shown intervals against their mean
	double naivePercent = 0.0;  // the same, had each group started when it was ready
	double waitMs = 0.0;        // how long after it was ready a group starts, on average
	double worstMs = 0.0;
	uint32_t early = 0u, backwards = 0u;
};

// jitter: of the game's frame time, as a share. gpu: ms from the picture to the first frame, and its spread
Result Run(double fps, double jitter, double gpuMs, double gpuSpreadMs, uint32_t frames, uint32_t seed)
{
	std::mt19937 rng(seed);
	std::normal_distribution<double> noise(0.0, 1.0);
	Pacer pacer(kSecond);
	std::vector<double> shown, naive;
	double at = 1e9;
	Result r{};
	double waits = 0.0;
	uint32_t groups = 0u;
	for (int i = 0; i < 1200; ++i)
	{
		const double frame = kSecond / fps * (1.0 + std::clamp(noise(rng), -3.0, 3.0) * jitter);
		at += frame;
		const double ready = at + (gpuMs + std::abs(noise(rng)) * gpuSpreadMs) * kSecond / 1000.0;
		const auto p = pacer.Plan(static_cast<int64_t>(at), static_cast<int64_t>(ready), frames);
		if (p.first < static_cast<int64_t>(ready)) ++r.early;
		if (i < 200) continue;
		if (!shown.empty() && static_cast<double>(p.first) <= shown.back()) ++r.backwards;
		for (uint32_t f = 0; f < frames; ++f)
		{
			shown.push_back(static_cast<double>(p.first + p.step * f));
			naive.push_back(ready + kSecond / fps / frames * f);
		}
		const double wait = (static_cast<double>(p.first) - ready) * 1000.0 / kSecond;
		waits += wait;
		r.worstMs = std::max(r.worstMs, wait);
		++groups;
	}
	const auto spread = [](const std::vector<double>& t) {
		double mean = (t.back() - t.front()) / static_cast<double>(t.size() - 1u), sum = 0.0;
		for (size_t i = 1; i < t.size(); ++i) sum += std::pow(t[i] - t[i - 1] - mean, 2.0);
		return 100.0 * std::sqrt(sum / static_cast<double>(t.size() - 1u)) / mean;
	};
	r.unevenPercent = spread(shown);
	r.naivePercent = spread(naive);
	r.waitMs = waits / groups;
	return r;
}

// The first groups after a picture that stood alone (a hitch, a cut, a loading screen), which is ready much sooner than one with frames before it.
// How uneven they are, as a share of what they were if each started when it is ready. Over many games: there is little to see in twenty groups.
// quick: so many groups after it are ready as soon as it was
double AfterAlone(double fps, double jitter, double gpuMs, double aloneMs, uint32_t frames, int quick = 0)
{
	const auto ticks = [](double ms) { return ms * kSecond / 1000.0; };
	double shown = 0.0, naive = 0.0;
	for (uint32_t seed = 1u; seed <= 400u; ++seed)
	{
		std::mt19937 rng(seed);
		std::uniform_real_distribution<double> any(-1.0, 1.0);
		Pacer pacer(kSecond);
		double at = 1e9, last[2]{};
		pacer.Reset(); // as the host does for it
		pacer.Plan(static_cast<int64_t>(at), static_cast<int64_t>(at + ticks(aloneMs)), 1u);
		for (int i = -quick; i < 20; ++i)
		{
			at += kSecond / fps * (1.0 + any(rng) * jitter);
			const double ready = at + ticks(i < 0 ? aloneMs : gpuMs);
			const auto p = pacer.Plan(static_cast<int64_t>(at), static_cast<int64_t>(ready), frames);
			for (uint32_t f = 0u; f < frames; ++f)
			{
				const double now[2] = { static_cast<double>(p.first + p.step * f), ready + kSecond / fps / frames * f };
				if (i > 0 || (i == 0 && f > 0u))
				{
					shown += std::fabs(now[0] - last[0] - kSecond / fps / frames);
					naive += std::fabs(now[1] - last[1] - kSecond / fps / frames);
				}
				last[0] = now[0];
				last[1] = now[1];
			}
		}
	}
	return shown / naive;
}

struct Steady
{
	double fps = 0.0;          // that are shown
	double unevenPercent = 0.0;
	double latePercent = 0.0;  // of the frames weren't ready when they were due
	double strayMs = 0.0;      // how far a frame is from where it belongs in the game's time, on average
	double latencyMs = 0.0;
	double ownPercent = 0.0;   // are the game's own pictures
	uint32_t backwards = 0u, most = 0u;
};

// Frames at a rate of their own. wander: how much the game's rate goes up and down, as a share. vblank: the display takes a frame every step
Steady RunSteady(double fps, double jitter, double wander, double workMs, double spreadMs, double target, uint32_t most, bool vblank, uint32_t seed)
{
	std::mt19937 rng(seed);
	std::normal_distribution<double> noise(0.0, 1.0);
	SteadyPacer pacer(kSecond);
	const double step = kSecond / target, flash = 123'456.0;
	double at = 1e9, before = 0.0, work = 0.0, last = 0.0, lastContent = 0.0;
	std::vector<double> shown, content;
	Steady r{};
	uint32_t late = 0u, own = 0u;
	while (at < 1e9 + 40.0 * kSecond)
	{
		before = at;
		at += kSecond / (fps * (1.0 + wander * std::sin(at / kSecond * 0.7))) * (1.0 + std::clamp(noise(rng), -2.5, 2.5) * jitter);
		const auto plan = pacer.Next(static_cast<int64_t>(at), static_cast<int64_t>(work), step, most, vblank ? static_cast<int64_t>(flash) : 0, false);
		work = (workMs + std::abs(noise(rng)) * spreadMs) * kSecond / 1000.0;
		r.most = std::max(r.most, plan.count);
		for (uint32_t i = 0; i < plan.count; ++i)
		{
			const double due = static_cast<double>(plan.frames[i].due), ready = at + work, on = std::max(due, ready);
			const double shows = before + (at - before) * plan.frames[i].share;
			if (due <= last || shows <= lastContent) ++r.backwards;
			last = due;
			lastContent = shows;
			if (at < 1e9 + 10.0 * kSecond) continue;
			late += ready > due;
			own += plan.frames[i].share == 1.0;
			shown.push_back(vblank ? flash + std::ceil((on - flash) / step) * step : on);
			content.push_back(shows);
		}
	}
	const double n = static_cast<double>(shown.size()), mean = (shown.back() - shown.front()) / (n - 1.0);
	r.fps = kSecond / mean;
	for (size_t i = 0; i < shown.size(); ++i)
	{
		r.latencyMs += (shown[i] - content[i]) * 1000.0 / kSecond / n;
		if (i) r.unevenPercent += std::fabs(shown[i] - shown[i - 1u] - mean) / mean * 100.0 / n;
	}
	for (size_t i = 15; i + 15 < shown.size(); ++i)
	{
		double usual = 0.0; // of the frames around it: a slow change isn't seen
		for (size_t k = i - 15; k <= i + 15; ++k)
			usual += (shown[k] - content[k]) / 31.0;
		r.strayMs += std::fabs(shown[i] - content[i] - usual) * 1000.0 / kSecond / n;
	}
	r.latePercent = 100.0 * late / n;
	r.ownPercent = 100.0 * own / n;
	return r;
}
// The host as it goes around: a game with three slots for its pictures, two groups that the host works on, a graphics card that does one thing after another, and a display that shows
// the frames in their turn. After ten seconds the game stands still, and what it does then comes late for 0.4 s, as a card that loads something does
struct Loop
{
	double latencyBefore = 0.0, latencyAfter = 0.0; // ms from a picture to the moment that it's shown itself: 5 s before the stop, and 10 to 15 s behind it
	double shownAfter = 0.0;                        // frames a second then
	double uneven[2]{};                             // ms from one frame to the next, off from their mean on average: 1 to 10 s behind it, and the last of the times above
	uint32_t lostBefore = 0u, lostAfter = 0u;       // the game's pictures that had no slot, in the same times
};
Loop Around(double periodMs, double frameMs, double firstMs, uint32_t multiplier, double stopMs, bool catches)
{
	constexpr double kMs = kSecond / 1000.0;
	constexpr size_t kPictures = 2100u, kStop = 600u, kSlots = 3u;
	std::mt19937 rng(3);
	std::vector<int64_t> pictures;
	double t = 100.0 * kMs;
	for (size_t i = 0u; i < kPictures; ++i)
	{
		t += periodMs * kMs * (1.0 + 0.02 * (static_cast<double>(rng() % 200u) / 100.0 - 1.0)) + (i == kStop ? stopMs * kMs : 0.0);
		pictures.push_back(static_cast<int64_t>(t));
	}
	struct Handed
	{
		size_t picture;
		int64_t slotFree = INT64_MAX;
	};
	std::vector<Handed> handed;
	Pacer pacer(kSecond);
	Hitch hitch;
	CatchUp catchUp;
	Loop loop{};
	double late[2]{};
	uint32_t shown[2]{}, all[2]{};
	std::vector<double> gaps[2];
	const auto when = [&](size_t picture) { return picture >= kStop - 300u && picture < kStop ? 0 : picture >= kStop + 600u && picture < kStop + 900u ? 1 : -1; };
	int64_t workerFree = 0, cardFree = 0, shownLast = 0, lastAt = 0, groupFree[2]{};
	size_t next = 0u, taken = 0u;
	while (taken < handed.size() || next < kPictures)
	{
		const auto take = [&] { return taken < handed.size() ? (std::max)({ workerFree, pictures[handed[taken].picture], groupFree[taken % 2u] }) : INT64_MAX; };
		for (; next < kPictures && pictures[next] <= take(); ++next)
		{
			const size_t n = handed.size();
			if (n < kSlots || (n - kSlots < taken && handed[n - kSlots].slotFree <= pictures[next]))
				handed.push_back({ next });
			else if (const int w = when(next); w >= 0)
				++(w ? loop.lostAfter : loop.lostBefore);
		}
		if (taken >= handed.size())
			continue;
		const size_t picture = handed[taken].picture;
		const int64_t at = pictures[picture], begins = take();
		const double slower = begins > pictures[kStop] && begins < pictures[kStop] + static_cast<int64_t>(400.0 * kMs) && stopMs > 0.0 ? 3.0 : 1.0;
		const bool alone = hitch.Is(lastAt ? static_cast<double>(at - lastAt) / kMs : 0.0), behind = catches && catchUp.Is(static_cast<uint32_t>(handed.size() - taken - 1u));
		lastAt = at;
		const uint32_t frames = taken == 0u || alone || behind ? 1u : multiplier;
		int64_t card = (std::max)(cardFree, begins) + static_cast<int64_t>(firstMs * slower * kMs);
		handed[taken].slotFree = (std::max)(cardFree, begins) + static_cast<int64_t>(0.3 * kMs);
		std::vector<int64_t> done; // the game's own picture needs no work, but the generator sees every one: one frame is made where none is shown
		for (uint32_t i = 1u; i <= frames; ++i)
		{
			card += i < frames || frames == 1u ? static_cast<int64_t>(frameMs * slower * kMs) : 0;
			done.push_back(frames == 1u ? (std::max)(cardFree, begins) : card);
		}
		cardFree = card;
		const int64_t ready = (std::max)(done[0], shownLast);
		if (frames == 1u)
			pacer.Reset();
		const GroupPlan plan = pacer.Plan(at, ready, frames, !catches || done[0] > shownLast);
		int64_t last = ready;
		for (uint32_t i = 0u; i < frames; ++i)
		{
			const int64_t before = last;
			last = (std::max)({ last, plan.first + plan.step * static_cast<int64_t>(i), done[i] });
			if (const int part = picture >= kStop + 60u && picture < kStop + 600u ? 0 : picture >= kStop + 600u && picture < kStop + 900u ? 1 : -1; part >= 0)
				gaps[part].push_back(static_cast<double>(last - (i == 0u ? shownLast : before)) / kMs);
		}
		if (const int w = when(picture); w >= 0)
		{
			late[w] += static_cast<double>(last - at) / kMs;
			shown[w] += frames;
			++all[w];
		}
		shownLast = groupFree[taken % 2u] = last;
		workerFree = begins + static_cast<int64_t>(0.5 * kMs);
		++taken;
	}
	loop.latencyBefore = late[0] / (std::max)(all[0], 1u);
	loop.latencyAfter = late[1] / (std::max)(all[1], 1u);
	loop.shownAfter = shown[1] / (300.0 * periodMs / 1000.0);
	for (int part = 0; part < 2; ++part)
	{
		double mean = 0.0;
		for (const double g : gaps[part])
			mean += g / static_cast<double>(gaps[part].size());
		for (const double g : gaps[part])
			loop.uneven[part] += std::fabs(g - mean) / static_cast<double>(gaps[part].size());
	}
	return loop;
}
// A game that is quick enough for a steady rate by itself
void Alone()
{
	constexpr double kStep = 1000.0 / 144.0;
	const auto after = [](OwnPace& pace, double own, double interval, double ms) { // how long until it changes its mind, in ms
		const bool was = pace.Alone();
		for (double t = interval; t <= ms; t += interval)
			if (pace.Next(own, kStep, interval) != was)
				return t;
		return -1.0;
	};
	OwnPace pace;
	CHECK(after(pace, 1000.0 / 100.0, 10.0, 60000.0) < 0.0 && after(pace, 1000.0 / 144.0, kStep, 60000.0) < 0.0); // not by a hair
	const double in = after(pace, 1000.0 / 160.0, kStep, 60000.0);
	CHECK(pace.Alone() && in > 1400.0 && in < 1600.0);
	CHECK(after(pace, 1000.0 / 146.0, kStep, 60000.0) < 0.0); // and it stays while it's enough
	for (int i = 0; i < 20; ++i)
		pace.Next(15.0, kStep, 15.0);
	CHECK(!pace.Alone()); // 0.3 s of slow pictures
	OwnPace back;
	double last = 0.0;
	for (int i = 0; i < 4; ++i) // it goes back and forth: each time it is waited for longer
	{
		const double waits = after(back, 1000.0 / 160.0, kStep, 60000.0);
		CHECK(waits > last * 1.5);
		last = waits;
		CHECK(after(back, 1000.0 / 130.0, 1000.0 / 130.0, 1000.0) > 0.0);
	}
	{
		OwnPace sudden; // 7 frames a second are wanted, and a game that needed 41 ms for a picture needs 200 from one to the next: the average is far behind
		for (int i = 0; i < 30; ++i)
			sudden.Next(41.0, 1000.0 / 7.0, 1000.0 / 7.0, 41.0);
		CHECK(sudden.Alone());
		CHECK(sudden.Next(49.0, 1000.0 / 7.0, 200.0, 200.0) && sudden.Next(47.0, 1000.0 / 7.0, 143.0, 41.0) && sudden.Next(55.0, 1000.0 / 7.0, 200.0, 200.0)); // a hitch now and then
		CHECK(!sudden.Next(62.0, 1000.0 / 7.0, 200.0, 200.0));                                                                                                  // two in a row aren't one
	}
	OwnPace none;
	CHECK(!none.Next(0.0, kStep, 7.0) && !none.Next(5.0, 0.0, 7.0) && !none.Next(5.0, kStep, 0.0));
}

void Stops()
{
	{
		CatchUp c;
		CHECK(!c.Is(0u) && c.Is(1u) && !c.Is(2u) && c.Is(1u) && !c.Is(0u) && c.Is(1u)); // never two in a row
		c.Reset();
		CHECK(c.Is(1u));
		uint32_t first = 0u, later = 0u; // one is always waiting: what a stop leaves is caught up with, and then nearly every picture has its frames
		for (uint32_t i = 0u; i < 600u; ++i)
			(i < 60u ? first : later) += c.Is(1u) ? 1u : 0u;
		CHECK(first >= 8u && later <= 20u);
	}
	std::printf("\nA stop of 0.2 s: the delay before it and ten seconds after it, in ms, without and with CatchUp\n");
	for (const auto& [name, period, frame, first, multiplier] : { std::tuple{ "60 pictures, 4x, a card with room", 16.7, 1.0, 1.5, 4u }, std::tuple{ "60 pictures, 4x, a card that just keeps up", 16.7, 3.0, 4.0, 4u },
			 std::tuple{ "60 pictures, 4x, a card that is too slow", 16.7, 4.5, 5.0, 4u }, std::tuple{ "100 pictures, 3x", 10.0, 1.0, 1.5, 3u } })
	{
		const Loop was = Around(period, frame, first, multiplier, 200.0, false), is = Around(period, frame, first, multiplier, 200.0, true);
		std::printf("  %-44s without %5.1f %5.1f, %5.1f shown a second, %3u lost, uneven by %.2f and %.2f ms   with %5.1f %5.1f, %5.1f, %3u, %.2f and %.2f\n", name, was.latencyBefore, was.latencyAfter,
			was.shownAfter, was.lostAfter, was.uneven[0], was.uneven[1], is.latencyBefore, is.latencyAfter, is.shownAfter, is.lostAfter, is.uneven[0], is.uneven[1]);
		CHECK(is.latencyAfter <= was.latencyAfter + 0.5 && is.latencyBefore <= was.latencyBefore + 0.5);
		CHECK(is.latencyAfter < is.latencyBefore * 1.3 + 1.0); // the stop is over and done with
		CHECK(is.lostAfter <= was.lostAfter && is.shownAfter > was.shownAfter * 0.93);
	}
}

} // namespace

int main(int argc, char**)
{
	const bool print = argc > 1;

	for (const auto& [fps, gpu, alone] : { std::array{ 5.2, 142.0, 41.0 }, std::array{ 30.0, 12.0, 2.0 }, std::array{ 60.0, 12.0, 2.0 }, std::array{ 60.0, 5.0, 1.0 }, std::array{ 120.0, 6.0, 1.0 } })
		for (const uint32_t frames : { 2u, 4u })
		{
			const double left = AfterAlone(fps, 0.2, gpu, alone, frames);
			if (print)
				std::printf("after a lone picture: %.0f fps, %.0f ms, %u frames: %.2f of the unevenness is left\n", fps, gpu, frames, left);
			CHECK(left < 0.9); // 0.95 to 1.17 where the lead has to climb from what the lone picture needed
			// More of them were quick than the three that are believed at once. A run of CI's had 12.3 % against the game's 10.9 % by that
			for (const int quick : { 3, 5, 8 })
			{
				const double after = AfterAlone(fps, 0.2, gpu, alone, frames, quick);
				if (print)
					std::printf("  after %d more that were as quick: %.2f\n", quick, after);
				CHECK(after < left + 0.1); // nearly as even as after one. 0.11 to 0.24 above it where the lead has to climb
			}
		}
	// Two frames in one pass: each frame is made once, the first alone unless it's asked for, and two that belong together are opposite to the last bit
	for (uint32_t count = 1u; count <= 5u; ++count)
		for (const uint32_t pairs : { 0u, 1u, 2u })
		{
			uint32_t passes = 0u, made = 0u;
			for (uint32_t i = 1u; i <= count; ++i)
			{
				const uint32_t other = PartnerOf(i, count, pairs), by = PartnerOf(count + 1u - i, count, pairs);
				CHECK(other == 0u || (other > i && other <= count && PartnerOf(other, count, pairs) == 0u));
				CHECK(EvenShare(i, count) + EvenShare(count + 1u - i, count) == 1.0f && 1.0f - EvenShare(i, count) == EvenShare(count + 1u - i, count));
				CHECK(std::fabs(EvenShare(i, count) - static_cast<double>(i) / (count + 1u)) < 1e-7);
				if (by == i)
					continue;
				++passes;
				made += other ? 2u : 1u;
			}
			CHECK(made == count && passes == count - (pairs == 0u ? 0u : pairs == 1u ? (count > 3u ? count / 2u - 1u : 0u) : count / 2u));
			CHECK(pairs == 2u || PartnerOf(1u, count, pairs) == 0u);
		}
	CHECK(EvenShare(1u, 1u) == 0.5f && EvenShare(2u, 3u) == 0.5f && EvenShare(3u, 5u) == 0.5f); // Frayxel's own pass for the middle

	// Which pictures had the game's own motion vectors and depth: a line at first, and then only for a change
	{
		SceneTally tally;
		std::vector<std::string> lines;
		double at = 100.0;
		const auto play = [&](double seconds, auto&& what) {
			for (int i = 0; i < static_cast<int>(seconds * 60.0); ++i, at += 1.0 / 60.0)
			{
				const SceneTally::What w = what(i);
				tally.Count(w, w == SceneTally::kNothing && i % 40 == 0, w == SceneTally::kDepth);
				if (const char* const line = tally.Line(at); *line)
					lines.push_back(line);
			}
		};
		play(20.0, [](int) { return SceneTally::kNothing; });
		CHECK(lines.empty());
		play(60.0, [](int) { return SceneTally::kVectors; });
		CHECK(lines.size() == 1u || lines.size() == 2u); // the first can have some of both
		CHECK(!lines.empty() && lines.back().find("0 nothing") != std::string::npos && lines.back().find("weren't") == std::string::npos);
		lines.clear();
		play(60.0, [](int i) { return i % 50 == 0 ? SceneTally::kDepth : SceneTally::kVectors; }); // one in fifty isn't worth a line
		CHECK(lines.empty());
		play(60.0, [](int i) { return i % 4 == 0 ? SceneTally::kNothing : i % 4 == 1 ? SceneTally::kDepth : SceneTally::kVectors; });
		CHECK(lines.size() == 1u || lines.size() == 2u);
		CHECK(!lines.empty() && lines.back().find("weren't drawn in time") != std::string::npos && lines.back().find("wasn't taken") != std::string::npos);
		if (print)
			std::printf("%s\n", lines.empty() ? "" : lines.back().c_str());
		lines.clear();
		play(60.0, [](int i) { return i / 60 % 2 != 0 ? SceneTally::kCamera : SceneTally::kVectors; }); // to and fro: never more often than the seconds allow
		CHECK(!lines.empty() && lines.size() <= 12u);
	}

	struct Case { double fps, jitter, gpuMs, gpuSpreadMs; uint32_t frames; };
	const Case cases[] = {
		{ 60, 0.00, 3.0, 0.0, 2 }, { 60, 0.03, 3.0, 0.3, 2 }, { 60, 0.08, 4.0, 0.5, 4 }, { 45, 0.10, 5.0, 0.8, 4 },
		{ 30, 0.05, 6.0, 1.0, 4 }, { 120, 0.05, 2.0, 0.2, 2 }, { 40, 0.12, 6.0, 1.0, 6 }, { 90, 0.02, 3.0, 0.2, 3 },
		{ 60, 0.18, 4.0, 0.5, 2 }, { 15, 0.20, 45.0, 1.5, 2 }, // as uneven as standalone_test's game on a busy machine
	};
	for (const Case& c : cases)
		for (uint32_t seed = 1; seed <= 5; ++seed)
		{
			const Result r = Run(c.fps, c.jitter, c.gpuMs, c.gpuSpreadMs, c.frames, seed);
			if (print && seed == 1)
				std::printf("%3.0f fps jitter %4.1f%% gpu %.1f+%.1f ms x%u: uneven %5.1f%% (as they come %5.1f%%), waits %.2f ms, worst %.2f\n", c.fps,
					c.jitter * 100, c.gpuMs, c.gpuSpreadMs, c.frames, r.unevenPercent, r.naivePercent, r.waitMs, r.worstMs);
			CHECK(r.early == 0u);
			CHECK(r.backwards == 0u);
			if (c.jitter == 0.0)
			{
				CHECK(r.unevenPercent < 0.5);
				CHECK(r.waitMs < 0.6);
				continue;
			}
			CHECK(r.unevenPercent < r.naivePercent * (c.jitter < 0.15 ? 0.55 : 0.7));
			// It has to wait for the pictures that come late, not much longer
			CHECK(r.waitMs < 1000.0 / c.fps * (c.jitter * 2.6 + 0.02) + c.gpuSpreadMs * 2.5 + 0.6);
		}

	// A steady game that drops from 60 to 30 pictures a second and comes back: a few groups later the step fits again
	{
		Pacer pacer(kSecond);
		int64_t at = 1'000'000'000;
		GroupPlan p{};
		const auto run = [&](double fps, int n) {
			for (int i = 0; i < n; ++i)
			{
				at += static_cast<int64_t>(kSecond / fps);
				p = pacer.Plan(at, at + 30'000, 2);
			}
		};
		run(60, 100);
		CHECK(std::abs(p.step - kSecond / 120) < 200);
		run(30, 4);
		CHECK(std::abs(p.step - kSecond / 60) < 3000);
		run(30, 60);
		CHECK(std::abs(p.step - kSecond / 60) < 400);
		CHECK(p.first - at < 45'000); // still close behind the picture
		run(60, 4);
		CHECK(std::abs(p.step - kSecond / 120) < 3000);
		run(60, 80);
		CHECK(p.first - at < 45'000);
	}

	// One long frame moves the group it makes late, not the beat for long
	{
		Pacer pacer(kSecond);
		int64_t at = 1'000'000'000;
		GroupPlan p{};
		const auto next = [&](int64_t interval) { at += interval; p = pacer.Plan(at, at + 30'000, 3); };
		for (int i = 0; i < 100; ++i) next(kSecond / 60);
		next(kSecond / 20);
		CHECK(p.restarted && p.first >= at + 30'000 && p.first < at + 60'000);
		for (int i = 0; i < 20; ++i) next(kSecond / 60);
		CHECK(!p.restarted && std::abs(p.step - kSecond / 180) < 300 && p.first - at < 60'000);
	}

	// A pause, a clock that stands still, one frame per picture
	{
		Pacer pacer(kSecond);
		const auto a = pacer.Plan(100, 200, 1);
		CHECK(a.restarted && a.first >= 200 && a.step == kSecond / 60);
		const auto b = pacer.Plan(100, 200, 0);
		CHECK(b.restarted && b.first >= a.first);
		const auto c = pacer.Plan(100 + kSecond * 5, 200 + kSecond * 5, 4);
		CHECK(c.restarted && c.first >= 200 + kSecond * 5);
	}

	// The limiter: never faster than the limit, no burst after a hitch, off with 0, and a clock that jumps back doesn't stop the game
	{
		Limiter limiter;
		int64_t now = 1000, last = 0;
		bool spaced = true;
		std::mt19937 rng(3);
		for (int i = 0; i < 500; ++i)
		{
			const int64_t at = limiter.Next(now, 10'000);
			if (i > 0 && at - last < 10'000 - 10'000 / 8 - 1) spaced = false;
			last = at;
			now = at + 2'000 + rng() % 7'000;
		}
		CHECK(spaced);
		CHECK(limiter.Next(now + 90'000, 10'000) == now + 90'000);
		CHECK(limiter.Next(now + 91'000, 10'000) >= now + 90'000 + 8'750);
		CHECK(limiter.Next(now, 0) == now);
		CHECK(limiter.Next(now, 10'000) == now);
		CHECK(limiter.Next(now - 1'000'000, 10'000) == now - 1'000'000);
	}

	// The thinner: every picture as long as the display has room for its frames or nearly so, else one out of two, three, ..., evenly, and not to and
	// fro when it could be either. A pause or another limit starts it over
	{
		const auto taken = [](double period, int64_t minimum, double jitter, int pictures, int& longest) {
			Thinner thinner;
			std::mt19937 rng(5);
			int took = 0, since = 0;
			longest = 0;
			for (int i = 0; i < pictures; ++i)
			{
				const double late = jitter * period * (static_cast<double>(rng() % 1000u) / 1000.0 - 0.5);
				const bool take = thinner.Take(1'000'000 + static_cast<int64_t>(period * i + late), minimum);
				if (i < 64) continue; // it has seen how quick the game is
				took += take;
				since = take ? 0 : since + 1;
				longest = (std::max)(longest, since);
			}
			return took;
		};
		int longest = 0;
		CHECK(taken(166'667, 0, 0.3, 1064, longest) == 1000); // no limit
		CHECK(taken(166'667, 138'889, 0.3, 1064, longest) == 1000); // 60 on 144 Hz with 2x
		CHECK(taken(133'000, 138'889, 0.3, 1064, longest) == 1000); // a little too quick
		CHECK(taken(83'333, 138'889, 0.3, 1064, longest) == 500 && longest == 1); // 120
		CHECK(taken(69'444, 138'889, 0.3, 1064, longest) == 500 && longest == 1); // 144
		CHECK(std::abs(taken(33'333, 138'889, 0.3, 1064, longest) - 250) <= 1 && longest == 3); // 300
		const int either = taken(92'593, 138'889, 0.5, 1064, longest); // one and a half
		CHECK(either == 1000 || (either == 500 && longest == 1));
		Thinner thinner;
		int64_t at = 1'000'000;
		for (int i = 0; i < 200; ++i) thinner.Take(at += 83'333, 138'889);
		CHECK(thinner.OneOf() == 2u);
		CHECK(thinner.Take(at += 5'000'000, 138'889)); // the first after a pause
		CHECK(thinner.Take(at += 83'333, 0) && thinner.OneOf() == 1u && thinner.Take(at += 83'333, 0)); // the limit is off
		CHECK(thinner.Take(at - 500'000, 0)); // a clock that jumps back
	}

	// The game's part of its window's picture
	{
		const Box part = GamesPart(816, 639, { 100, 100, 916, 739 }, { 108, 131, 908, 731 });
		CHECK((part == Box{ 8, 31, 808, 631 })); // a title bar and edges
		CHECK((GamesPart(1920, 1080, { 0, 0, 1920, 1080 }, { 0, 0, 1920, 1080 }) == Box{ 0, 0, 1920, 1080 })); // borderless
		CHECK((GamesPart(1366, 768, { -1366, 0, 0, 768 }, { -1366, 0, 0, 768 }) == Box{ 0, 0, 1366, 768 })); // a display to the left
		CHECK((GamesPart(800, 640, { 0, 0, 1200, 960 }, { 12, 48, 1188, 948 }) == Box{ 8, 32, 792, 632 })); // a window that Windows scales up
		CHECK((GamesPart(1000, 1000, { 10, 10, 1010, 1010 }, { 0, 0, 1020, 1020 }) == Box{ 0, 0, 1000, 1000 })); // never past the picture
		CHECK(GamesPart(0, 0, { 0, 0, 10, 10 }, { 0, 0, 10, 10 }).Width() == 0 && GamesPart(10, 10, {}, { 0, 0, 10, 10 }).Width() == 0 &&
			GamesPart(10, 10, { 0, 0, 10, 10 }, { 50, 50, 60, 60 }).Width() == 0);
		constexpr HotKey key = ReadHotKey(1607u);
		static_assert(key.key == 'G' && key.control && key.alt && !key.shift && ReadHotKey(0x178u).shift && ReadHotKey(0x178u).key == 0x78u);
	}

	// A hitch: no frames between two pictures far apart, twice at most. Slow isn't a hitch
	{
		Hitch hitch;
		bool any = false;
		for (int i = 0; i < 60; ++i) any |= hitch.Is(16.7);
		any |= hitch.Is(45.0);
		CHECK(!any);
		CHECK(hitch.Is(120.0));
		CHECK(hitch.Is(120.0));
		CHECK(!hitch.Is(120.0));
		any = false;
		for (int i = 0; i < 40; ++i) any |= hitch.Is(120.0);
		CHECK(!any);
		CHECK(!hitch.Is(150.0));
		CHECK(!hitch.Is(0.0));
		Hitch slow;
		any = false;
		for (int i = 0; i < 20; ++i) any |= slow.Is(33.3);
		CHECK(!any && !slow.Is(60.0) && slow.Is(80.0));
	}

	// Under ten pictures a second nothing is made between them, and it isn't to and fro around that. One long picture is no slow game
	{
		Crawl c;
		bool any = false;
		for (int i = 0; i < 60; ++i) any |= c.Is(i % 2 ? 99.0 : 60.0);
		CHECK(!any);
		CHECK(c.Is(300.0) && !c.Is(16.7) && !c.Is(16.7)); // one hitch
		bool all = true;
		for (int i = 0; i < 20; ++i) all &= c.Is(i % 2 ? 125.0 : 111.0);
		CHECK(all);
		int changes = 0;
		for (int i = 0; i < 200; ++i) changes += !c.Is(i % 2 ? 95.0 : 105.0);
		CHECK(changes == 0);
		CHECK(c.Is(80.0) && c.Is(80.0) && c.Is(80.0) && !c.Is(80.0) && !c.Is(80.0));
		CHECK(!c.Is(0.0));
		// Another limit, and none
		Crawl d;
		CHECK(d.Is(35.0, 30u) && d.Is(35.0, 30u) && d.Is(32.0, 30u) && !d.Is(35.0, 0u) && !d.Is(500.0, 0u));
	}

	// Pictures that take short and long in turn. own: ms the game needs for them. shared: what the short one is held back is taken off the long
	// one, as where that one waits for the graphics card, or it isn't
	{
		const auto run = [](double odd, double even, double jitter, bool shared, double& uneven, double& mostHeld) {
			std::mt19937 rng(7);
			std::normal_distribution<double> noise(0.0, 1.0);
			Evener e(kSecond);
			double at = 1e9, held = 0.0, sum = 0.0, before = 0.0;
			uneven = mostHeld = 0.0;
			int n = 0;
			for (int i = 0; i < 2000; ++i)
			{
				double own = (i % 2 ? odd : even) * (1.0 + std::clamp(noise(rng), -2.5, 2.5) * jitter);
				if (shared && held > 0.0) own -= held;
				const double ready = at + own * kSecond / 1000.0;
				const auto next = static_cast<double>(e.Next(static_cast<int64_t>(ready)));
				held = (next - ready) * 1000.0 / kSecond;
				const double took = (next - at) * 1000.0 / kSecond;
				at = next;
				if (i < 100) { before = took; continue; }
				mostHeld = std::max(mostHeld, held);
				uneven += std::fabs(took - before);
				before = took;
				sum += took;
				++n;
			}
			uneven /= n;
			return sum / n;
		};
		double uneven = 0.0, held = 0.0;
		const double costs = run(14.0, 19.0, 0.0, false, uneven, held);
		CHECK(costs > 16.7 && costs < 16.5 * 1.021 && uneven < 4.5 && held < 0.7);
		CHECK(run(14.0, 19.0, 0.0, true, uneven, held) < 16.51 && uneven < 3.8);
		CHECK(run(50.0, 80.0, 0.0, false, uneven, held) < 65.0 * 1.021 && held <= 2.51);
		CHECK(run(16.7, 16.7, 0.02, false, uneven, held) < 16.75 && held == 0.0); // steady, and nearly so
		run(16.0, 17.0, 0.0, false, uneven, held);
		CHECK(held == 0.0);
		CHECK(run(16.7, 16.7, 0.1, false, uneven, held) < 16.8); // uneven without a pattern: hardly ever
		// A pause, a hitch and another frame rate
		Evener e(kSecond);
		int64_t at = 1'000'000'000;
		const auto next = [&](double ms) { at += static_cast<int64_t>(ms * kSecond / 1000.0); const int64_t on = e.Next(at); const double by = static_cast<double>(on - at) * 1000.0 / kSecond; at = on; return by; };
		double last = 0.0;
		for (int i = 0; i < 40; ++i) last = next(i % 2 ? 14.0 : 19.0);
		CHECK(last > 0.5);
		CHECK(next(400.0) == 0.0 && next(14.0) == 0.0 && next(60.0) == 0.0 && next(14.0) == 0.0);
		for (int i = 0; i < 80; ++i) last = next(i % 2 ? 40.0 : 55.0);
		CHECK(last > 1.5);
	}

	// Room for a full graphics card. gpu: how long picture i takes it. ahead: how many pictures wait in its queue at most before the game does
	{
		struct Went { double fps = 0.0, late = 0.0; int held = 0; }; // late: of a hundred pictures. held: how often the limit changed
		const auto run = [](auto gpu, double cpu, int ahead, bool eased, double told = -1.0) {
			std::mt19937 rng(7);
			EaseOff e;
			Limiter limiter;
			std::vector<double> done;
			double limit = 0.0, shown = 0.0, usual = 0.0, load = -1.0, asked = 0.0, ran = 0.0, late = 0.0;
			int counted = 0;
			Went w;
			for (int i = 0; shown < 150'000.0; ++i)
			{
				double ready = shown + cpu;
				if (i >= ahead) ready = std::max(ready, done[static_cast<size_t>(i - ahead)]);
				const double at = static_cast<double>(limiter.Next(static_cast<int64_t>((ready + 1000.0) * 1e4), static_cast<int64_t>(limit * 1e4))) / 1e4 - 1000.0;
				const double begins = std::max(at, i ? done.back() : 0.0), takes = gpu(i, rng), interval = at - shown;
				done.push_back(begins + takes);
				ran += takes;
				shown = at;
				if (shown - asked >= 1000.0) // what ran, as Windows counts it
				{
					load = told >= -0.5 ? told : std::min(1.0, ran / (shown - asked));
					ran = 0.0;
					asked = shown;
				}
				const double next = eased ? e.Next(interval, load) : 0.0;
				w.held += next != limit;
				limit = next;
				if (shown > 30'000.0)
				{
					late += interval > usual * 1.25 && interval > usual + 2.0;
					++counted;
				}
				usual = usual == 0.0 ? interval : usual + (std::min(interval, usual * 1.25) - usual) * 0.1;
			}
			w.fps = counted / 120.0;
			w.late = 100.0 * late / counted;
			return w;
		};
		const auto noise = [](std::mt19937& rng, double by) { std::normal_distribution<double> n(0.0, by); return std::clamp(n(rng), -3.0 * by, 3.0 * by); };
		const auto smooth = [&](int, std::mt19937& rng) { return 16.0 * (1.0 + noise(rng, 0.03)); };
		const auto rough = [&](int, std::mt19937& rng) { return 16.0 * (1.0 + noise(rng, 0.04) + (rng() % 15u == 0u ? 0.6 : 0.0)); };
		const auto light = [](int, std::mt19937&) { return 6.0; };
		// Full and smooth: a game without a limit loses nothing
		CHECK(run(smooth, 6.0, 2, true).held == 0);
		// Full, and it stutters
		const Went as = run(rough, 6.0, 3, false), with = run(rough, 6.0, 3, true);
		CHECK(as.late > 5.0 && with.late < 1.0 && with.fps > as.fps * 0.94 && with.held >= 1);
		CHECK(run(rough, 6.0, 2, true).late < 1.5);
		// It stutters and the card isn't full, or nobody knows
		const auto processor = [&](double told) { return run([&](int, std::mt19937& rng) { return 9.0 + noise(rng, 0.01) + (rng() % 15u == 0u ? 14.0 : 0.0); }, 4.0, 1, true, told).held; };
		CHECK(processor(0.6) == 0 && processor(-0.4) == 0 && processor(1.0) > 0);
		CHECK(run(light, 16.0, 2, true).held == 0);
		// The game waits for every picture: room doesn't help, so it has nearly all of its pictures
		const Went alone = run(rough, 6.0, 1, false), tried = run(rough, 6.0, 1, true);
		CHECK(tried.fps > alone.fps * 0.975 && tried.held >= 3);
		// The rough part is over: all of its pictures again
		const Went over = run([&](int i, std::mt19937& rng) { return i < 1800 ? rough(i, rng) : smooth(i, rng); }, 6.0, 3, true);
		CHECK(over.fps > 61.5 && over.late < 0.5);
		// Nobody holds the game: it isn't tried twice
		EaseOff e;
		int asks = 0;
		double before = 0.0;
		for (int i = 0; i < 60'000; ++i)
		{
			const double next = e.Next(i % 12 ? 16.0 : 26.0, 1.0);
			asks += next > 0.0 && before == 0.0;
			before = next;
		}
		CHECK(asks == 1 && before == 0.0);
		// A menu in between, and a picture that doesn't count
		CHECK(e.Next(0.0, 1.0) == 0.0 && e.Next(4000.0, 1.0) == 0.0);
	}

	// The automatic multiplier. ms: what the game needs for a picture; each frame made costs `cost` ms of the graphics card
	{
		const auto run = [](AutoMultiplier& a, double seconds, double ms, double cost, double hz, bool limit, int* changes = nullptr) {
			uint32_t m = a.Current();
			for (double t = 0.0; t < seconds * 1000.0;)
			{
				const double least = limit ? static_cast<double>(MinimumInterval(hz, m, 1'000'000)) / 1000.0 : 0.0;
				const double interval = std::max(ms, least);
				t += interval;
				const uint32_t next = a.Next(interval, interval - ms, cost * (m - 1u), hz, limit);
				if (next != m && changes) ++*changes;
				m = next;
			}
			return m;
		};
		AutoMultiplier a;
		CHECK(a.Current() == 2u);
		CHECK(run(a, 1.0, 16.67, 1.0, 240.0, false) == 2u); // not at once
		CHECK(run(a, 10.0, 16.67, 1.0, 240.0, false) == 4u);
		CHECK(run(a, 5.0, 16.67, 1.0, 120.0, false) == 2u); // another display
		AutoMultiplier b;
		CHECK(run(b, 10.0, 16.67, 1.0, 165.0, false) == 2u);
		CHECK(run(b, 10.0, 16.67, 1.0, 170.0, true) == 3u); // slowed a little to fit
		CHECK(run(b, 10.0, 9.0, 1.0, 170.0, true) == 2u);   // the game got lighter: what it could do counts, not what it is held to
		AutoMultiplier c;
		int changes = 0;
		CHECK(run(c, 60.0, 16.67, 4.5, 240.0, false, &changes) == 3u); // 13.5 of 16.7 ms for 4x is too much, 9 is all right
		CHECK(changes <= 1);
		AutoMultiplier d;
		CHECK(run(d, 10.0, 25.0, 3.0, 240.0, false) == 4u);
		CHECK(run(d, 3.0, 25.0, 10.0, 240.0, false) == 2u); // it can't keep up any more
		CHECK(run(d, 20.0, 25.0, 10.0, 240.0, false) == 2u);
		CHECK(d.Next(0.0, 0.0, 0.0, 240.0, false) == 2u && d.Next(400.0, 0.0, 0.0, 240.0, false) == 2u);
	}

	// Frames at a steady rate, whatever the game does
	{
		struct Wanted { double fps, jitter, wander, workMs, spreadMs, target; uint32_t most; bool vblank; double shown, own; };
		const Wanted wanted[] = {
			{ 60, 0.03, 0.0, 3.0, 0.3, 144, 5, true, 144, 0 }, { 60, 0.03, 0.0, 3.0, 0.3, 144, 5, false, 144, 0 },
			{ 50, 0.08, 0.1, 4.0, 0.5, 144, 5, true, 144, 0 }, { 90, 0.03, 0.0, 2.0, 0.2, 120, 5, true, 120, 0 },
			{ 45, 0.12, 0.0, 5.0, 0.8, 60, 5, true, 60, 0 }, { 140, 0.03, 0.0, 1.5, 0.2, 120, 5, true, 120, 0 },
			// The game's rate goes into it: its own pictures are shown
			{ 60, 0.02, 0.0, 3.0, 0.3, 120, 5, true, 120, 40 }, { 72, 0.02, 0.0, 3.0, 0.3, 144, 5, false, 144, 40 },
			{ 120, 0.02, 0.0, 2.0, 0.2, 120, 5, true, 120, 85 }, { 30, 0.03, 0.0, 6.0, 0.5, 120, 5, true, 120, 18 },
			// More than there may be for a picture: as many as there may be
			{ 30, 0.03, 0.0, 6.0, 1.0, 240, 5, true, 150, 10 }, { 30, 0.03, 0.0, 6.0, 1.0, 144, 3, false, 90, 20 },
		};
		for (const Wanted& w : wanted)
			for (uint32_t seed = 1; seed <= 5; ++seed)
			{
				const Steady r = RunSteady(w.fps, w.jitter, w.wander, w.workMs, w.spreadMs, w.target, w.most, w.vblank && w.shown == w.target, seed);
				if (print && seed == 1)
					std::printf("%3.0f fps jitter %4.1f%% wander %3.0f%% to %3.0f, %u at most%s: %5.1f shown, uneven %4.1f%%, late %4.1f%%, off by %.2f ms, latency %4.1f ms, own %2.0f%%\n", w.fps,
						w.jitter * 100, w.wander * 100, w.target, w.most, w.vblank ? ", v-sync" : "", r.fps, r.unevenPercent, r.latePercent, r.strayMs, r.latencyMs, r.ownPercent);
				CHECK(std::fabs(r.fps / w.shown - 1.0) < 0.005);
				CHECK(r.unevenPercent < (w.shown == w.target ? 1.0 : 6.0));
				CHECK(r.latePercent < 4.0);
				CHECK(r.backwards == 0u);
				CHECK(r.most <= w.most);
				CHECK(r.ownPercent >= w.own);
				// A frame is as far from where it belongs as the game's pictures are uneven
				CHECK(r.strayMs < 1000.0 / w.fps * (w.jitter * 1.5 + w.wander * 0.6 + 0.03) + w.spreadMs);
				CHECK(r.latencyMs < 1000.0 / w.fps * (1.12 + w.jitter * 2.0 + w.wander) + 1000.0 / w.shown * (w.vblank ? 1.0 : 0.3) + w.workMs + w.spreadMs * 3.0 + 1.0);
			}

		// A cut, a pause and a start: the picture alone, as soon as it is there
		SteadyPacer pacer(kSecond);
		auto p = pacer.Next(kSecond, 30'000, 83'333.0, 5, 0, false);
		CHECK(p.restarted && p.count == 1u && p.frames[0].share == 1.0 && p.frames[0].due >= kSecond + 30'000);
		p = pacer.Next(kSecond + 166'667, 30'000, 83'333.0, 5, 0, false);
		CHECK(!p.restarted && p.count >= 1u);
		p = pacer.Next(kSecond + 333'333, 30'000, 83'333.0, 5, 0, true);
		CHECK(p.restarted && p.count == 1u);
		p = pacer.Next(kSecond * 9, 30'000, 83'333.0, 5, 0, false);
		CHECK(p.restarted && p.count == 1u && p.frames[0].due < kSecond * 9 + 50'000);

		// Held back a little for a whole number of frames, or to the rate itself, but not slowed down
		CHECK(SteadyInterval(100.0, 60.0) == 100.0);
		CHECK(SteadyInterval(100.0, 197.0) == 200.0 && SteadyInterval(100.0, 200.0) == 200.0 && SteadyInterval(100.0, 200.05) == 200.0);
		CHECK(SteadyInterval(100.0, 185.0) == 100.0 && SteadyInterval(100.0, 210.0) == 100.0 && SteadyInterval(100.0, 390.0) == 400.0);
	}

	// Pictures that are shown twice: found at once, and hardly looked for in a game that has none
	{
		RepeatWatch watch;
		const auto play = [&](int n, int times, int& looks, int& missed) {
			for (int i = 0; i < n; ++i)
			{
				const bool same = i % times != 0;
				looks += watch.Looks();
				missed += same && !watch.Looks();
				watch.Next(same && watch.Looks());
			}
		};
		int looks = 0, missed = 0;
		play(600, 2, looks, missed);
		CHECK(missed == 0 && watch.Times() == 2u);
		looks = missed = 0;
		play(3000, 1, looks, missed);
		CHECK(looks < 600 && watch.Times() == 1u);
		looks = 0;
		play(1000, 1, looks, missed);
		CHECK(looks < 130); // one in nine or so
		looks = missed = 0;
		play(600, 3, looks, missed);
		CHECK(missed < 20 && watch.Times() == 3u); // found within a third of a second
		// 24 pictures in 60: two, three, two ...
		for (int i = 0; i < 40; ++i)
		{
			watch.Next(false);
			for (int k = 0; k < 1 + i % 2; ++k)
				watch.Next(true);
		}
		CHECK(watch.Times() == 2u);
		for (int i = 0; i < 6; ++i)
			watch.Next(true); // it stands still
		watch.Next(false);
		watch.Next(false);
		CHECK(watch.Times() == 1u);
	}

	// Too much for the graphics card: said after a few seconds of it, once, and taken back when there is room
	{
		Overload over;
		const auto play = [&](double seconds, double ms, double work) {
			int news = 0;
			for (double t = 0.0; t < seconds * 1000.0; t += ms) news += over.Next(ms, work);
			return news;
		};
		CHECK(play(20.0, 16.7, 12.0) == 0 && !over.Is());
		CHECK(play(1.5, 16.7, 25.0) == 0 && play(5.0, 16.7, 12.0) == 0 && !over.Is()); // a heavy scene
		CHECK(play(10.0, 16.7, 16.5) == 1 && over.Is());
		CHECK(play(10.0, 16.7, 14.0) == 0 && over.Is()); // hardly better
		CHECK(play(10.0, 16.7, 9.0) == 0 && !over.Is());
		CHECK(!over.Next(0.0, 5.0) && !over.Next(400.0, 900.0) && !over.Is());
	}

	// How many frames fit between two pictures: found out by making them, and given up when they don't fit any more
	{
		FrameBudget budget;
		CHECK(budget.Most() == 2u);
		// first: what a group costs with one frame, each: what every other one adds. Returns the most and the least that were made
		const auto play = [&](int n, double ms, double first, double each) {
			uint32_t most = 0u, least = 9u;
			for (int i = 0; i < n; ++i)
			{
				const uint32_t frames = budget.Most();
				if (i >= n / 2)
				{
					most = (std::max)(most, frames);
					least = (std::min)(least, frames);
				}
				budget.Next(ms, (first + each * (frames - 1u)) * (1.0 + 0.04 * std::sin(i * 1.7)), frames);
			}
			return std::pair{ least, most };
		};
		CHECK((play(200, 33.3, 6.0, 2.0) == std::pair{ 5u, 5u }));   // 14 ms of 33
		CHECK((play(200, 33.3, 8.0, 7.0) == std::pair{ 3u, 3u }));   // 22, 29 with one more
		CHECK((play(200, 16.7, 8.0, 7.0) == std::pair{ 2u, 2u }));   // never less than two, whatever they cost
		CHECK((play(400, 33.3, 6.0, 2.0) == std::pair{ 5u, 5u }));   // and back again
		const uint32_t before = budget.Most();
		budget.Next(0.0, 9.0, 2u);
		budget.Next(900.0, 9.0, 2u);
		budget.Next(16.7, 0.0, 2u);
		budget.Next(16.7, 9.0, 0u);
		budget.Next(16.7, 9.0, 6u);
		CHECK(budget.Most() == before);
	}

	// The display's times out of what DXGI tells about the last present only
	{
		DisplayTimes times;
		std::vector<std::pair<uint32_t, int64_t>> told;
		const auto tell = [&](uint32_t present, int64_t at) { told.push_back({ present, at }); };
		times.Next(0u, 0u, 0u, 100, 10.0, tell); // nothing was shown yet
		times.Next(5u, 50u, 50u, 1000, 10.0, tell);
		times.Next(5u, 50u, 53u, 1030, 10.0, tell);
		CHECK(told.size() == 1u && told[0] == std::pair(5u, int64_t{ 1000 }));
		times.Next(6u, 54u, 56u, 1060, 10.0, tell); // two refreshes ago
		CHECK(told.size() == 2u && told[1] == std::pair(6u, int64_t{ 1040 }));
		times.Next(9u, 57u, 57u, 1070, 10.0, tell); // two in between that nobody asked about, one to a refresh
		CHECK(told.size() == 5u && told[2] == std::pair(7u, int64_t{ 1050 }) && told[3] == std::pair(8u, int64_t{ 1060 }) && told[4] == std::pair(9u, int64_t{ 1070 }));
		times.Next(13u, 59u, 59u, 1090, 10.0, tell); // four in two refreshes: which ones were seen can't be told
		CHECK(told.size() == 6u && told[5].first == 13u);
		times.Next(14u, 60u, 62u, 1120, 0.0, tell); // the rate isn't known
		CHECK(told.size() == 6u);
	}

	// Measurements: a game whose every time is known, with frames between its pictures, against the same sums done one by one
	{
		constexpr int64_t kMs = kSecond / 1000;
		Measurements m(kSecond);
		MeasureSource source;
		source.process = 7u;
		source.chain = 0xABCu;
		source.card.clockMHz = 2715.0; // the rest isn't known
		std::vector<std::string> lines;
		const auto take = [&](const std::string& line) { lines.push_back(line); };
		struct Is { bool generated; double began, busy, wait, latency, shownFor, error, moment, click, drawn; };
		std::vector<Is> is;
		std::mt19937 rng(3u);
		std::uniform_real_distribution<double> any(0.0, 1.0);
		double t = 1000.0, momentBefore = 0.0, displayBefore = 0.0, first = 0.0;
		uint32_t present = 0u;
		constexpr int kPictures = 200;
		for (int i = 1; i <= kPictures; ++i)
		{
			const double began = std::round(t * 100.0) / 100.0, busy = 6.0 + std::floor(any(rng) * 300.0) / 100.0, wait = 2.0 + std::floor(any(rng) * 100.0) / 100.0;
			if (i == 1)
				first = began;
			const double clickAt = i % 50 == 0 ? began - 1.5 : 0.0;
			if (clickAt != 0.0)
				m.Click(static_cast<int64_t>(clickAt * kMs));
			GamePicture p{ static_cast<uint64_t>(i), static_cast<uint32_t>(i), std::llround(began * kMs), std::llround((began + busy) * kMs), std::llround((began + busy + 4.0) * kMs), 0 };
			m.Picture(p);
			const double before = i == 1 ? began : momentBefore; // where the last picture was in the game's time
			for (int k = 1; k <= 2; ++k)
			{
				const double moment = before + (began - before) * 0.5 * k, shown = began + busy + 6.0 + 5.0 * (k - 1), display = shown + 3.0 + std::floor(any(rng) * 100.0) / 100.0;
				if (i == 1 && k == 1)
					continue; // nothing is between it and one before
				m.Frame({ static_cast<uint64_t>(i), k == 1, k == 2, std::llround(moment * kMs), std::llround(shown * kMs), ++present, 0 });
				m.Displayed(present, std::llround(display * kMs));
				if (!is.empty())
					is.back().shownFor = display - displayBefore;
				const double lastMoment = is.empty() ? 0.0 : is.back().moment;
				is.push_back({ k == 1, began - first, busy, wait, display - began, 0.0, is.empty() ? 0.0 : (moment - lastMoment) - (display - displayBefore), moment,
					k == 2 && clickAt != 0.0 ? display - clickAt : 0.0, 4.0 });
				displayBefore = display;
			}
			momentBefore = began;
			t = began + busy + wait;
			m.Lines(source, take);
		}
		CHECK(lines.size() >= is.size() - 3u && lines.size() < is.size());
		int wrong = 0, clicks = 0;
		std::string header = Measurements::Header();
		const auto columns = static_cast<size_t>(std::count(header.begin(), header.end(), ',')) + 1u;
		for (size_t i = 0u; i < lines.size(); ++i)
		{
			std::vector<std::string> v;
			std::stringstream in(lines[i].substr(0u, lines[i].size() - 1u));
			for (std::string one; std::getline(in, one, ',');)
				v.push_back(one);
			CHECK(v.size() == columns && lines[i].back() == '\n');
			if (v.size() != columns)
				break;
			const auto matches = [&](size_t c, bool known, double want) { return known ? v[c] != "NA" && std::fabs(std::stod(v[c]) - want) < 0.0025 : v[c] == "NA"; };
			const Is& w = is[i];
			const bool own = !w.generated;
			wrong += !(v[0] == "game.exe" && v[1] == "7" && v[2] == "0xABC" && v[8] == (own ? "Application" : "Intel XeSS-FG") && matches(9u, own, w.began) && matches(10u, own, w.busy + w.wait) &&
				matches(11u, own, w.busy) && matches(12u, own, w.wait) && v[13] == "NA" && v[16] == "NA" && matches(17u, own, w.latency) && matches(18u, true, w.shownFor) &&
				matches(19u, i != 0u, w.error) && matches(20u, i != 0u, w.moment - is[0].moment) && matches(21u, w.click != 0.0, w.click) && matches(23u, own, w.drawn) &&
				matches(24u, true, 2715.0) && v[25] == "NA" && v[26] == "NA" && v[27] == "NA");
			clicks += v[21] != "NA";
		}
		CHECK(wrong == 0 && clicks >= 3);
		const auto table = m.Now();
		CHECK(table.display && table.busyMs > 7.0 && table.busyMs < 8.0 && std::fabs(table.gameMs - table.busyMs - table.waitMs) < 1e-6 && std::fabs(table.drawnMs - 4.0) < 1e-3);
		CHECK(table.slowMs > table.gameMs && table.clicks >= 3u && table.errorMs > 0.0);
		CHECK(WhatHolds(table, 0.99) == HeldBy::GraphicsCard && WhatHolds(table, 0.4) == HeldBy::Processor && WhatHolds(table, -1.0) == HeldBy::Unknown);

		{
			// The graphics card's lines in the table: what isn't known isn't there, least of all as 0
			xefg_card::Reading r;
			CHECK(CardLines(-1.0, r).empty() && CardLines(0.0, r) == "Graphics card  0 %\n" && CardLines(0.97, r) == "Graphics card  97 %\n");
			r.clockMHz = 2715.0;
			r.celsius = 71.4;
			r.powerPercent = 98.2;
			r.inRamMB = 0.0;
			CHECK(CardLines(0.97, r) == "Graphics card  97 %, 2715 MHz, 71 C, 98 % of its power\n" && CardLines(-1.0, r) == "Graphics card  2715 MHz, 71 C, 98 % of its power\n");
			r.slowed = 0u; // it isn't held back
			CHECK(CardLines(0.97, r) == "Graphics card  97 %, 2715 MHz, 71 C, 98 % of its power\n");
			r.slowed = xefg_card::kSlowedByPower | xefg_card::kSlowedByHeat;
			r.gameMB = 9210.0;
			r.gameMayMB = 11300.0;
			r.inRamMB = 700.0;
			CHECK(CardLines(0.97, r) == "Graphics card  97 %, 2715 MHz, 71 C, 98 % of its power\n   the game has 9210 MB on it, and may have 11300\n   its clock is held back: power, heat\n"
				"   its memory is full: 700 MB of the game went into RAM, which stutters\n");
			CHECK(CardLines(-1.0, r, "chrome.exe 612 MB").ends_with("which stutters\n   also in its memory: chrome.exe 612 MB\n"));
			r.inRamMB = 0.0; // and not while there is room
			CHECK(CardLines(-1.0, r, "chrome.exe 612 MB").find("chrome") == std::string::npos);
		}
		{
			// Pictures from before Direct3D 9: the darkest and the lightest of every format stay that, each channel is at its place, and no step is lost
			using enum OldPixels;
			const auto one = [](OldPixels pixels, uint32_t v) {
				uint32_t out = 0u;
				Widen(pixels, &v, &out, 1u); // little endian here, as the games are
				return out;
			};
			for (const auto& [pixels, white] : { std::pair{ Bits32, 0x00FFFFFFu }, std::pair{ Bits24, 0xFFFFFFu }, std::pair{ Bits565, 0xFFFFu }, std::pair{ Bits555, 0x7FFFu } })
				CHECK(one(pixels, 0u) == 0xFF000000u && one(pixels, white) == 0xFFFFFFFFu);
			CHECK(one(Bits565, 31u) == 0xFF0000FFu && one(Bits565, 63u << 5u) == 0xFF00FF00u && one(Bits565, 31u << 11u) == 0xFFFF0000u);
			CHECK(one(Bits555, 31u) == 0xFF0000FFu && one(Bits555, 31u << 5u) == 0xFF00FF00u && one(Bits555, 31u << 10u) == 0xFFFF0000u && one(Bits555, 1u << 15u) == 0xFF000000u);
			CHECK(one(Bits24, 0x332211u) == 0xFF332211u && one(Bits32, 0x44332211u) == 0xFF332211u);
			for (uint32_t v = 1u; v < 64u; ++v)
				CHECK((one(Bits565, v << 5u) >> 8u & 255u) > (one(Bits565, (v - 1u) << 5u) >> 8u & 255u));
			const uint8_t two[6]{ 1u, 2u, 3u, 4u, 5u, 6u };
			uint32_t out[2]{};
			Widen(Bits24, two, out, 2u);
			CHECK(out[0] == 0xFF030201u && out[1] == 0xFF060504u);
		}
		{
			// Whose memory a counter of Windows' is about, and what is said of them
			using xefg_card::ProcessOf;
			CHECK(ProcessOf(L"pid_1234_luid_0x00000000_0x0000D2F1_phys_0", 0u, 0xD2F1u) == 1234u && ProcessOf(L"pid_7_luid_0xFFFFFFFF_0xfffffffe_phys_1", 0xFFFFFFFFu, 0xFFFFFFFEu) == 7u);
			CHECK(ProcessOf(L"pid_1234_luid_0x00000000_0x0000D2F1_phys_0", 0u, 0xD2F2u) == 0u && ProcessOf(L"pid_1234_luid_0x00000001_0x0000D2F1_phys_0", 0u, 0xD2F1u) == 0u); // another card's
			for (const wchar_t* const bad : { L"", L"pid_", L"pid__luid_0x0_0x0_phys_0", L"pid_12", L"pid_99999999999_luid_0x0_0x0_phys_0", L"pid_1_luid_0x_0x0_phys_0", L"pid_1_luid_0x0_0x0",
					 L"pid_1_luid_0x000000000000000_0x1FFFFFFFF_phys_0", L"pid_12a_luid_0x0_0x0_phys_0", L"_Total" })
				CHECK(ProcessOf(bad, 0u, 0u) == 0u);
			xefg_card::HolderList list;
			CHECK(list.Text().empty() && list.Sum().first == 0u);
			for (const auto& [name, mb] : { std::pair{ "chrome.exe", 300.0 }, { "a.exe", 49.0 }, { "Discord.exe", 210.4 }, { "chrome.exe", 312.0 }, { "", 900.0 }, { "b.exe", 90.0 }, { "c.exe", 51.0 }, { "d.exe", -1.0 } })
				list.Add(name, mb);
			CHECK(list.Text() == "chrome.exe 612 MB, Discord.exe 210 MB, b.exe 90 MB" && list.Text(1u) == "chrome.exe 612 MB");
			CHECK(list.Sum().first == 4u && std::fabs(list.Sum().second - 963.4) < 1e-9);
		}
		{
			// How busy the graphics card is: a part of it that doesn't answer isn't idle
			using Times = std::array<uint64_t, EngineLoad::kEngines>;
			constexpr uint64_t kMs100 = 10000u; // a millisecond in 100 ns
			Times ran;
			ran.fill(EngineLoad::kSilent);
			ran[0] = 5000u * kMs100, ran[1] = 70u * kMs100;
			EngineLoad load;
			CHECK(load.Next(ran, 1 * kSecond, kSecond) < 0.0); // nothing to go by yet
			ran[0] += 600u * kMs100, ran[1] += 30u * kMs100;
			CHECK(std::fabs(load.Next(ran, 2 * kSecond, kSecond) - 0.6) < 1e-9);
			ran[0] += 1020u * kMs100; // what began before
			CHECK(load.Next(ran, 3 * kSecond, kSecond) == 1.0);
			CHECK(load.Next(ran, 4 * kSecond, kSecond) == 0.0); // this is idle
			const Times good = ran;
			ran[0] = EngineLoad::kSilent;
			CHECK(load.Next(ran, 5 * kSecond, kSecond) < 0.0);
			ran = good;
			CHECK(load.Next(ran, 6 * kSecond, kSecond) < 0.0); // it's back, and nobody knows what it did meanwhile
			ran[0] += 100u * kMs100;
			CHECK(std::fabs(load.Next(ran, 7 * kSecond, kSecond) - 0.1) < 1e-9);
			ran[0] = 1u; // it starts over
			CHECK(load.Next(ran, 8 * kSecond, kSecond) < 0.0);
			ran[0] += 5000u * kMs100; // that can't be
			CHECK(load.Next(ran, 9 * kSecond, kSecond) < 0.0);
		}

		// Without the display's times: the lines come all the same, a while later, and say so
		Measurements blind(kSecond);
		lines.clear();
		for (int i = 1; i <= 100; ++i)
		{
			blind.Picture({ static_cast<uint64_t>(i), static_cast<uint32_t>(i), 0, i * 20 * kMs, 0, 0 });
			blind.Frame({ static_cast<uint64_t>(i), false, true, i * 20 * kMs, (i * 20 + 9) * kMs, 0u, 0 });
			blind.Lines(source, take);
		}
		CHECK(lines.size() > 60u && lines.size() < 100u && lines[50].find("Application,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,") != std::string::npos);
		CHECK(!blind.Now().display && std::fabs(blind.Now().shownMs - 20.0) < 1e-6 && blind.Now().errorMs < 1e-6 && blind.Now().gameMs == 0.0);

		// A picture that never got to the host: the time in the call isn't told from the next one's
		Measurements gap(kSecond);
		gap.Picture({ 1u, 1u, 10 * kMs, 20 * kMs, 0, 0 });
		gap.Picture({ 2u, 3u, 50 * kMs, 60 * kMs, 0, 0 });
		CHECK(gap.Now().gameMs == 0.0);
	}

	// The latency from the mouse, in a game that has the mouse of `age` ms before in its pictures and shows them `after` ms later
	{
		constexpr double kTick = kSecond / 1000.0;
		const auto play = [&](double period, double age, double after, double noise, double perCount, double smooth, LatencyTest& test) {
			std::mt19937 rng(11u);
			std::normal_distribution<double> any(0.0, 1.0);
			std::vector<std::pair<double, double>> moves{ { 0.0, 0.0 } }; // when and where to
			double view = 0.0, viewBefore = 0.0, next = 100.0;
			struct Due { double at, called, turn; };
			std::vector<Due> due;
			test.Start(static_cast<int64_t>(0.05 * kSecond));
			double t = 50.0;
			for (; t < 90000.0 && test.Running(); t += 1.0)
			{
				if (const int counts = test.Move(static_cast<int64_t>(t * kTick)); counts != 0)
				{
					moves.push_back({ t, moves.back().second + counts * perCount });
					test.Sent(static_cast<int64_t>(t * kTick));
				}
				if (t >= next)
				{
					double mouse = 0.0;
					for (const auto& [when, where] : moves)
						if (when <= t - age)
							mouse = where;
					view += (mouse - view) * smooth;
					due.push_back({ t + after, t, view - viewBefore + any(rng) * noise });
					viewBefore = view;
					next = t + period * (1.0 + 0.1 * std::clamp(any(rng), -1.0, 1.0));
				}
				for (; !due.empty() && due.front().at <= t; due.erase(due.begin()))
					test.Frame(due.front().turn, true, static_cast<int64_t>(due.front().called * kTick), static_cast<int64_t>(t * kTick));
			}
			return t;
		};
		for (const double period : { 7.0, 16.7, 33.3, 120.0 })
			for (const double noise : { 0.0, 0.0004 })
			{
				LatencyTest test(kSecond);
				play(period, 20.0, 30.0, noise, 0.0006, 1.0, test);
				const auto r = test.Get();
				// The move waits half a period for a picture on average
				CHECK(test.Now() == LatencyTest::State::Done && r.samples == LatencyTest::kSamples && std::fabs(r.mean - (50.0 + period * 0.5)) < 2.0 + period * 0.2);
				CHECK(r.least >= 49.0 && r.most <= 53.0 + period * 1.2 && std::fabs(r.mean - r.game - 30.0) < 1.5);
			}
		LatencyTest slow(kSecond);
		play(16.7, 20.0, 30.0, 0.0002, 0.00004, 1.0, slow); // a low sensitivity: more counts
		CHECK(slow.Now() == LatencyTest::State::Done);
		LatencyTest soft(kSecond);
		play(16.7, 20.0, 30.0, 0.0002, 0.0006, 0.5, soft); // the view comes in after the mouse
		CHECK(soft.Now() == LatencyTest::State::Done && std::fabs(soft.Get().mean - 58.0) < 6.0);
		LatencyTest none(kSecond);
		play(16.7, 20.0, 30.0, 0.0002, 0.0, 1.0, none); // a menu, or a strategy game
		CHECK(none.Now() == LatencyTest::State::Failed && none.Get().samples == 0);
		LatencyTest wild(kSecond);
		play(16.7, 20.0, 30.0, 0.01, 0.0006, 1.0, wild); // the view never stands still
		CHECK(wild.Now() == LatencyTest::State::Failed);
	}

	// Games whose anti-aliasing is known by its shader
	{
		using namespace known_taa;
		CHECK(Crc32("123456789", 9) == 0xCBF43926u && Crc32("", 0) == 0u);
		for (size_t i = 0; i < std::size(kPasses); ++i)
		{
			const Pass& p = kPasses[i];
			CHECK(p.shader != 0u && p.picture < kPictures && p.output < kOutputs && p.buffer >= -1 && p.buffer < static_cast<int>(kBuffers) && p.at + 1u < kFloats);
			CHECK((p.signX == 1 || p.signX == -1) && (p.signY == 1 || p.signY == -1));
			CHECK(Find(p.shader, p.compute) == &p && Find(p.shader, !p.compute) == nullptr); // each once
		}
		CHECK(Find(0u, false) == nullptr && Find(0x12345678u, false) == nullptr);
		Pass read{};
		CHECK(Read("ps,61cc29e6,0,1,2,4,uv,1,-1", read));
		CHECK(read.shader == 0x61CC29E6u && !read.compute && read.picture == 0u && read.output == 1u && read.buffer == 2 && read.at == 4u && !std::strcmp(read.unit, "uv") &&
			read.signX == 1 && read.signY == -1);
		CHECK(Read("cs,84EF14ED,1,0,-1,0,clip,-1,1", read) && read.compute && read.buffer == -1 && !std::strcmp(read.unit, "clip"));
		for (const char* wrong : { "", "ps", "vs,61cc29e6,0,1,2,4,uv,1,-1", "ps,0,0,1,2,4,uv,1,-1", "ps,161cc29e6,0,1,2,4,uv,1,-1", "ps,61cc29e6,16,1,2,4,uv,1,-1", "ps,61cc29e6,0,8,2,4,uv,1,-1",
				 "ps,61cc29e6,0,1,4,4,uv,1,-1", "ps,61cc29e6,0,1,2,1023,uv,1,-1", "ps,61cc29e6,0,1,2,4,ndc,1,-1", "ps,61cc29e6,0,1,2,4,uv,0,-1", "ps,61cc29e6,0,1,2,4,uv,1",
				 "ps,61cc29e6,0,1,2,4,uv,1,-1,", "ps,61cc29e6,0,1,2,4,uv,1,-1 ", "ps,,0,1,2,4,uv,1,-1", "ps,61cc29e6,0,1,2,4,much_too_long_a_word,1,-1" })
			CHECK(!Read(wrong, read));
		CHECK(!Read(nullptr, read));
		Add("cs,1234abcd,3,1,0,8,pixels,1,1");
		CHECK(Find(0x1234ABCDu, true) == &gAdded && Find(0x1234ABCDu, false) == nullptr && Find(0x61CC29E6u, false) != nullptr);
		Add("");
		CHECK(Find(0x1234ABCDu, true) == nullptr);

		struct Texture
		{
			uintptr_t id;
			uint32_t width, height;
			bool vectors;
		};
		const Texture reads[] = { { 10u, 1280u, 720u, false }, { 11u, 1280u, 720u, true }, { 12u, 640u, 360u, false } };
		const Texture writes[] = { { 20u, 1280u, 720u, false }, { 21u, 1920u, 1080u, false }, { 10u, 1280u, 720u, false } };
		int from = 0, to = 0;
		CHECK(Fits(10u, 20u, reads, 3u, writes, 3u, 1280u, 720u, from, to) && from == 0 && to == 0);
		CHECK(Fits(10u, 21u, reads, 3u, writes, 3u, 1280u, 720u, from, to) && to == 1); // it makes a larger picture itself
		CHECK(!Fits(11u, 20u, reads, 3u, writes, 3u, 1280u, 720u, from, to));           // the motion vectors aren't a picture
		CHECK(!Fits(12u, 20u, reads, 3u, writes, 3u, 1280u, 720u, from, to));           // of another size than the scene
		CHECK(!Fits(10u, 10u, reads, 3u, writes, 3u, 1280u, 720u, from, to) && !Fits(0u, 20u, reads, 3u, writes, 3u, 1280u, 720u, from, to));
		CHECK(!Fits(10u, 20u, reads, 3u, writes, 3u, 1920u, 1080u, from, to) && !Fits(10u, 0u, reads, 3u, writes, 3u, 1280u, 720u, from, to));
	}

	// LowLatency: a game that works ahead of the graphics card, against one that is held. The game reads its input, thinks, and sends its work, which the
	// graphics card begins with as it comes. It is told what the card did when its next picture is there, as the front is by the host
	{
		struct Game
		{
			double thinks, sends, draws; // ms
			double uneven = 0.05;
			double changesTo = 0.0;      // what drawing takes in the second half
			int turns = 0;               // or in turn with the other, for so many pictures
		};
		struct Played
		{
			double fps, delay, most; // from the input to the graphics card's end, on average, and the most in the last quarter
			double after;            // pictures a second in the first twenty of a lighter scene
			double steps;            // how unlike two steps are from where one picture's time in the game is to the next one's, in ms
		};
		enum class Hold { None, OneAhead, Holder };
		const auto play = [](const Game& g, Hold how) {
			std::mt19937 rng(9);
			std::normal_distribution<double> noise(0.0, 1.0);
			Holder holder(kSecond);
			constexpr int kPictures = 4000, kAhead = 3; // as many as DXGI lets wait
			std::vector<double> through(kPictures + 1, 0.0);
			double goes = 1000.0, delays = 0.0, most = 0.0, start = 0.0, light = 0.0, lights = 0.0, readBefore = 0.0, stepBefore = 0.0, unlike = 0.0;
			int told = 0, counted = 0;
			for (int n = 1; n <= kPictures; ++n)
			{
				const auto about = [&](double ms) { return ms * (std::max)(1.0 + g.uneven * noise(rng), 0.3); };
				const double read = goes, first = read + about(g.thinks), sent = first + about(g.sends), step = read - std::exchange(readBefore, read);
				const double begins = (std::max)(first, through[n - 1]);
				through[n] = (std::max)(begins + about(g.changesTo > 0.0 && (g.turns != 0 ? n / g.turns % 2 == 1 : n > kPictures / 2) ? g.changesTo : g.draws), sent + 0.3);
				double back = sent;
				if (n > kAhead)
					back = (std::max)(back, through[n - kAhead]);
				if (how != Hold::None && n > 1)
					back = (std::max)(back, through[n - 1]);
				goes = back;
				if (how == Hold::Holder)
				{
					for (; told + 1 < n && through[told + 1] <= back; ++told)
						holder.Through(static_cast<uint64_t>(told + 1), static_cast<int64_t>(through[told + 1] * kSecond / 1000.0));
					goes = static_cast<double>(holder.Next(static_cast<uint64_t>(n), static_cast<int64_t>(sent * kSecond / 1000.0), static_cast<int64_t>(back * kSecond / 1000.0))) * 1000.0 / kSecond;
				}
				if (g.turns != 0 && n / g.turns % 2 == 1 && n > 2 * g.turns)
				{
					if (n % g.turns == 0)
						light = through[n];
					if (n % g.turns == 20)
						lights += (through[n] - light) / 20.0;
				}
				if (n == kPictures * 3 / 4)
					start = through[n];
				if (n > kPictures * 3 / 4)
				{
					delays += through[n] - read;
					most = (std::max)(most, through[n] - read);
					unlike += (step - stepBefore) * (step - stepBefore);
					++counted;
				}
				stepBefore = step;
			}
			const int scenes = g.turns != 0 ? kPictures / (2 * g.turns) - 1 : 1;
			return Played{ counted * 1000.0 / (through[kPictures] - start), delays / counted, most, lights > 0.0 ? 1000.0 * scenes / lights : 0.0, std::sqrt(unlike / counted) };
		};
		const Game slow{ 3.0, 5.0, 24.0 }, quick{ 1.0, 3.0, 8.0 }, heavy{ 6.0, 4.0, 40.0 }, bound{ 9.0, 6.0, 5.0 }, lighter{ 3.0, 5.0, 24.0, 0.05, 7.0 }, uneven{ 3.0, 5.0, 24.0, 0.15 };
		for (const auto& [name, g] : { std::pair{ "24 ms", slow }, std::pair{ "8 ms", quick }, std::pair{ "40 ms", heavy }, std::pair{ "24 ms, uneven", uneven } })
		{
			const Played none = play(g, Hold::None), one = play(g, Hold::OneAhead), held = play(g, Hold::Holder);
			if (print)
				std::printf("low latency, %-14s %.1f fps %.1f ms, one ahead %.1f fps %.1f ms, held %.1f fps %.1f ms (%.1f at most), steps unlike by %.2f ms, one ahead %.2f\n", name, none.fps, none.delay, one.fps, one.delay, held.fps, held.delay, held.most, held.steps, one.steps);
			CHECK(held.fps > none.fps * 0.98 && held.delay < none.delay * 0.6 && held.delay < one.delay * 0.85);
			CHECK(held.delay < g.draws * (1.0 + 4.0 * g.uneven) + g.thinks + g.sends);
			CHECK(held.steps < one.steps * (g.uneven > 0.1 ? 0.7 : 0.45)); // 0.86 and 0.5 to 0.76 when the hold followed the graphics card at once
		}
		for (const auto& [name, g] : { std::pair{ "the processor", bound }, std::pair{ "lighter later", lighter } })
		{
			const Played none = play(g, Hold::None), held = play(g, Hold::Holder);
			if (print)
				std::printf("low latency, %-14s %.1f fps %.1f ms, held %.1f fps %.1f ms\n", name, none.fps, none.delay, held.fps, held.delay);
			CHECK(held.fps > none.fps * 0.99 && held.delay < none.delay + 0.3); // nothing waits, so nothing is held
		}
		// Heavy and light scenes in turn. Letting go by 15 % a picture had 91 pictures a second in the first twenty of a light one, where 129 are there
		{
			Game turns{ 3.0, 5.0, 24.0, 0.05, 7.0, 200 };
			const Played one = play(turns, Hold::OneAhead), held = play(turns, Hold::Holder);
			if (print)
				std::printf("low latency, a lighter scene: %.1f fps at first, one ahead %.1f fps. %.1f ms, one ahead %.1f ms\n", held.after, one.after, held.delay, one.delay);
			CHECK(held.after > one.after * 0.87 && held.delay < one.delay * 0.8);
		}
		Holder h(kSecond);
		CHECK(h.Next(1u, 0, kSecond) == kSecond && h.Next(2u, kSecond + kSecond / 100, kSecond + kSecond / 100) == kSecond + kSecond / 100);
		h.Through(2u, kSecond + kSecond / 20);
		CHECK(h.Seconds() > 0.003 && h.Seconds() < 0.006); // 40 ms of waiting, less 8.5, and 15 % of that
		h.Through(2u, 0);
		h.Through(77u, kSecond * 9);
		CHECK(h.Seconds() < 0.006); // nobody saw, or it is another picture
		const int64_t later = kSecond * 2;
		CHECK(h.Next(3u, later, later) == later && h.Seconds() == 0.0); // after a pause it is learned anew
	}

	// A key, looked at every 50 ms, or once a slow picture
	{
		const auto count = [](std::initializer_list<std::pair<bool, bool>> looks, double later) {
			KeyWatch watch;
			int n = 0;
			for (const auto& [down, since] : looks)
				n += watch.Pressed(down, since, later);
			return n;
		};
		CHECK(count({ { false, false }, { true, true }, { true, false }, { false, false } }, 0.05) == 1);                  // pressed for a while
		CHECK(count({ { false, false }, { false, true }, { false, false }, { false, true } }, 0.2) == 2);                  // two taps, neither seen
		CHECK(count({ { false, false }, { true, true }, { false, true }, { false, false } }, 0.2) == 2);                   // the first was just seen
		CHECK(count({ { true, true }, { true, false }, { true, false }, { true, false }, { true, false }, { true, false }, // held, and Windows repeats it
			{ true, true }, { true, true }, { true, true }, { false, true }, { false, false } }, 0.05) == 1);
		CHECK(count({ { true, true }, { true, true }, { false, true } }, 0.4) == 1); // the same with slow pictures
	}

	// How far ahead of its moment a frame is copied
	{
		CopyRoom room(kSecond);
		const auto ms = [](double t) { return static_cast<int64_t>(t * kSecond / 1000.0); };
		CHECK(room.Get() == ms(1.0));
		room.Took(ms(2.0), true);
		CHECK(room.Get() == ms(2.3)); // at once, with a little more
		for (int i = 0; i < 30; ++i)
			room.Took(ms(1.0), true);
		CHECK(room.Get() > ms(1.7) && room.Get() < ms(2.0)); // slowly down
		room.Took(ms(2.0), false);
		CHECK(room.Get() == ms(3.3)); // it wasn't there: more than it had
		for (int i = 0; i < 9; ++i)
			room.Took(ms(5.0), false);
		CHECK(room.Get() == ms(6.0)); // and no more than that
	}

	// Where a game's interface begins: InterfacePolicy.h
	{
		using Cells = InterfaceRule::Cells;
		const auto area = [](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
			Cells c;
			for (uint32_t y = y0; y < y1; ++y)
				for (uint32_t x = x0; x < x1; ++x)
					c.set(y * InterfaceRule::kAcross + x);
			return c;
		};
		const Cells all = area(0u, 0u, 64u, 36u), panel = area(2u, 2u, 14u, 8u), none;
		// A game's picture: the scene, `tints` passes over everything, the interface. Which of its draws the copy is from before, -1: none
		const auto picture = [&](InterfaceRule& rule, int tints, int widgets, const Cells& interface_) {
			int from = -1;
			for (int i = 0; i < 3; ++i)
				CHECK(!rule.Draw(false));
			for (int i = 0; i < tints + widgets; ++i)
				if (rule.Draw(true))
					from = i;
			const bool had = rule.Shown();
			CHECK(had == (from >= 0));
			if (had)
				rule.Compared(from < tints ? all : interface_);
			return had && rule.Sure() ? from : -1;
		};
		for (int tints = 0; tints <= 3; ++tints)
		{
			InterfaceRule rule;
			int found = -1, after = 0;
			for (; after < 100 && found < 0; ++after)
				found = picture(rule, tints, 5, panel);
			CHECK(found == tints && after == 8 * tints + 9); // the first of a place has none before it to compare with
			for (int i = 0; i < 100; ++i) // a pause menu, over everything
				CHECK(picture(rule, tints, 5, all) < 0);
			for (int i = 0; i < 8; ++i)
				CHECK(picture(rule, tints, 5, panel) < 0);
			CHECK(picture(rule, tints, 5, panel) == tints && rule.Skipped() == static_cast<uint32_t>(tints));
			for (int i = 0; i < 20; ++i) // the interface is gone for a while
				CHECK(picture(rule, tints, 0, none) == -1 || tints != 0);
		}
		{
			InterfaceRule rule; // something blended that goes about, as smoke in front of everything does, isn't an interface
			bool found = false;
			for (uint32_t i = 0; i < 400u; ++i)
				found |= picture(rule, 0, 1, area(i * 7u % 50u, i * 5u % 24u, i * 7u % 50u + 10u, i * 5u % 24u + 10u)) >= 0;
			CHECK(!found && rule.GaveUp() == false); // with a single draw there is none behind it to try
		}
		{
			InterfaceRule rule; // blended draws over everything, to the last
			for (int i = 0; i < 200; ++i)
				CHECK(picture(rule, 12, 0, none) < 0);
			CHECK(rule.GaveUp() && !rule.Draw(true) && !rule.Shown());
		}
		{
			InterfaceRule rule; // a scene that goes on behind some of the interface: the last run counts
			CHECK(rule.Draw(true) && !rule.Draw(true) && !rule.Draw(false) && rule.Draw(true) && rule.Shown() && !rule.Shown());
		}
	}

	// LimitAtStart: a game that is slowed down waits before a picture (LimitStart) instead of with a finished one (Limiter). The same games with both
	{
		struct Game
		{
			double thinks, sends, draws; // ms. The graphics card begins once the game sends
			double limit;
			double uneven = 0.05, hitch = 0.0; // every 200th picture takes so much longer
			bool threads = false;              // it thinks on another thread, one picture ahead
		};
		struct Played
		{
			double fps = 0.0, delay = 0.0, off = 0.0, latest = 0.0; // from the input to the picture; how far from the limit's distance, usually and at most
		};
		const auto play = [](const Game& g, bool atStart) {
			std::mt19937 rng(9);
			std::normal_distribution<double> noise(0.0, 1.0);
			Limiter atEnd;
			LimitStart start(kSecond);
			const auto ticks = [](double ms) { return static_cast<int64_t>(ms * kSecond / 1000.0); };
			const auto ms = [](int64_t t) { return static_cast<double>(t) * 1000.0 / kSecond; };
			const int64_t minimum = ticks(g.limit);
			constexpr int kPictures = 6000;
			double goes = 1000.0, thinksFrom = 1000.0, card = 0.0, last = 0.0, from = 0.0;
			int counted = 0;
			Played p;
			for (int n = 1; n <= kPictures; ++n)
			{
				const auto about = [&](double t) { return t * (std::max)(1.0 + g.uneven * noise(rng), 0.3); };
				const double read = g.threads ? thinksFrom : goes, thought = read + about(g.thinks);
				const double sends = g.threads ? thinksFrom = (std::max)(thought, goes) : thought;
				const double called = sends + about(g.sends) + (n % 200 == 0 ? g.hitch : 0.0);
				card = (std::max)(card, sends) + about(g.draws);
				const int64_t at = atStart ? start.Shown(ticks(called), minimum) : atEnd.Next(ticks(called), minimum);
				const double shown = (std::max)(ms(at), called);
				goes = atStart ? (std::max)(ms(start.GoesOn(ticks(shown))), shown) : shown;
				if (n > kPictures / 4)
				{
					if (counted++ == 0)
						from = shown;
					else
					{
						const double off = shown - last - g.limit;
						p.off += off * off;
						p.latest = (std::max)(p.latest, off);
					}
					p.delay += (std::max)(shown, card) - read;
				}
				last = shown;
			}
			p.fps = (counted - 1) * 1000.0 / (last - from);
			p.delay /= counted;
			p.off = std::sqrt(p.off / counted);
			return p;
		};
		const auto both = [&](const char* name, const Game& g) {
			const Played end = play(g, false), start = play(g, true);
			if (print)
				std::printf("limit, %-28s at the end %.2f fps %.1f ms, off by %.2f and %.1f at most, at the start %.2f fps %.1f ms, %.2f and %.1f\n", name, end.fps, end.delay, end.off,
					end.latest, start.fps, start.delay, start.off, start.latest);
			return std::pair{ end, start };
		};
		for (const auto& [name, g, less] : { std::tuple{ "40, 8 ms and the card 8", Game{ 3.0, 5.0, 8.0, 25.0 }, 0.5 }, std::tuple{ "40, uneven", Game{ 3.0, 5.0, 8.0, 25.0, 0.15 }, 0.5 },
				 std::tuple{ "40, two threads", Game{ 8.0, 8.0, 8.0, 25.0, 0.05, 0.0, true }, 0.75 }, std::tuple{ "60, 6 ms and the card 5", Game{ 2.0, 4.0, 5.0, 1000.0 / 60.0 }, 0.55 },
				 std::tuple{ "30, 10 ms and the card 12", Game{ 4.0, 6.0, 12.0, 1000.0 / 30.0 }, 0.55 } })
		{
			const auto [end, start] = both(name, g);
			CHECK(start.fps > end.fps * 0.999 && start.fps < end.fps * 1.001 && start.delay < end.delay * less);
			CHECK(start.off < 0.1); // ms: as even as before
		}
		for (const auto& [name, g] : { std::pair{ "60, the processor needs 14", Game{ 6.0, 8.0, 5.0, 1000.0 / 60.0 } }, std::pair{ "60, it can't", Game{ 9.0, 9.0, 5.0, 1000.0 / 60.0 } },
				 std::pair{ "60, the card needs 15.5", Game{ 2.0, 4.0, 15.5, 1000.0 / 60.0 } } })
		{
			const auto [end, start] = both(name, g);
			CHECK(start.fps > end.fps * 0.998 && start.delay < end.delay + 0.1 && start.off < end.off + 0.1); // nothing to gain, and nothing lost
		}
		{
			const auto [end, start] = both("40, one in 200 takes 30 more", Game{ 3.0, 5.0, 8.0, 25.0, 0.05, 30.0 });
			CHECK(start.fps > end.fps * 0.995 && start.delay < end.delay * 0.5);
			CHECK(start.latest < 30.0); // it is seen whole now, but no more than that
		}
		LimitStart l(kSecond);
		constexpr int64_t kMs = kSecond / 1000;
		CHECK(l.GoesOn(5) == 5 && l.Shown(1000 * kMs, 0) == 1000 * kMs && l.GoesOn(1000 * kMs) == 1000 * kMs); // no limit
		CHECK(l.Shown(1010 * kMs, 25 * kMs) == 1010 * kMs && l.GoesOn(1010 * kMs) == 1010 * kMs);              // the first picture: nothing is known
		CHECK(l.Shown(1020 * kMs, 25 * kMs) == 1035 * kMs);
		CHECK(l.Shown(9000 * kMs, 25 * kMs) == 9000 * kMs && l.GoesOn(9000 * kMs) == 9000 * kMs); // a pause
		CHECK(l.Shown(9010 * kMs, 10 * kMs) == 9010 * kMs);                                       // another limit
		CHECK(l.Shown(1000 * kMs, 10 * kMs) == 1000 * kMs);                                       // the clock jumped
	}

	// OneMorePicture: a game that begins a picture only when the display has taken the one before (OneMore), as a display takes them that has its own moments. The
	// same games with the number of pictures on their way that is theirs, with one more from the start on, and as the standalone does it
	{
		struct Game
		{
			double thinks, draws; // ms. The graphics card begins once most of the thinking is done
			double hz;
			uint32_t frames;      // the limit: so many of them have to fit in
			double uneven = 0.03;
			double later = 0.0;   // what it draws from the middle on, and only that half counts then
		};
		enum class Way { Own, More, Ours };
		struct Played
		{
			double fps = 0.0, delay = 0.0, off = 0.0; // from the input to the picture; how far from an even distance
			int given = 0, back = 0;                  // at which picture, the first time it was given and the last time it was taken back
		};
		const auto play = [](const Game& g, Way way, bool limited, bool low, bool atStart) {
			std::mt19937 rng(7);
			std::normal_distribution<double> noise(0.0, 1.0);
			const auto ticks = [](double ms) { return static_cast<int64_t>(ms * kSecond / 1000.0); };
			const auto ms = [](int64_t t) { return static_cast<double>(t) * 1000.0 / kSecond; };
			const double refresh = 1000.0 / g.hz;
			const int64_t minimum = limited ? ticks(refresh * g.frames / (1.0 - g.hz / 3600.0)) : 0; // as MinimumInterval
			constexpr int kPictures = 6000;
			Limiter atEnd;
			LimitStart start(kSecond);
			Holder holder(kSecond);
			OneMore one;
			std::vector<double> taken(kPictures + 1, 0.0), drawn(kPictures + 1, 0.0);
			double goes = 1000.0, last = 0.0, from = 0.0;
			int room = way == Way::More ? 2 : 1, through = 0, counted = 0;
			Played p;
			for (int n = 1; n <= kPictures; ++n)
			{
				const auto about = [&](double t) { return t * (std::max)(1.0 + g.uneven * noise(rng), 0.3); };
				const double began = n > room ? (std::max)(goes, taken[n - room]) : goes, called = began + about(g.thinks);
				drawn[n] = (std::max)(drawn[n - 1], called - 0.3 * g.thinks) + about(g.later > 0.0 && n > kPictures / 2 ? g.later : g.draws);
				const int64_t ready = ticks(low ? (std::max)(called, drawn[n - 1]) : called);
				const int64_t due = !limited ? ready : atStart ? start.Shown(ready, minimum) : atEnd.Next(ready, minimum);
				one.Next(limited, due <= ready, low);
				if (const int now = one.Wanted() ? static_cast<int>(OneMore::kRoom) : 1; way == Way::Ours && now != room)
				{
					room = now;
					if (now == 1)
						p.back = n;
					else if (p.given == 0)
						p.given = n;
				}
				const double shown = ms((std::max)(ready, due));
				taken[n] = (std::max)((std::floor((std::max)(shown, drawn[n]) / refresh) + 1.0) * refresh, taken[n - 1]);
				goes = atStart && limited ? (std::max)(shown, ms(start.GoesOn(ticks(shown)))) : shown;
				if (low)
				{
					for (; through < n && drawn[through + 1] <= goes; ++through)
						holder.Through(static_cast<uint64_t>(through + 1), ticks(drawn[through + 1]));
					goes = (std::max)(goes, ms(holder.Next(static_cast<uint64_t>(n), ticks(called), ticks(goes))));
				}
				if (n > (g.later > 0.0 ? kPictures * 3 / 4 : kPictures / 4))
				{
					if (counted++ == 0)
						from = shown;
					else
						p.off += (shown - last) * (shown - last);
					p.delay += (std::max)(shown, drawn[n]) - began;
				}
				last = shown;
			}
			const double apart = (last - from) / (counted - 1);
			p.fps = 1000.0 / apart;
			p.delay /= counted;
			p.off = std::sqrt((std::max)(p.off / (counted - 1) - apart * apart, 0.0));
			return p;
		};
		struct Three
		{
			Played own, more, ours;
		};
		const auto all = [&](const char* name, const Game& g, bool limited, bool low, bool atStart = false) {
			const Three t{ play(g, Way::Own, limited, low, atStart), play(g, Way::More, limited, low, atStart), play(g, Way::Ours, limited, low, atStart) };
			if (print)
				std::printf("waits, %-28s its own %.1f fps %.1f ms, off by %.2f, one more %.1f fps %.1f ms, %.2f, ours %.1f fps %.1f ms, %.2f, from picture %d, back at %d\n", name, t.own.fps, t.own.delay,
					t.own.off, t.more.fps, t.more.delay, t.more.off, t.ours.fps, t.ours.delay, t.ours.off, t.ours.given, t.ours.back);
			return t;
		};
		// Held back, such a game misses the limit: with one more it has it, evenly
		for (const auto& [name, g] : { std::pair{ "144 Hz 3x, 18 ms", Game{ 18.0, 5.0, 144.0, 3u } }, std::pair{ "144 Hz 3x, 8 and the card 16", Game{ 8.0, 16.0, 144.0, 3u } },
				 std::pair{ "120 Hz 2x, 5 and the card 13", Game{ 5.0, 13.0, 120.0, 2u } }, std::pair{ "120 Hz 2x, 14 ms", Game{ 14.0, 5.0, 120.0, 2u, 0.05 } } })
		{
			const Three t = all(name, g, true, false);
			const double limit = g.hz * (1.0 - g.hz / 3600.0) / g.frames;
			CHECK(t.own.fps < limit * 0.975 && t.own.off > 1.0);
			CHECK(t.ours.given > 0 && t.ours.given < 64 && t.ours.fps > limit * 0.999 && t.ours.off < 0.05 && std::fabs(t.ours.fps - t.more.fps) < 0.1);
			CHECK(t.ours.delay < t.own.delay + 2.5 && t.ours.back == 0);
		}
		{
			const Three t = all("the same, before a picture", Game{ 14.0, 5.0, 120.0, 2u, 0.05 }, true, false, true); // LimitAtStart
			CHECK(t.ours.given > 0 && t.ours.fps > t.own.fps * 1.01 && t.ours.off < 0.05 && t.ours.delay < t.own.delay + 1.5);
		}
		// One that never misses it keeps its own number: one more would only be delay. And one that never gets there isn't the limit's business
		for (const auto& [name, g] : { std::pair{ "144 Hz 3x, 12 ms", Game{ 12.0, 5.0, 144.0, 3u } }, std::pair{ "240 Hz 4x, 9 ms", Game{ 9.0, 7.0, 240.0, 4u } }, std::pair{ "144 Hz 3x, the card 25", Game{ 6.0, 25.0, 144.0, 3u } } })
		{
			const Three t = all(name, g, true, false);
			CHECK(t.ours.given == 0 && t.ours.delay < t.more.delay - 2.0);
		}
		// A scene that is too much for the graphics card: the limit holds nothing any more, and the game has its own delay again
		{
			const Three t = all("144 Hz 3x, then the card 30", Game{ 8.0, 16.0, 144.0, 3u, 0.03, 30.0 }, true, false);
			CHECK(t.ours.given > 0 && t.ours.given < 64 && t.ours.back > 3000 && t.ours.back < 3300);
			CHECK(std::fabs(t.ours.delay - t.own.delay) < 0.5 && t.ours.delay < t.more.delay - 5.0);
		}
		// LowLatency keeps the game from working ahead by itself, so that it costs hardly any delay there
		for (const auto& [name, g] : { std::pair{ "low latency, the card 25", Game{ 6.0, 25.0, 144.0, 3u } }, std::pair{ "low latency, the card 13", Game{ 5.0, 13.0, 120.0, 2u } } })
		{
			const Three t = all(name, g, false, true);
			CHECK(t.ours.given == 1 && t.ours.fps > t.own.fps * 1.3 && t.ours.delay < t.own.delay + 1.5);
		}
		OneMore one;
		CHECK(!one.Wanted());
		for (int i = 0; i < 31; ++i)
			one.Next(true, i % 2 == 0, false);
		CHECK(!one.Wanted()); // too few to say
		one.Next(true, false, false);
		CHECK(one.Wanted());
		for (int i = 0; i < 100; ++i)
			one.Next(true, i % 3 == 0 || i > 50, false);
		CHECK(one.Wanted()); // for as long as it is held now and then
		for (int i = 0; i < 1000; ++i)
		{
			one.Next(true, i % 32 != 0, false);
			CHECK(one.Wanted());
		}
		for (int i = 0; i < 256; ++i)
			one.Next(true, i % 50 != 0, false);
		CHECK(!one.Wanted()); // hardly ever
		for (int i = 0; i < 1000; ++i)
		{
			one.Next(true, i % 50 != 0, false);
			CHECK(!one.Wanted());
		}
		for (int i = 0; i < 4; ++i)
			one.Next(true, false, false);
		CHECK(one.Wanted());
		one.Next(false, false, false);
		CHECK(!one.Wanted());
		one.Next(false, false, true);
		CHECK(one.Wanted());
		one.Next(true, false, false);
		CHECK(!one.Wanted()); // LowLatency is off again, and the limit has to say so itself
	}

	// PaceByGame against the even beat, on games whose motion goes by when they began a picture: how far the motion on the display is from it, and the latency
	{
		struct Way { double off, latency, worst; };
		const auto play = [](bool byGame, double fps, double jitter, double alternating, uint32_t frames) {
			std::mt19937 rng(31u);
			std::normal_distribution<double> noise(0.0, 1.0);
			Pacer pacer(kSecond);
			MomentPacer moments(kSecond);
			double began = 1e9, before = 0.0, last = 0.0, lastMoment = 0.0;
			Way w{};
			int n = 0;
			for (int i = 0; i < 2000; ++i)
			{
				const double length = kSecond / fps * (1.0 + std::clamp(noise(rng), -3.0, 3.0) * jitter + (i % 2 ? alternating : -alternating));
				const double at = began + length * 0.8, ready = at + (3.0 + std::fabs(noise(rng)) * 0.4) * kSecond / 1000.0;
				if (i > 0)
				{
					const GroupPlan p = byGame ? moments.Plan(static_cast<int64_t>(before), static_cast<int64_t>(began), static_cast<int64_t>(ready), frames) :
						pacer.Plan(static_cast<int64_t>(at), static_cast<int64_t>(ready), frames);
					CHECK(p.first >= static_cast<int64_t>(ready) && p.step > 0 && (static_cast<double>(p.first) > last || i < 3));
					for (uint32_t f = 0; f < frames; ++f)
					{
						const double shown = static_cast<double>(p.first) + static_cast<double>(p.step) * f, moment = before + (began - before) * (f + 1.0) / frames;
						if (i > 100)
						{
							const double off = std::fabs((shown - last) - (moment - lastMoment)) * 1000.0 / kSecond;
							w.off += off;
							w.worst = (std::max)(w.worst, off);
							w.latency += (shown - moment) * 1000.0 / kSecond;
							++n;
						}
						last = shown;
						lastMoment = moment;
					}
				}
				before = began;
				began += length;
			}
			w.off /= n;
			w.latency /= n;
			return w;
		};
		for (const uint32_t frames : { 2u, 3u, 4u, 6u })
			for (const auto& [name, fps, jitter, alternating] : { std::tuple{ "even", 60.0, 0.02, 0.0 }, { "uneven", 60.0, 0.08, 0.0 }, { "in turn", 60.0, 0.03, 0.12 }, { "slow", 30.0, 0.05, 0.0 }, { "quick", 120.0, 0.1, 0.0 } })
			{
				const Way beat = play(false, fps, jitter, alternating, frames), own = play(true, fps, jitter, alternating, frames);
				std::printf("by the game's pace, %ux, %3.0f fps %-8s motion off by %.2f ms (%.2f by the beat), latency %.1f (%.1f)\n", frames, fps, name, own.off, beat.off, own.latency, beat.latency);
				CHECK(own.off < beat.off * 0.45 && own.latency < beat.latency + 0.3);
			}
		// A single hitch: late once, and the next ones are where they were. A game that gets slower for good: believed after three pictures. A pause: as they come
		MomentPacer moments(kSecond);
		auto group = [&moments, now = int64_t(0)](double interval, double work) mutable {
			const int64_t before = now;
			now += static_cast<int64_t>(interval * kSecond / 1000.0);
			const int64_t ready = now + static_cast<int64_t>(work * kSecond / 1000.0);
			const GroupPlan p = moments.Plan(before, now, ready, 2u);
			return std::pair{ static_cast<double>(p.first + p.step - now) * 1000.0 / kSecond, p.restarted }; // the picture itself, after its moment
		};
		double usual = 0.0;
		for (int i = 0; i < 60; ++i)
			usual = group(16.0, 10.0).first;
		CHECK(std::fabs(usual - 18.3) < 0.1); // half a step more than the work, and the margin
		CHECK(group(16.0, 25.0).first > usual + 6.0 && group(16.0, 10.0).first < usual + 0.6);
		for (int i = 0; i < 60; ++i)
			(void)group(16.0, 10.0);
		double more = 0.0;
		for (int i = 0; i < 12; ++i)
			more = group(16.0, 14.0).first;
		CHECK(std::fabs(more - usual - 4.0) < 0.3);
		CHECK(group(400.0, 14.0).second && !group(16.0, 14.0).second);
	}

	// "Record a test"
	{
		// A game of 60 pictures a second. The host is at another number of frames a third of a second after it was asked, and makes no more than `most`
		const auto play = [](uint32_t most, double part, double stopsAt) {
			TestRun run;
			int64_t now = 5 * kSecond;
			run.Start(now, kSecond, part);
			uint32_t is = 2u, wanted = 2u;
			int64_t since = now;
			double measured = 0.0;
			std::vector<double> lengths;
			for (int picture = 0; picture < 60 * 200 && run.Running(); ++picture)
			{
				if (const uint32_t asked = (std::min)(run.Multiplier(), most); asked != wanted)
				{
					wanted = asked;
					since = now;
				}
				if (now - since > kSecond / 3)
					is = wanted;
				if (stopsAt > 0.0 && static_cast<double>(now - 5 * kSecond) / kSecond > stopsAt)
				{
					now += 5 * kSecond;
					CHECK(run.Stands(now));
					run.Stop();
					break;
				}
				CHECK(!run.Stands(now));
				for (uint32_t f = 0; f < is && run.Running(); ++f)
				{
					now += kSecond / 60 / is;
					const auto what = run.Next(now, is);
					if (what == TestRun::Do::Restart)
						measured = static_cast<double>(now);
					if (what != TestRun::Do::Take)
						continue;
					CHECK(is == (std::min)(run.Multiplier(), most) && run.Measuring());
					lengths.push_back((static_cast<double>(now) - measured) / kSecond);
					TestRun::Step s;
					s.made = is;
					s.t.shownMs = 1000.0 / 60.0 / is;
					s.t.gameMs = 1000.0 / 60.0;
					s.t.frames = 100u;
					s.card.clockMHz = 2000.0 + 100.0 * is;
					run.Took(now, s);
				}
			}
			for (const double l : lengths)
				CHECK(std::fabs(l - (TestRun::kLasts - TestRun::kSettles) * part) < 0.05);
			return run;
		};
		const TestRun whole = play(6u, 1.0, 0.0);
		CHECK(whole.Over() && !whole.Running() && whole.Multiplier() == 0u && whole.Steps().size() == 8u);
		for (size_t i = 0; i < whole.Steps().size(); ++i)
		{
			const auto& s = whole.Steps()[i];
			CHECK(s.asked == TestRun::kOrder[i] && s.made == s.asked && s.to > s.from && (i == 0u || s.from > whole.Steps()[i - 1u].to + 2.9));
			CHECK(s.asked == whole.Steps()[7u - i].asked);
		}
		CHECK(whole.Steps().back().to > 119.0 && whole.Steps().back().to < 126.0); // two minutes
		// One that stays at 3x: it's told, and the test ends all the same
		const TestRun three = play(3u, 1.0, 0.0);
		CHECK(three.Over() && three.Steps()[3].asked == 4u && three.Steps()[3].made == 3u);
		CHECK(play(6u, 0.1, 0.0).Over());
		CHECK(!play(6u, 1.0, 40.0).Over());

		TestHead head;
		head.game = "game.exe";
		head.card = "A card (0x1002:0x744C)";
		const std::string report = TestReport(head, whole.Steps()), other = TestReport(head, three.Steps());
		CHECK(report.find("Game           game.exe\n") != std::string::npos && report.find("Driver") == std::string::npos);
		CHECK(report.find("\noff        60.0    60.0") != std::string::npos && report.find("\n4x        240.0    60.0") != std::string::npos);
		CHECK(report.find("Both times together") != std::string::npos && report.find("0.0 % faster at the end") != std::string::npos);
		CHECK(report.find("in fact") == std::string::npos && other.find("(3x in fact)") != std::string::npos);
		CHECK(!TestReport(head, {}).empty() && report.find("stood still") == std::string::npos);
		auto still = whole.Steps();
		still[2].same = 0.42;
		CHECK(TestReport(head, still).find("Up to 42 % of the game's pictures") != std::string::npos);

		// Nobody's name goes out with it
		const std::vector<std::string> names = { "Victor", "VICTORS-PC", "ab" };
		const auto clean = [&names](const char* text) { return WithoutNames(text, names); };
		CHECK(clean("C:\\Users\\Someone Else\\AppData\\Local\\x.log") == "C:\\Users\\player\\AppData\\Local\\x.log");
		CHECK(clean("{\"dir\":\"C:\\\\users\\\\someone\\\\Temp\"}") == "{\"dir\":\"C:\\\\users\\\\player\\\\Temp\"}");
		CHECK(clean("/home/someone/Games and D:/Users/x") == "/home/player/Games and D:/Users/player");
		CHECK(clean("on victors-pc, victor and Victor2, a cab") == "on player, player and Victor2, a cab");
		CHECK(clean("C:\\Users\\") == "C:\\Users\\" && clean("users: 3").size() == 8u && clean("").empty());

		// The zip, unpacked by the book (RFC 1951, the fixed codes)
		const auto unpack = [](const std::string& in) {
			std::string out;
			size_t bit = 0u;
			const auto one = [&] { const uint32_t b = bit / 8u < in.size() ? static_cast<uint8_t>(in[bit / 8u]) >> (bit % 8u) & 1u : 0u; ++bit; return b; };
			const auto few = [&](uint32_t n) { uint32_t v = 0u; for (uint32_t i = 0; i < n; ++i) v |= one() << i; return v; };
			const auto code = [&](uint32_t n) { uint32_t v = 0u; for (uint32_t i = 0; i < n; ++i) v = v << 1u | one(); return v; };
			if (few(1u) != 1u || few(2u) != 1u)
				return std::string("no");
			static constexpr uint32_t lengths[] = { 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258 };
			static constexpr uint32_t more[] = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
			while (bit < in.size() * 8u)
			{
				uint32_t s = code(7u);
				if (s < 24u)
					s += 256u;
				else
				{
					s = s << 1u | one();
					if (s < 0xC0u) s -= 0x30u;
					else if (s < 0xC8u) s = s - 0xC0u + 280u;
					else s = (s << 1u | one()) - 0x190u + 144u;
				}
				if (s == 256u)
					break;
				if (s < 256u)
				{
					out += static_cast<char>(s);
					continue;
				}
				const uint32_t length = lengths[s - 257u] + few(more[s - 257u]), d = code(5u);
				uint32_t from = 1u, extra = 0u;
				for (uint32_t i = 0; i < d; ++i)
				{
					extra = i < 2u ? 0u : i / 2u - 1u;
					from += 1u << extra;
				}
				extra = d < 2u ? 0u : d / 2u - 1u;
				from += few(extra);
				if (from > out.size())
					return std::string("no");
				for (uint32_t i = 0; i < length; ++i)
					out += out[out.size() - from];
			}
			return out;
		};
		std::mt19937 dice(47u);
		CHECK(Zip::Crc("123456789") == 0xCBF43926u && Zip::Crc("") == 0u);
		for (const uint32_t of : { 1u, 2u, 7u, 60u, 256u })
			for (const size_t size : { 0u, 1u, 2u, 3u, 4u, 257u, 258u, 259u, 1000u, 32768u, 32769u, 90000u })
			{
				std::string text(size, ' ');
				for (char& c : text)
					c = static_cast<char>(dice() % of);
				CHECK(unpack(Zip::Deflate(text)) == text);
			}
		std::string lines;
		for (int i = 0; i < 4000; ++i)
			lines += "game.exe,1234,0x1F2E3D4C5B6A,DXGI,0,0,0,Other,Intel XeSS-FG,NA,NA," + std::to_string(i * 4.1667) + "," + std::to_string(dice() % 1000u) + "\n";
		const std::string packed = Zip::Deflate(lines);
		CHECK(unpack(packed) == lines && packed.size() * 5u < lines.size());
		Zip zip;
		zip.Add("test.txt", report);
		zip.Add("frames.csv", lines);
		const std::string all = zip.Finish();
		CHECK(all.compare(0u, 4u, "PK\3\4") == 0 && all.compare(all.size() - 22u, 4u, "PK\5\6") == 0 && all.size() < lines.size() / 4u);
	}

	// Which of the four faster FSR 4 is for a graphics card
	{
		const auto is = [](const wchar_t* folder, std::wstring_view wanted) { return folder && wanted == folder; };
		CHECK(is(Fsr4Folder(0x1002u, 3u, "AMD Radeon RX 7800 XT"), L"fsr4\\rx7000\\") && is(Fsr4Folder(0x1002u, 3u, "AMD Radeon 780M Graphics"), L"fsr4\\igpu-rdna3\\"));
		CHECK(is(Fsr4Folder(0x1002u, 2u, "AMD Radeon RX 6600"), L"fsr4\\rx6000\\") && is(Fsr4Folder(0x1002u, 2u, "AMD Custom GPU 0405"), L"fsr4\\igpu-rdna2\\"));
		CHECK(!Fsr4Folder(0x1002u, 4u, "AMD Radeon RX 9070 XT") && !Fsr4Folder(0x1002u, 0u, "AMD Radeon RX 5700 XT"));
		CHECK(is(Fsr4Folder(0x10DEu, 0u, "NVIDIA GeForce GTX 1080"), L"fsr4\\igpu-rdna3\\") && is(Fsr4Folder(0x8086u, 0u, "Intel(R) Arc(TM) A770"), L"fsr4\\igpu-rdna3\\"));
		// And in which order they are tried: what somebody has put there, the one for the Arc's matrix units, the one for the card
		using Files = std::vector<std::wstring>;
		CHECK((Fsr4Files(0x1002u, 3u, "AMD Radeon RX 7800 XT", false) == Files{ L"exact\\amd_fidelityfx_upscaler_dx12.dll", L"fsr4\\rx7000\\exact\\amd_fidelityfx_upscaler_dx12.dll" }));
		CHECK((Fsr4Files(0x1002u, 4u, "AMD Radeon RX 9070 XT", true) == Files{ L"lossy\\amd_fidelityfx_upscaler_dx12.dll" }));
		CHECK((Fsr4Files(0u, 0u, {}, false, false, false) == Files{ L"exact\\amd_fidelityfx_upscaler_dx12.dll" }));
		CHECK((Fsr4Files(0x8086u, 0u, "Intel(R) Arc(TM) Graphics", false) == Files{ L"exact\\amd_fidelityfx_upscaler_dx12.dll", L"fsr4\\igpu-rdna3\\exact\\amd_fidelityfx_upscaler_dx12.dll" }));
		CHECK((Fsr4Files(0x8086u, 0u, "Intel(R) Arc(TM) B580 Graphics", true, true) == Files{ L"lossy\\amd_fidelityfx_upscaler_dx12.dll", L"arc\\amd_fidelityfx_upscaler_dx12.dll",
			L"arc\\nvngx.dll", L"fsr4\\igpu-rdna3\\lossy\\amd_fidelityfx_upscaler_dx12.dll" }));
	}

	// Which graphics card makes the frames
	{
		const CardHere two[] = { { 10u, 10ull << 30, false }, { 20u, 8ull << 30, false }, { 30u, 0u, true } }; // the game's, another one, Windows' own renderer
		CHECK(ChooseCard(two, 3u, 10u, 20u, FramesOn::Game) == kGamesCard);
		CHECK(ChooseCard(two, 3u, 10u, 20u, FramesOn::Display) == 1u && ChooseCard(two, 3u, 20u, 10u, FramesOn::Display) == 0u);
		CHECK(ChooseCard(two, 3u, 10u, 10u, FramesOn::Display) == kGamesCard && ChooseCard(two, 3u, 10u, 0u, FramesOn::Display) == kGamesCard); // it is there, or nobody knows
		CHECK(ChooseCard(two, 3u, 10u, 10u, FramesOn::Other) == 1u && ChooseCard(two, 3u, 20u, 0u, FramesOn::Other) == 0u);
		const CardHere three[] = { { 10u, 10ull << 30, false }, { 20u, 1ull << 30, false }, { 40u, 8ull << 30, false }, { 30u, 99ull << 30, true } };
		CHECK(ChooseCard(three, 4u, 10u, 0u, FramesOn::Other) == 2u && ChooseCard(three, 4u, 10u, 20u, FramesOn::Other) == 1u); // the largest, but the display's before it
		CHECK(ChooseCard(three, 1u, 10u, 0u, FramesOn::Other) == kGamesCard && ChooseCard(three + 3, 1u, 10u, 30u, FramesOn::Display) == kGamesCard);
		HostSettings s;
		CHECK(s.framesOn == 0u);
		s.framesOn = 7u;
		CHECK(Clamped(s).framesOn == 2u && Differences(s, HostSettings{}).atStart == 1u);
	}

	// The menu's three buttons
	{
		using xefg_perf::Preset;
		HostSettings mine;
		mine.multiplier = 4u;
		mine.vsync = mine.warp = mine.sceneData = true;
		mine.warpNear = 75;
		mine.superResolution = 3u;
		mine.menuKey = 0x70u;
		mine.notices = false;
		const HostSettings usual = WithPreset(mine, Preset::Default);
		HostSettings expected;
		expected.menuKey = 0x70u;
		expected.notices = false; // the menu doesn't have it
		CHECK(Differences(usual, expected).changed == 0u && usual.menuKey == 0x70u && Differences(usual, mine).changed == 6u && Differences(usual, mine).atStart == 1u);
		HostSettings plain;
		const HostSettings fast = WithPreset(plain, Preset::Performance), fine = WithPreset(fast, Preset::Quality);
		CHECK(fast.scaler == Scaler::Mako && Differences(plain, fast).changed == 1u);
		CHECK(fine.scaler == Scaler::Fsr1 && fine.sceneData && fine.findMovers && fine.findInterface && fine.mendEdges); // nothing is left of the other one
		CHECK(Differences(WithPreset(fine, Preset::Performance), fast).changed == 0u);
		HostSettings both;
		both.twoMotions = true;
		CHECK(!plain.twoMotions && Differences(plain, both).changed == 1u && Differences(plain, both).atStart == 0u);
		const HostSettings kept = WithPreset(mine, Preset::Performance);
		CHECK(kept.multiplier == 4u && kept.vsync && kept.superResolution == 3u && kept.warp && kept.sceneData); // Frame Warp needs the depth
	}
	{
		// DLSS's networks: NVIDIA's own first, those of Odd DLSS behind them, each number once
		for (size_t i = 0u; i < std::size(kDlssPresets); ++i)
		{
			CHECK(ClampedPreset(kDlssPresets[i].number) == kDlssPresets[i].number);
			for (size_t j = 0u; j < i; ++j)
				CHECK(kDlssPresets[i].number != kDlssPresets[j].number);
		}
		CHECK(kDlssPresets[0].number == 0u && ClampedPreset(1u) == 1u && ClampedPreset(14u) == 14u && ClampedPreset(15u) == 15u);
		CHECK(ClampedPreset(2u) == 0u && ClampedPreset(16u) == 0u);
	}

	Alone();
	Stops();

	std::printf("pacer_test: %d checks, %d failed\n", gChecks, gFailed);
	return gFailed ? 1 : 0;
}
