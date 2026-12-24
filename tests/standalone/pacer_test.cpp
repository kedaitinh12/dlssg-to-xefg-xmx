// SPDX-License-Identifier: GPL-3.0-or-later
//
// The standalone host's pacing (src/standalone/PacerPolicy.h) on made-up games: how even the shown frames come out, how much later than
// they could be, and what a hitch or another frame rate does. Build: g++ -std=c++20 -O2 -I ../../src pacer_test.cpp
#include "standalone/HostSettings.h"
#include "standalone/PacerPolicy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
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
} // namespace

int main(int argc, char**)
{
	const bool print = argc > 1;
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

	std::printf("pacer_test: %d checks, %d failed\n", gChecks, gFailed);
	return gFailed ? 1 : 0;
}
