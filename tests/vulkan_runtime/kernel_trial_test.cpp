// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/MfgPort/KernelTrialPolicy.h on made-up cards: whether the quicker kernel stays, with clocks that wander, hitches, times that come late or not
// at all. Build: g++ -std=c++20 -O2 -I ../../src kernel_trial_test.cpp
#include "MfgPort/KernelTrialPolicy.h"

#include <cstdio>
#include <cstring>
#include <deque>
#include <random>

using xefg_dp4a_perf::KernelTrial;
using State = KernelTrial::State;

namespace
{
int gChecks = 0, gFailed = 0;
#define CHECK(c) do { ++gChecks; if (!(c)) { ++gFailed; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

struct Card
{
	double noise = 0.03;   // of a time, each by itself
	double wander = 0.15;  // how far its clock goes up and down
	double period = 700.0; // in pictures
	double hitches = 0.03; // how many of the times are two to five times as long
	double step = 0.0;     // its clock changes by this at picture 150, for good
	double lost = 0.0;     // how many times never come
	int late = 3;          // pictures until a time is there
	double tick = 1e-8;    // what a time is a multiple of
};
struct Told
{
	State is = State::Running;
	int pictures = 0, changes = 0;
	double gain = 0.0;
	uint32_t rounds = 0u;
};

// fast: what the fast kernel takes, with the ordinary one at 1
Told Run(const Card& c, double fast, uint32_t seed, int pictures = 1500)
{
	std::mt19937 random(seed);
	std::normal_distribution<double> spread(0.0, 1.0);
	std::uniform_real_distribution<double> any(0.0, 1.0);
	const double phase = any(random) * 6.2832;
	KernelTrial trial;
	trial.For(1u);
	std::deque<std::pair<uint32_t, double>> coming;
	Told told;
	bool was = false;
	for (int i = 0; i < pictures; ++i)
	{
		const auto turn = trial.Next();
		double t = 0.0006 * (turn.fast ? fast : 1.0) * (1.0 + c.wander * std::sin(phase + i * 6.2832 / c.period)) * (i > 150 ? 1.0 + c.step : 1.0);
		t *= std::max(0.2, 1.0 + c.noise * spread(random));
		if (any(random) < c.hitches)
			t *= 2.0 + 3.0 * any(random);
		t = std::round(t / c.tick) * c.tick;
		coming.push_back({ turn.tag, any(random) < c.lost ? 0.0 : t });
		if (static_cast<int>(coming.size()) > c.late)
		{
			trial.Took(coming.front().first, coming.front().second);
			coming.pop_front();
		}
		if (told.is != State::Running) // from here on it's one of them for good
			told.changes += turn.fast != was || trial.Is() != told.is || turn.tag != 0u;
		else if (trial.Is() != State::Running)
		{
			told = { trial.Is(), i + 1, 0, trial.Gain(), trial.Compared() };
			was = trial.Is() != State::Ordinary;
		}
	}
	return told;
}
} // namespace

int main(int argc, char**)
{
	const bool print = argc > 1;
	const struct { const char* name; Card card; } cards[] = {
		{ "steady", { 0.01, 0.0, 700.0, 0.0 } },
		{ "usual", {} },
		{ "clock swings, 90 pictures", { 0.03, 0.15, 90.0 } },
		{ "clock swings, 40 pictures", { 0.03, 0.15, 40.0 } },
		{ "clock swings, 80 pictures", { 0.03, 0.15, 80.0 } },
		{ "clock swings, 160 pictures", { 0.03, 0.15, 160.0 } },
		{ "clock drops", { 0.03, 0.1, 700.0, 0.03, 0.4 } },
		{ "hitches", { 0.05, 0.1, 500.0, 0.12 } },
		{ "a fifth of the times is lost", { 0.03, 0.1, 700.0, 0.03, 0.0, 0.2 } },
		{ "times come late", { 0.03, 0.1, 700.0, 0.03, 0.0, 0.0, 12 } },
		{ "a coarse clock", { 0.02, 0.1, 700.0, 0.02, 0.0, 0.0, 3, 1e-6 } },
	};
	constexpr uint32_t kSeeds = 400u;
	for (const auto& [name, card] : cards)
		for (const double fast : { 0.7, 0.9, 0.94, 0.97, 1.0, 1.02, 1.05, 1.3 })
		{
			uint32_t is[4]{}, changes = 0u;
			int longest = 0;
			double gain = 0.0;
			for (uint32_t seed = 1u; seed <= kSeeds; ++seed)
			{
				const Told t = Run(card, fast, seed);
				++is[static_cast<size_t>(t.is)];
				changes += static_cast<uint32_t>(t.changes);
				longest = std::max(longest, t.pictures);
				gain += t.gain / kSeeds;
			}
			if (print)
				std::printf("%-38s fast takes %.2f: fast %3u, ordinary %3u, undecided %u, no times %u, at most %d pictures, says %.1f %% quicker\n", name, fast,
					is[1], is[2], is[0], is[3], longest, gain * 100.0);
			CHECK(is[0] == 0u && is[3] == 0u && changes == 0u);
			// Where every eighth time is a hitch, one in a hundred may go wrong by a few percent
			const uint32_t least = card.hitches > 0.1 && std::abs(fast - 1.0) < 0.05 ? kSeeds * 99u / 100u : kSeeds;
			if (fast <= 0.94)
				CHECK(is[1] == kSeeds);
			if (fast >= 1.02)
				CHECK(is[2] >= least);
			if (fast == 1.0) // nothing to be gained, and nothing lost either
				CHECK(is[2] >= kSeeds * 99u / 100u);
			CHECK(std::abs(1.0 - gain - fast) < (card.hitches > 0.1 ? 0.015 : 0.01));
		}

	// No times at all, and times that make no sense: it doesn't go on for ever, and the fast one runs as it did before
	for (const double t : { 0.0, -1.0, 2.0 })
	{
		KernelTrial trial;
		trial.For(1u);
		int n = 0;
		for (; n < 5000 && trial.Is() == State::Running; ++n)
			trial.Took(trial.Next().tag, t);
		CHECK(trial.Is() == State::NoTimes && trial.Next().fast && n < 400);
	}
	{
		KernelTrial trial; // nobody says anything
		trial.For(1u);
		int n = 0;
		for (; n < 5000 && trial.Is() == State::Running; ++n)
			trial.Next();
		CHECK(trial.Is() == State::NoTimes && n < 2000);
	}
	// Another size: from the start, and times of the size before don't count
	{
		KernelTrial trial;
		trial.For(1u);
		const auto play = [&](double fast) {
			int n = 0;
			for (; n < 5000 && trial.Is() == State::Running; ++n)
			{
				const auto turn = trial.Next();
				trial.Took(turn.tag, 0.001 * (turn.fast ? fast : 1.0) * (1.0 + 0.001 * (n * 7 % 5)));
			}
			return trial.Is();
		};
		CHECK(play(0.8) == State::Fast);
		trial.For(1u);
		CHECK(trial.Is() == State::Fast);
		uint32_t old = 0u;
		trial.For(2u);
		while (old == 0u)
			old = trial.Next().tag;
		trial.For(3u);
		trial.Next();
		for (int i = 0; i < 100; ++i)
			trial.Took(old, 1e-6);
		CHECK(trial.Is() == State::Running && play(1.2) == State::Ordinary && !trial.Next().fast);
		CHECK(trial.Gain() < -0.19 && trial.Gain() > -0.21);
	}
	std::printf("kernel_trial_test: %d checks, %d failed\n", gChecks, gFailed);
	return gFailed != 0;
}
