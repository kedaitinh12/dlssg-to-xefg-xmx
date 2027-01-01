// SPDX-License-Identifier: GPL-3.0-or-later
//
// src/MfgPort/KernelTrialPolicy.h on made-up cards: whether the quicker kernel stays, of two or of more, with clocks that wander, hitches, times that come
// late or not at all. And WarpTrialPolicy.h, which has three to choose from. Build: g++ -std=c++20 -O2 -I ../../src kernel_trial_test.cpp
#include "MfgPort/KernelTrialPolicy.h"
#include "MfgPort/WarpTrialPolicy.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>

using xefg_dp4a_perf::KernelContest;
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

struct Ended
{
	bool over = false;
	uint32_t best = 0u;
	int pictures = 0, changes = 0;
	double gain = 0.0;
	std::array<int, KernelContest::kMost> waited{}; // pictures that a kernel was asked for while it wasn't there
};

// takes: what each kernel takes. A kernel is only there some pictures after it was asked for, as when it has to be compiled and compared first
Ended Meet(const Card& c, const std::array<double, KernelContest::kMost>& takes, uint32_t rivals, uint32_t seed, int pictures = 3000)
{
	std::mt19937 random(seed);
	std::normal_distribution<double> spread(0.0, 1.0);
	std::uniform_real_distribution<double> any(0.0, 1.0);
	const double phase = any(random) * 6.2832;
	KernelContest contest;
	contest.For(1u, rivals);
	std::deque<std::pair<uint32_t, double>> coming;
	Ended ended;
	for (int i = 0; i < pictures; ++i)
	{
		KernelContest::Turn turn{ contest.Best(), 0u };
		if (const uint32_t rival = contest.Rival(); rival != 0u && ended.waited[rival] < 60)
			++ended.waited[rival];
		else
			turn = contest.Next();
		double t = 0.0006 * takes[turn.kernel] * (1.0 + c.wander * std::sin(phase + i * 6.2832 / c.period)) * std::max(0.2, 1.0 + c.noise * spread(random));
		if (any(random) < c.hitches)
			t *= 2.0 + 3.0 * any(random);
		coming.push_back({ turn.tag, any(random) < c.lost ? 0.0 : t });
		if (static_cast<int>(coming.size()) > c.late)
		{
			contest.Took(coming.front().first, coming.front().second);
			coming.pop_front();
		}
		if (ended.over)
			ended.changes += turn.kernel != ended.best || turn.tag != 0u;
		else if (contest.Rival() == 0u)
			ended = { true, contest.Best(), i + 1, 0, contest.Gain(), ended.waited };
	}
	return ended;
}

// What the three warps take on a card, XeFG's at 1, and which one it runs in the end
using xefg_warp_times::WarpTrial;
using Program = WarpTrial::Program;
struct Warps
{
	WarpTrial trial;
	std::deque<std::pair<uint32_t, double>> coming;
	uint32_t made = 0u, early = 0u; // warps of this generator, and those with constant weights before it was time
	int runs[3]{};

	Program Make(double rewritten, double constant, bool there = true, bool mayTime = true, bool times = true)
	{
		while (coming.size() > 3u)
		{
			trial.Took(coming.front().first, coming.front().second);
			coming.pop_front();
		}
		const bool ready = there && made >= WarpTrial::kWritten;
		const auto turn = trial.Next(ready, mayTime);
		++made;
		early += turn.program == Program::Constant && !ready;
		++runs[static_cast<int>(turn.program)];
		const double takes = turn.program == Program::Rewritten ? rewritten : turn.program == Program::Constant ? constant : 1.0;
		if (turn.tag != 0u)
			CHECK(trial.Whose(turn.tag) == turn.program);
		coming.push_back({ turn.tag, times ? 0.0006 * takes * (1.0 + 0.002 * (made * 7u % 5u)) : 0.0 });
		return turn.program;
	}
	// The one that stays: the last hundred are all the same, and none of them is timed
	Program Stays(double rewritten, double constant, bool there = true, bool times = true)
	{
		for (int i = 0; i < 2000; ++i)
			Make(rewritten, constant, there, true, times);
		const Program last = Make(rewritten, constant, there, true, times);
		for (int i = 0; i < 100; ++i)
			CHECK(Make(rewritten, constant, there, true, times) == last && coming.back().first == 0u);
		CHECK(early == 0u);
		return last;
	}
	// Another generator with a picture of the same size
	void Again()
	{
		trial.Stop();
		coming.clear();
		made = 0u;
	}
};
void TestWarps()
{
	const struct { double rewritten, constant; bool there; Program stays; State first, second; } cards[] = {
		{ 0.8, 0.6, true, Program::Constant, State::Fast, State::Fast },
		{ 0.8, 0.8, true, Program::Rewritten, State::Fast, State::Ordinary },
		{ 0.8, 0.9, true, Program::Rewritten, State::Fast, State::Ordinary }, // quicker than XeFG's doesn't do
		{ 1.2, 0.9, true, Program::Constant, State::Ordinary, State::Fast },
		{ 1.2, 1.1, true, Program::XeFGs, State::Ordinary, State::Ordinary },
		{ 0.8, 0.6, false, Program::Rewritten, State::Fast, State::Running },
		{ 1.2, 0.6, false, Program::XeFGs, State::Ordinary, State::Running },
	};
	for (const auto& c : cards)
	{
		Warps w;
		w.trial.For(7u);
		CHECK(w.trial.Wants(c.there));
		CHECK(w.Stays(c.rewritten, c.constant, c.there) == c.stays);
		CHECK(w.trial.First() == c.first && w.trial.Constants() == c.second && w.trial.AboutConstants() == c.there);
		CHECK((w.runs[2] != 0) == c.there);
		// The hooks have nothing more to do only where the one that is bound stays
		CHECK(w.trial.Wants(c.there) == (c.stays != Program::Rewritten));
		// Another generator: what's known counts, but its weights aren't written yet
		w.Again();
		const Program usual = c.first == State::Ordinary ? Program::XeFGs : Program::Rewritten;
		for (uint32_t i = 0; i < WarpTrial::kWritten; ++i)
			CHECK(w.Make(c.rewritten, c.constant, c.there) == usual && w.coming.back().first == 0u);
		CHECK(w.Make(c.rewritten, c.constant, c.there) == c.stays && w.early == 0u);
		// Another size: from the start
		w.Again();
		w.trial.For(8u);
		CHECK(w.trial.First() == State::Running && !w.trial.AboutConstants() && w.trial.Wants(false));
		CHECK(w.Stays(1.3, 0.7, c.there) == (c.there ? Program::Constant : Program::XeFGs));
	}
	{
		Warps w; // no times: the rewritten one runs as it did, the other one never
		w.trial.For(7u);
		CHECK(w.Stays(0.8, 0.6, true, false) == Program::Rewritten && w.runs[2] == 0 && w.trial.First() == State::NoTimes && !w.trial.Wants(true));
	}
	{
		Warps w; // the times stop coming in between
		w.trial.For(7u);
		while (!w.trial.AboutConstants())
			w.Make(0.8, 0.6);
		CHECK(w.Stays(0.8, 0.6, true, false) == Program::Rewritten && w.trial.Constants() == State::NoTimes && !w.trial.Wants(true));
	}
	{
		Warps w; // the generator goes in the middle of it: the first answer stays, the second is asked again
		w.trial.For(7u);
		while (!w.trial.AboutConstants())
			w.Make(1.2, 0.6);
		for (int i = 0; i < 20; ++i)
			w.Make(1.2, 0.6);
		w.Again();
		CHECK(w.trial.First() == State::Ordinary && !w.trial.AboutConstants() && w.trial.Of() == 7u && w.trial.Wants(true));
		CHECK(w.Make(1.2, 0.6) == Program::XeFGs);
		CHECK(w.Stays(1.2, 0.6) == Program::Constant);
	}
	{
		Warps w; // and before the first
		w.trial.For(7u);
		w.Make(0.8, 0.6);
		w.Again();
		CHECK(w.trial.Of() == 0u && w.trial.First() == State::Running);
		w.trial.For(7u);
		CHECK(w.Stays(0.8, 0.6) == Program::Constant);
	}
	{
		Warps w; // while something else is measured nothing is decided, and what is known runs
		w.trial.For(7u);
		for (int i = 0; i < 1000; ++i)
			CHECK(w.Make(0.8, 0.6, true, false) == Program::Rewritten && w.coming.back().first == 0u);
		CHECK(w.trial.First() == State::Running && w.Stays(0.8, 0.6) == Program::Constant);
		CHECK(w.Make(0.8, 0.6, true, false) == Program::Constant && w.Make(0.8, 0.6, false, false) == Program::Rewritten);
	}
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
	// Several kernels, as an RX 6000 has them: the quickest stays, whichever it is and whomever it met first
	const struct { const char* name; std::array<double, KernelContest::kMost> takes; uint32_t rivals, best; } contests[] = {
		{ "the third is the quickest", { 1.0, 0.95, 0.88 }, 0b110u, 2u },
		{ "the second is the quickest", { 1.0, 0.9, 0.95 }, 0b110u, 1u },
		{ "the third, after the second lost", { 1.0, 1.1, 0.93 }, 0b110u, 2u },
		{ "the ordinary one", { 1.0, 1.05, 1.04 }, 0b110u, 0u },
		{ "the third alone", { 1.0, 0.5, 0.9 }, 0b100u, 2u },
		{ "one alone, as before", { 1.0, 0.9 }, 0b010u, 1u },
		{ "four", { 1.0, 0.95, 0.99, 0.85 }, 0b1110u, 3u },
	};
	for (const auto& [cardName, card] : cards)
		for (const auto& [name, takes, rivals, best] : contests)
		{
			uint32_t right = 0u, over = 0u, changes = 0u, unasked = 0u;
			int longest = 0;
			double gain = 0.0;
			constexpr uint32_t kFew = 100u;
			for (uint32_t seed = 1u; seed <= kFew; ++seed)
			{
				const Ended e = Meet(card, takes, rivals, seed);
				right += e.best == best;
				over += e.over;
				changes += static_cast<uint32_t>(e.changes);
				longest = std::max(longest, e.pictures);
				gain += e.gain / kFew;
				for (uint32_t k = 0u; k < KernelContest::kMost; ++k)
					unasked += (rivals >> k & 1u) == 0u && e.waited[k] != 0;
			}
			if (print)
				std::printf("%-30s %-34s right %3u, at most %d pictures, says %.1f %% quicker\n", cardName, name, right, longest, gain * 100.0);
			CHECK(over == kFew && changes == 0u && unasked == 0u);
			CHECK(right >= (card.hitches > 0.1 ? kFew * 99u / 100u : kFew));
			CHECK(std::abs(1.0 - gain - takes[best]) < 0.02);
		}
	{
		const auto play = [](KernelContest& contest, const std::array<double, KernelContest::kMost>& takes, uint32_t until) {
			int n = 0;
			for (; n < 5000 && contest.Rival() != until; ++n)
			{
				const auto turn = contest.Next();
				contest.Took(turn.tag, 0.001 * takes[turn.kernel] * (1.0 + 0.001 * (n * 7 % 5)));
			}
			return n;
		};
		const std::array<double, KernelContest::kMost> takes{ 1.0, 0.8, 0.7 };
		// What each of them did against whom, for the log
		KernelContest contest;
		CHECK(contest.Rival() == 0u && contest.Best() == 0u && contest.Next().kernel == 0u && contest.Next().tag == 0u);
		CHECK(contest.For(7u, 0b110u) && !contest.For(7u, 0b110u) && contest.Rival() == 1u);
		play(contest, takes, 2u);
		CHECK(contest.Best() == 1u && contest.Of(1u).state == State::Fast && contest.Of(1u).against == 0u && contest.Of(2u).state == State::Running);
		play(contest, takes, 0u);
		CHECK(contest.Best() == 2u && contest.Of(2u).state == State::Fast && contest.Of(2u).against == 1u && std::abs(contest.Of(2u).gain - 0.125) < 0.01);
		CHECK(std::abs(contest.Gain() - 0.3) < 0.01 && contest.Next().kernel == 2u);
		// The best one is gone, or there's one more: from the start
		CHECK(contest.For(7u, 0b010u) && contest.Best() == 0u && contest.Rival() == 1u);
		CHECK(contest.For(7u, 0b110u));
		// One that hasn't won is gone, before its trial, in it or after it: the rest stays as it is
		play(contest, takes, 2u);
		CHECK(!contest.For(7u, 0b010u) && contest.Rival() == 0u && contest.Best() == 1u && contest.Of(1u).state == State::Fast);
		CHECK(contest.For(8u, 0b110u) && !contest.For(8u, 0b100u) && contest.Rival() == 2u && contest.Best() == 0u);
		play(contest, takes, 0u);
		CHECK(contest.Best() == 2u && contest.Of(2u).against == 0u && contest.Of(1u).state == State::Running);
		CHECK(!contest.For(8u, 0b100u) && contest.For(9u, 0b100u) && contest.Best() == 0u);
		// Times of the kernel before don't count for the next one
		KernelContest late;
		late.For(1u, 0b110u);
		uint32_t old = 0u;
		while (old == 0u)
			old = late.Next().tag;
		late.For(1u, 0b100u);
		for (int i = 0; i < 100; ++i)
			late.Took(old, 1e-6);
		CHECK(late.Rival() == 2u && late.Best() == 0u);
		// Without times the first one runs, as it does alone, and it isn't asked for the others
		KernelContest none;
		none.For(1u, 0b110u);
		for (int n = 0; n < 5000 && none.Rival() != 0u; ++n)
			none.Took(none.Next().tag, 0.0);
		CHECK(none.Rival() == 0u && none.Best() == 1u && none.Of(1u).state == State::NoTimes && none.Of(2u).state == State::Running && none.Gain() == 0.0);
	}
	TestWarps();
	std::printf("kernel_trial_test: %d checks, %d failed\n", gChecks, gFailed);
	return gFailed != 0;
}
