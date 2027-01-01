#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Whether a faster kernel is faster on this card: it and the ordinary one take turns in the game, and the quicker one stays. Which one that is
// differs between cards and drivers, and a kernel with fewer multiplications can still be the slower one. The idea is Valarck's (v21, src/aco/Trial.h,
// GPL-3.0-or-later), the arithmetic is the mod's own. No Windows types: tests/vulkan_runtime/kernel_trial_test.cpp runs it on made-up cards.
//
// They change with every picture: one, the other, the other, the one. Two pictures that follow each other are compared, so a clock that wanders
// meanwhile is much the same for both, and which of them comes first is made up for each four, so that nothing in the game can go along with it.
// A comparison that is far from the others, as with a hitch, counts only as far as they do. After every 16 of them it's looked at whether the answer
// is sure: the fast one stays only where it's quicker by more than chance. Once decided it's never asked again, until the size or the kernels change.
//
// One of these for each part of the networks that has faster kernels, and only where both give the same picture (Dp4aNetworkPort.cpp compares them):
//
//   const auto turn = trial.Next();              // where the part is recorded
//   record it with the kernel that turn.fast says, and its time (KernelTimes.h) when turn.tag isn't 0
//   trial.Took(turn.tag, seconds);               // some pictures later. 0 when there is no time for it
//
// KernelContest, below, is the same for more than two kernels.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace xefg_dp4a_perf
{

class KernelTrial
{
public:
	enum class State : uint8_t
	{
		Running,
		Fast,     // the fast one is quicker
		Ordinary, // it isn't, or not so that it could be seen
		NoTimes,  // the card gave none. The fast one runs, as it does without a trial
	};
	struct Turn
	{
		bool fast;
		uint32_t tag; // 0: it isn't timed
	};

	static constexpr uint32_t kSettles = 8u;    // turns before the first that counts
	static constexpr uint32_t kLook = 32u;      // turns from one look to the next
	static constexpr uint32_t kLeast = 24u;     // comparisons
	static constexpr uint32_t kTurns = 640u;    // then the answer is what there is
	static constexpr uint32_t kGivesUp = 128u;  // turns, and hardly a time
	static constexpr uint32_t kPatience = 120u; // turns that the last times are waited for
	static constexpr double kSure = 3.3;        // times the error of the mean: it's looked at up to 20 times, each of which could err
	static constexpr double kWorth = 0.003;     // less than this isn't worth another kernel

	// The size of the picture, or anything else that the times depend on. Another one than before, and it begins anew
	void For(uint64_t what) noexcept
	{
		if (what_ == what)
			return;
		const uint32_t epoch = (epoch_ + 1u) & 0xffffu;
		*this = {};
		what_ = what;
		epoch_ = epoch;
	}

	Turn Next() noexcept
	{
		if (state_ != State::Running)
			return { state_ != State::Ordinary, 0u };
		if (settled_ < kSettles)
			return { settled_++ % 2u != 0u, 0u };
		if (turn_ == kTurns)
		{
			if (++waited_ >= kPatience) // what isn't there by now doesn't come
			{
				for (float& t : times_)
					t = t == 0.0f ? kLost : t;
				Look();
			}
			return { state_ == State::Fast || state_ == State::NoTimes, 0u };
		}
		const uint32_t at = turn_++;
		return { Fast(at), 1u + at + (epoch_ << 16u) };
	}

	void Took(uint32_t tag, double seconds) noexcept
	{
		const uint32_t at = (tag & 0xffffu) - 1u;
		if (state_ != State::Running || tag == 0u || tag >> 16u != epoch_ || at >= turn_ || times_[at] != 0.0f)
			return;
		times_[at] = seconds > 0.0 && seconds < 1.0 ? static_cast<float>(seconds) : kLost;
		// Times that are late are taken for lost once those of the look after are there
		if (at >= looked_ + kLook + kLook / 2u)
			for (uint32_t i = looked_; i < looked_ + kLook; ++i)
				times_[i] = times_[i] == 0.0f ? kLost : times_[i];
		Look();
	}

	State Is() const noexcept { return state_; }
	// How much quicker the fast one is, 0.1 for a tenth, and by how much that can be wrong. For the log and the menu
	double Gain() const noexcept { return count_ != 0u ? 1.0 - std::exp(mean_) : 0.0; }
	double Spread() const noexcept { return error_ * kSure; }
	uint32_t Compared() const noexcept { return count_; }

private:
	static constexpr float kLost = -1.0f;
	static constexpr bool Fast(uint32_t at) noexcept
	{
		uint32_t h = (at / 4u + 1u) * 0x9e3779b1u;
		h = (h ^ h >> 15u) * 0x85ebca77u;
		const uint32_t in = at % 4u;
		return (in == 1u || in == 2u) != ((h >> 16u & 1u) != 0u);
	}

	void Look() noexcept
	{
		while (state_ == State::Running && looked_ < kTurns)
		{
			for (uint32_t i = looked_; i < looked_ + kLook; ++i)
				if (times_[i] == 0.0f)
					return;
			looked_ += kLook;
			Judge();
		}
	}

	void Judge() noexcept
	{
		std::array<float, kTurns / 2u> all, v; // the logarithm of how long the fast one takes against the ordinary one
		count_ = 0u;
		for (uint32_t i = 0; i < looked_; i += 2u)
			if (times_[i] > 0.0f && times_[i + 1u] > 0.0f)
			{
				const float x = std::log(times_[i + 1u] / times_[i]);
				all[count_++] = Fast(i) ? -x : x;
			}
		const bool last = looked_ == kTurns;
		if (count_ < kLeast)
		{
			if (last || (looked_ >= kGivesUp && count_ < looked_ / 16u))
				state_ = State::NoTimes;
			return;
		}
		const auto middle = [&] {
			std::nth_element(v.begin(), v.begin() + count_ / 2u, v.begin() + count_);
			return v[count_ / 2u];
		};
		std::copy_n(all.begin(), count_, v.begin());
		const float m = middle();
		for (uint32_t i = 0; i < count_; ++i)
			v[i] = std::abs(all[i] - m);
		const float most = 3.0f * (std::max)(1.4826f * middle(), 0.001f);
		double sum = 0.0, squares = 0.0;
		for (uint32_t i = 0; i < count_; ++i)
			sum += std::clamp(all[i], m - most, m + most);
		mean_ = sum / count_;
		for (uint32_t i = 0; i < count_; ++i)
		{
			const double off = std::clamp(all[i], m - most, m + most) - mean_;
			squares += off * off;
		}
		error_ = std::sqrt(squares / (count_ - 1u) / count_);
		if (mean_ + error_ * kSure < -kWorth)
			state_ = State::Fast;
		else if (mean_ - error_ * kSure > -kWorth || last)
			state_ = State::Ordinary;
	}

	State state_ = State::Running;
	uint64_t what_ = 0u;
	uint32_t epoch_ = 1u, settled_ = 0u, turn_ = 0u, looked_ = 0u, waited_ = 0u, count_ = 0u;
	double mean_ = 0.0, error_ = 0.0;
	std::array<float, kTurns> times_{}; // 0: not there yet
};

// More than two kernels for the same work. The ordinary one is 0 and the others have a number each, from 1 on. In that order they meet the quickest one
// so far, and take its place only where KernelTrial is sure. So one after the other is on trial, and nothing of a kernel has to be there before its turn:
//
//   contest.For(size, rivals);                   // a bit for each of the others that can run
//   contest.Rival();                             // the one that is on trial and has to be there now, 0: it's over
//   const auto turn = contest.Next();            // only once that one is there. Until then Best() runs
//   record it with turn.kernel, and its time when turn.tag isn't 0
//   contest.Took(turn.tag, seconds);
class KernelContest
{
public:
	using State = KernelTrial::State;
	static constexpr uint32_t kMost = 4u; // with the ordinary one
	struct Turn
	{
		uint32_t kernel;
		uint32_t tag; // 0: it isn't timed
	};
	struct Met // what came of a kernel's trial
	{
		State state = State::Running; // it isn't over, or hasn't begun
		uint32_t against = 0u;
		double gain = 0.0, spread = 0.0; // as KernelTrial's
		uint32_t compared = 0u;
	};

	// Another size, or a kernel that wasn't there before, and it begins anew: true then. With one less that hasn't won, the others go on
	bool For(uint64_t what, uint32_t rivals) noexcept
	{
		rivals &= (1u << kMost) - 2u;
		if (begun_ && what_ == what && rivals_ == rivals)
			return false;
		const bool goesOn = begun_ && what_ == what && (rivals & ~rivals_) == 0u && (best_ == 0u || (rivals >> best_ & 1u) != 0u);
		rivals_ = rivals;
		if (goesOn)
		{
			if (rival_ != 0u && (rivals >> rival_ & 1u) == 0u)
				Following();
			return false;
		}
		begun_ = true;
		what_ = what;
		best_ = rival_ = 0u;
		takes_ = 1.0;
		met_ = {};
		Following();
		return true;
	}

	uint32_t Rival() const noexcept { return rival_; }
	uint32_t Best() const noexcept { return best_; }
	const Met& Of(uint32_t kernel) const noexcept { return met_[kernel % kMost]; }
	// How much quicker than the ordinary one the best is, by all the trials that it took to find it
	double Gain() const noexcept { return 1.0 - takes_; }

	Turn Next() noexcept
	{
		if (rival_ == 0u)
			return { best_, 0u };
		const KernelTrial::Turn turn = trial_.Next();
		if (Settled()) // it waited for the last times long enough
			return { best_, 0u };
		return { turn.fast ? rival_ : best_, turn.tag };
	}

	void Took(uint32_t tag, double seconds) noexcept
	{
		if (rival_ == 0u)
			return;
		trial_.Took(tag, seconds);
		Settled();
	}

private:
	bool Settled() noexcept
	{
		const State state = trial_.Is();
		if (state == State::Running)
			return false;
		met_[rival_] = { state, best_, trial_.Gain(), trial_.Spread(), trial_.Compared() };
		if (state == State::Fast)
			takes_ *= 1.0 - trial_.Gain();
		// Without times the first one runs, as it does without a trial, and nothing is known of those after it
		if (state == State::Fast || (state == State::NoTimes && best_ == 0u))
			best_ = rival_;
		if (state == State::NoTimes)
			rival_ = 0u;
		else
			Following();
		return true;
	}

	void Following() noexcept
	{
		do
			++rival_;
		while (rival_ < kMost && (rivals_ >> rival_ & 1u) == 0u);
		if (rival_ == kMost)
			rival_ = 0u;
		else
			trial_.For(++trials_); // so that a time that is late counts for none but its own
	}

	KernelTrial trial_;
	std::array<Met, kMost> met_{};
	uint64_t what_ = 0u, trials_ = 0u;
	uint32_t rivals_ = 0u, rival_ = 0u, best_ = 0u;
	double takes_ = 1.0;
	bool begun_ = false;
};

} // namespace xefg_dp4a_perf
