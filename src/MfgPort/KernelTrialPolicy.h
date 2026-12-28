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

} // namespace xefg_dp4a_perf
