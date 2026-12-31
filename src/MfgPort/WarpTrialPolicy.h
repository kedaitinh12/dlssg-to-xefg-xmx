#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Which of the warp's programs a card runs, by what they take in the game (KernelTrialPolicy.h). First the rewritten one against XeFG's. Then, where
// there is one, the rewritten one with weights that are declared to be constant (WarpTimes.h) against the one that stayed. That one has to be quicker to
// run: without times it doesn't, and not before XeFG has long written the weights. No Windows types: tests/vulkan_runtime/kernel_trial_test.cpp runs it.

#include "KernelTrialPolicy.h"

#include <array>
#include <cstdint>

namespace xefg_warp_times
{

class WarpTrial
{
public:
	using State = xefg_dp4a_perf::KernelTrial::State;
	enum class Program : uint8_t { XeFGs, Rewritten, Constant };
	struct Turn
	{
		Program program;
		uint32_t tag; // 0: it isn't timed
	};

	// Warps of a generator before its weights are constant to the driver. When XeFG writes them isn't known, but the graphics card has long run the
	// first lists by then, and they are never written again. As many as Valarck's dlssg-to-xefg waits for (TunedNative.inl, GPL-3.0-or-later)
	static constexpr uint32_t kWritten = 240u;

	// The program and the size that it's about. Another one than before, and it begins anew
	void For(uint64_t of) noexcept
	{
		if (of_ == of)
			return;
		of_ = of;
		first_ = State::Running;
		constants_ = false;
		trial_.For(of);
	}
	uint64_t Of() const noexcept { return of_; }

	// ready: the one with constant weights is there, and this generator has made kWritten warps. mayTime: nothing else is being measured
	Turn Next(bool ready, bool mayTime) noexcept
	{
		if (!constants_ && ready && mayTime && (first_ == State::Fast || first_ == State::Ordinary))
		{
			constants_ = true;
			trial_.For(of_ | kSecond);
		}
		if (constants_)
		{
			if (!ready)
				return { Usual(), 0u };
			if (!mayTime)
				return { trial_.Is() == State::Fast ? Program::Constant : Usual(), 0u };
			const auto turn = trial_.Next();
			return Remember({ turn.fast && trial_.Is() != State::NoTimes ? Program::Constant : Usual(), turn.tag });
		}
		if (first_ != State::Running || !mayTime)
			return { Usual(), 0u };
		const auto turn = trial_.Next();
		Learn();
		return Remember({ turn.fast ? Program::Rewritten : Program::XeFGs, turn.tag });
	}

	void Took(uint32_t tag, double seconds) noexcept
	{
		trial_.Took(tag, seconds);
		Learn();
	}

	// Whose turn a time is of
	Program Whose(uint32_t tag) const noexcept { return turns_[((tag & 0xffffu) - 1u) % xefg_dp4a_perf::KernelTrial::kTurns]; }

	// The times that it waits for don't come any more. What is known stays
	void Stop() noexcept
	{
		if (trial_.Is() != State::Running)
			return;
		trial_ = {};
		constants_ = false;
		if (first_ == State::Running)
			of_ = 0u;
	}

	// Whether there's something to do at the next warp: a turn, or another program than the one that is bound. constant: there is one with constant weights
	bool Wants(bool constant) const noexcept
	{
		if (first_ == State::Running || first_ == State::Ordinary)
			return true;
		if (first_ == State::NoTimes)
			return false;
		return constant && (!constants_ || trial_.Is() == State::Running || trial_.Is() == State::Fast);
	}

	State First() const noexcept { return first_; }
	// Whether it's about the constant weights by now, and what is known of them
	bool AboutConstants() const noexcept { return constants_; }
	State Constants() const noexcept { return constants_ ? trial_.Is() : State::Running; }
	// The one that is going on, or was the last
	const xefg_dp4a_perf::KernelTrial& Trial() const noexcept { return trial_; }

private:
	static constexpr uint64_t kSecond = uint64_t{ 1 } << 63u;

	Program Usual() const noexcept { return first_ == State::Ordinary ? Program::XeFGs : Program::Rewritten; }
	void Learn() noexcept
	{
		if (!constants_ && first_ == State::Running)
			first_ = trial_.Is();
	}
	Turn Remember(Turn turn) noexcept
	{
		if (turn.tag != 0u)
			turns_[((turn.tag & 0xffffu) - 1u) % xefg_dp4a_perf::KernelTrial::kTurns] = turn.program;
		return turn;
	}

	xefg_dp4a_perf::KernelTrial trial_;
	uint64_t of_ = 0u;
	State first_ = State::Running;
	bool constants_ = false;
	std::array<Program, xefg_dp4a_perf::KernelTrial::kTurns> turns_{};
};

} // namespace xefg_warp_times
