#pragma once

// Lock-free producer admission with a terminal close bit packed into the same atomic as the active count
// (adapted from ReLimiter v4.1.10 ShutdownAdmission). Zero mutex overhead on hot-path hooks; owners call
// Close() + WaitDrained(timeoutMs) during context teardown (never blocking under DLL_PROCESS_DETACH).

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

class ShutdownAdmission
{
public:
	class Guard
	{
	public:
		explicit Guard(ShutdownAdmission& admission) noexcept
			: admission_(&admission), entered_(admission.TryEnter())
		{
		}

		~Guard() noexcept
		{
			if (entered_ && admission_)
				admission_->Leave();
		}

		Guard(const Guard&) = delete;
		Guard& operator=(const Guard&) = delete;

		explicit operator bool() const noexcept { return entered_; }

	private:
		ShutdownAdmission* admission_ = nullptr;
		bool entered_ = false;
	};

	bool Open() noexcept
	{
		uint32_t expected = kClosed;
		return state_.compare_exchange_strong(expected, 0u, std::memory_order_acq_rel);
	}

	bool TryEnter() noexcept
	{
		uint32_t state = state_.load(std::memory_order_acquire);
		while ((state & kClosed) == 0u && state != kClosed - 1u)
		{
			if (state_.compare_exchange_weak(state, state + 1u, std::memory_order_acq_rel, std::memory_order_acquire))
				return true;
		}
		return false;
	}

	void Leave() noexcept
	{
		state_.fetch_sub(1u, std::memory_order_release);
	}

	void Close() noexcept
	{
		state_.fetch_or(kClosed, std::memory_order_acq_rel);
	}

	bool IsClosed() const noexcept
	{
		return (state_.load(std::memory_order_acquire) & kClosed) != 0u;
	}

	uint32_t ActiveCount() const noexcept
	{
		return state_.load(std::memory_order_acquire) & ~kClosed;
	}

	bool IsDrained() const noexcept
	{
		return state_.load(std::memory_order_acquire) == kClosed;
	}

	bool WaitDrained(uint32_t timeoutMs) const noexcept
	{
		if (IsDrained())
			return true;
		const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
		while (!IsDrained())
		{
			if (std::chrono::steady_clock::now() >= deadline)
				return false;
			std::this_thread::yield();
		}
		return true;
	}

private:
	static constexpr uint32_t kClosed = uint32_t{ 1 } << 31;
	std::atomic<uint32_t> state_{ kClosed };
};
