#pragma once

#include <algorithm>
#include <cstdint>

namespace CadenceDiagnostics
{
	// Read-only base-frame cadence estimator for diagnostics / profiling.
	// Excludes measured downstream queue/bridge wait durations so presentation back-pressure
	// does not distort the estimated source frame cadence, and re-anchors cleanly after pauses
	// or menu/alt-tab stalls (>= 500 ms) without blending stale pre-stall samples into the EMA.
	// Strictly diagnostic: performs zero sleeps, waits, or pacing intervention.
	class Tracker
	{
	public:
		static constexpr uint64_t kInterruptionThresholdNs = 500'000'000ull; // 500 ms
		static constexpr double kEmaAlpha = 0.2;

		// Observe a new real-frame boundary at monotonic timestamp `nowNs`.
		// `downstreamWaitNs` is any synchronous downstream wait elapsed since the previous real frame.
		// Returns true when an interruption (>= 500 ms gap) caused a sequence re-anchor.
		bool Observe(uint64_t nowNs, uint64_t downstreamWaitNs = 0) noexcept
		{
			if (!started_)
			{
				started_ = true;
				lastNs_ = nowNs;
				lastDownstreamWaitNs_ = 0;
				return false;
			}

			if (nowNs <= lastNs_)
			{
				lastDownstreamWaitNs_ = 0;
				return false;
			}

			const uint64_t elapsedNs = nowNs - lastNs_;
			const uint64_t clampedWaitNs = std::min(downstreamWaitNs, elapsedNs);
			lastDownstreamWaitNs_ = clampedWaitNs;

			const bool interrupted = elapsedNs >= kInterruptionThresholdNs;
			const uint64_t sourceElapsedNs = elapsedNs - clampedWaitNs;

			if (!interrupted && sourceElapsedNs > 0)
			{
				const double ms = static_cast<double>(sourceElapsedNs) * 1e-6;
				emaMs_ = hasSequence_ ? (emaMs_ + (ms - emaMs_) * kEmaAlpha) : ms;
				hasSequence_ = true;
				hasReading_ = true;
			}
			else if (interrupted)
			{
				// Preserve the last healthy EMA as a fallback reading, but do not blend the
				// first post-stall interval into the pre-stall sequence.
				hasSequence_ = false;
				++reanchorCount_;
			}

			lastNs_ = nowNs;
			return interrupted;
		}

		void RestartSequence() noexcept
		{
			started_ = false;
			hasSequence_ = false;
			lastDownstreamWaitNs_ = 0;
		}

		void Reset() noexcept { *this = {}; }

		bool HasReading() const noexcept { return hasReading_ && emaMs_ > 0.0; }
		bool HasActiveSequence() const noexcept { return hasSequence_; }
		float BaseFrameMs() const noexcept { return hasReading_ ? static_cast<float>(emaMs_) : 0.0f; }
		float BaseFps() const noexcept { return (hasReading_ && emaMs_ > 0.0) ? static_cast<float>(1000.0 / emaMs_) : 0.0f; }
		float LastDownstreamWaitMs() const noexcept { return static_cast<float>(static_cast<double>(lastDownstreamWaitNs_) * 1e-6); }
		uint32_t ReanchorCount() const noexcept { return reanchorCount_; }

	private:
		uint64_t lastNs_ = 0;
		uint64_t lastDownstreamWaitNs_ = 0;
		double emaMs_ = 0.0;
		uint32_t reanchorCount_ = 0;
		bool started_ = false;
		bool hasSequence_ = false;
		bool hasReading_ = false;
	};
} // namespace CadenceDiagnostics
