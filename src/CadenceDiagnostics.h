#pragma once

#include <algorithm>
#include <cstdint>

namespace CadenceDiagnostics
{
	struct LogReport
	{
		bool ready = false;
		uint32_t frames = 0;
		float baseMs = 0.0f;
		float fps = 0.0f;
		float waitAvgMs = 0.0f;
		uint32_t reanchors = 0;
	};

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
		static constexpr uint32_t kFirstLogWindowFrames = 60u;
		static constexpr uint32_t kLogWindowFrames = 300u;

		// Observe a new real-frame boundary at monotonic timestamp `nowNs`.
		// `downstreamWaitNs` is any synchronous downstream wait elapsed since the previous real frame.
		// When `outLogReport` is provided, emits a periodic summary every kLogWindowFrames valid frames
		// (first report at kFirstLogWindowFrames) so logs record base_ms/fps alongside GPU bench windows.
		// Returns true when an interruption (>= 500 ms gap) caused a sequence re-anchor.
		bool Observe(uint64_t nowNs, uint64_t downstreamWaitNs = 0, LogReport* outLogReport = nullptr) noexcept
		{
			if (outLogReport)
				*outLogReport = {};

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

				windowSourceMsSum_ += ms;
				windowWaitMsSum_ += static_cast<double>(clampedWaitNs) * 1e-6;
				++windowFrames_;

				const uint32_t target = reportedFirstLog_ ? kLogWindowFrames : kFirstLogWindowFrames;
				if (windowFrames_ >= target)
				{
					if (outLogReport && windowSourceMsSum_ > 0.0)
					{
						const double meanMs = windowSourceMsSum_ / static_cast<double>(windowFrames_);
						outLogReport->ready = true;
						outLogReport->frames = windowFrames_;
						outLogReport->baseMs = static_cast<float>(meanMs);
						outLogReport->fps = static_cast<float>(1000.0 / meanMs);
						outLogReport->waitAvgMs = static_cast<float>(windowWaitMsSum_ / static_cast<double>(windowFrames_));
						outLogReport->reanchors = windowReanchors_;
					}
					windowFrames_ = 0;
					windowSourceMsSum_ = 0.0;
					windowWaitMsSum_ = 0.0;
					windowReanchors_ = 0;
					reportedFirstLog_ = true;
				}
			}
			else if (interrupted)
			{
				// Preserve the last healthy EMA as a fallback reading, but do not blend the
				// first post-stall interval into the pre-stall sequence.
				hasSequence_ = false;
				++reanchorCount_;
				++windowReanchors_;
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
		double windowSourceMsSum_ = 0.0;
		double windowWaitMsSum_ = 0.0;
		uint32_t windowFrames_ = 0;
		uint32_t windowReanchors_ = 0;
		uint32_t reanchorCount_ = 0;
		bool started_ = false;
		bool hasSequence_ = false;
		bool hasReading_ = false;
		bool reportedFirstLog_ = false;
	};
} // namespace CadenceDiagnostics
