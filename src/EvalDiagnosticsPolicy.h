#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform evaluation diagnostics, Execute error/warning deduplication,
// 3-evaluation state-transition trace window, >=1s gap detection, and 300-real-frame
// periodic summary helpers shared by both D3D12 (FrameGenerator) and Vulkan (VulkanRuntime) (v17r58d).

#include <cstdint>
#include <cstdio>
#include <string>

namespace EvalDiag
{

inline constexpr uint32_t kSummaryIntervalRealFrames = 300u;
inline constexpr uint32_t kTransitionDiagWindow = 3u;
inline constexpr uint64_t kGapThresholdMs = 1000ull;

enum class EvalOutcome : uint8_t
{
	Interpolated = 0,
	NoContext = 1,
	MissingPair = 2,
	Warning = 3,
	Cooldown = 4,
	Disabled = 5,
	Failed = 6,
};

inline constexpr const char* EvalOutcomeName(EvalOutcome o) noexcept
{
	switch (o)
	{
	case EvalOutcome::Interpolated: return "interpolated";
	case EvalOutcome::NoContext:    return "no_context";
	case EvalOutcome::MissingPair:  return "missing_pair";
	case EvalOutcome::Warning:      return "warning";
	case EvalOutcome::Cooldown:     return "cooldown";
	case EvalOutcome::Disabled:     return "disabled";
	case EvalOutcome::Failed:       return "failed";
	default:                        return "unknown";
	}
}

struct StartEvent
{
	bool gapDetected{ false };
	uint64_t gapMs{ 0u };
	bool inDiagWindow{ false };
	const char* transitionReason{ nullptr };
};

class Tracker
{
public:
	void OnContextRecreated() noexcept
	{
		diagWindowRemaining_ = kTransitionDiagWindow;
		pendingTransitionReason_ = "context_recreated";
	}

	StartEvent OnEvalStart(uint64_t nowMs, uint32_t frameCount, bool enableInterp, bool resetRequested) noexcept
	{
		StartEvent ev{};
		if (hasLastEvalMs_ && nowMs >= lastEvalMs_)
		{
			const uint64_t delta = nowMs - lastEvalMs_;
			if (delta >= kGapThresholdMs)
			{
				ev.gapDetected = true;
				ev.gapMs = delta;
			}
		}
		lastEvalMs_ = nowMs;
		hasLastEvalMs_ = true;

		const char* reason = pendingTransitionReason_;
		pendingTransitionReason_ = nullptr;
		if (!seenFirstEval_)
		{
			seenFirstEval_ = true;
			reason = "first_eval";
			diagWindowRemaining_ = kTransitionDiagWindow;
		}
		else if (resetRequested)
		{
			reason = "reset";
			diagWindowRemaining_ = kTransitionDiagWindow;
		}
		else if (enableInterp != lastEnableInterp_)
		{
			reason = enableInterp ? "interp_on" : "interp_off";
			diagWindowRemaining_ = kTransitionDiagWindow;
		}
		else if (frameCount != lastFrameCount_)
		{
			reason = "multiframe_change";
			diagWindowRemaining_ = kTransitionDiagWindow;
		}
		lastEnableInterp_ = enableInterp;
		lastFrameCount_ = frameCount;

		if (diagWindowRemaining_ > 0u)
		{
			ev.inDiagWindow = true;
			ev.transitionReason = reason ? reason : "window";
			--diagWindowRemaining_;
		}
		return ev;
	}

	// Records one Evaluate outcome. Returns true when a 300-real-frame periodic summary is due.
	bool RecordOutcome(EvalOutcome outcome, bool isRealFrameStart) noexcept
	{
		++totalEvals_;
		switch (outcome)
		{
		case EvalOutcome::Interpolated: ++interpolated_; break;
		case EvalOutcome::NoContext:    ++noContext_; break;
		case EvalOutcome::MissingPair:  ++missingPair_; break;
		case EvalOutcome::Warning:      ++warnings_; break;
		case EvalOutcome::Cooldown:     ++cooldown_; break;
		case EvalOutcome::Disabled:     ++disabled_; break;
		case EvalOutcome::Failed:       ++failed_; break;
		}
		if (isRealFrameStart)
		{
			++realFrames_;
			if (realFrames_ - lastSummaryRealFrame_ >= kSummaryIntervalRealFrames)
			{
				lastSummaryRealFrame_ = realFrames_;
				return true;
			}
		}
		return false;
	}

	uint64_t TotalEvals() const noexcept { return totalEvals_; }
	uint64_t RealFrames() const noexcept { return realFrames_; }
	uint64_t InterpolatedCount() const noexcept { return interpolated_; }
	uint64_t NoContextCount() const noexcept { return noContext_; }
	uint64_t MissingPairCount() const noexcept { return missingPair_; }
	uint64_t WarningCount() const noexcept { return warnings_; }
	uint64_t CooldownCount() const noexcept { return cooldown_; }
	uint64_t DisabledCount() const noexcept { return disabled_; }
	uint64_t FailedCount() const noexcept { return failed_; }

	std::string FormatSummary(const char* backendTag, const char* eventTag = "periodic") const
	{
		char buf[256]{};
		std::snprintf(buf, sizeof(buf),
			"eval_summary [%s/%s] evals=%llu real=%llu ok=%llu no_ctx=%llu missing_pair=%llu warn=%llu cooldown=%llu disabled=%llu fail=%llu",
			backendTag ? backendTag : "unknown",
			eventTag ? eventTag : "periodic",
			static_cast<unsigned long long>(totalEvals_),
			static_cast<unsigned long long>(realFrames_),
			static_cast<unsigned long long>(interpolated_),
			static_cast<unsigned long long>(noContext_),
			static_cast<unsigned long long>(missingPair_),
			static_cast<unsigned long long>(warnings_),
			static_cast<unsigned long long>(cooldown_),
			static_cast<unsigned long long>(disabled_),
			static_cast<unsigned long long>(failed_));
		return buf;
	}

private:
	bool hasLastEvalMs_{ false };
	uint64_t lastEvalMs_{ 0u };
	bool seenFirstEval_{ false };
	bool lastEnableInterp_{ true };
	uint32_t lastFrameCount_{ 1u };
	uint32_t diagWindowRemaining_{ 0u };
	const char* pendingTransitionReason_{ nullptr };

	uint64_t totalEvals_{ 0u };
	uint64_t realFrames_{ 0u };
	uint64_t lastSummaryRealFrame_{ 0u };
	uint64_t interpolated_{ 0u };
	uint64_t noContext_{ 0u };
	uint64_t missingPair_{ 0u };
	uint64_t warnings_{ 0u };
	uint64_t cooldown_{ 0u };
	uint64_t disabled_{ 0u };
	uint64_t failed_{ 0u };
};

// Deduplicates repeated Execute error/warning codes to prevent per-frame log spam at 3x-6x MFG.
// Reports suppressed repeat counts when the code changes, when Execute recovers, or at shutdown.
class ExecuteErrorDeduper
{
public:
	struct Decision
	{
		bool shouldLog{ false };
		bool hasPrevSummary{ false };
		int32_t prevCode{ 0 };
		uint64_t prevSuppressed{ 0u };
	};

	Decision Record(int32_t code, bool forceLog = false) noexcept
	{
		Decision d{};
		if (!active_)
		{
			active_ = true;
			lastCode_ = code;
			suppressed_ = 0u;
			d.shouldLog = true;
			return d;
		}
		if (code != lastCode_)
		{
			if (suppressed_ > 0u)
			{
				d.hasPrevSummary = true;
				d.prevCode = lastCode_;
				d.prevSuppressed = suppressed_;
			}
			lastCode_ = code;
			suppressed_ = 0u;
			d.shouldLog = true;
			return d;
		}
		if (forceLog)
		{
			if (suppressed_ > 0u)
			{
				d.hasPrevSummary = true;
				d.prevCode = lastCode_;
				d.prevSuppressed = suppressed_;
				suppressed_ = 0u;
			}
			d.shouldLog = true;
			return d;
		}
		++suppressed_;
		d.shouldLog = false;
		return d;
	}

	Decision OnSuccess() noexcept
	{
		Decision d{};
		if (active_)
		{
			if (suppressed_ > 0u)
			{
				d.hasPrevSummary = true;
				d.prevCode = lastCode_;
				d.prevSuppressed = suppressed_;
			}
			active_ = false;
			lastCode_ = 0;
			suppressed_ = 0u;
		}
		return d;
	}

	Decision FlushPending() noexcept
	{
		return OnSuccess();
	}

private:
	bool active_{ false };
	int32_t lastCode_{ 0 };
	uint64_t suppressed_{ 0u };
};

} // namespace EvalDiag
