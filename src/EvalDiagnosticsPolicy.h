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


// Diagnostic GPU completion stamp ring (v17r91).
// Uses ID3D12GraphicsCommandList2::WriteBufferImmediate only (no CopyBufferRegion fallback). Command lists lacking
// ID3D12GraphicsCommandList2 skip stamping and count that slot as "unknown".
// The CPU runs frames ahead of the GPU, so a stamp that has not landed yet is not proof of anything. A stamp counts
// as "incomplete" (its command list was never executed) only when a later stamp from the same generator has landed:
// one queue runs lists in order. Not landed and nothing later landed is "late" (GPU still behind); at release, stamps
// still in flight are "pending". Periodic logs never flush the ring.
class CompletionStampRing
{
public:
	static constexpr uint32_t kRingSize = 16u;

	enum class SlotKind : uint8_t
	{
		Empty = 0,
		Stamped = 1,
		Unknown = 2,
	};

	enum class HarvestResult : uint8_t
	{
		None = 0,
		Completed = 1,
		Incomplete = 2,
		Unknown = 3,
		Late = 4,
	};

	uint32_t NextSlot() const noexcept
	{
		return static_cast<uint32_t>(cursor_ % kRingSize);
	}

	// readback: the kRingSize mapped stamp values (may be null: nothing landed)
	HarvestResult ConsumeSlot(uint32_t slot, const uint32_t* readback) noexcept
	{
		if (slot >= kRingSize)
			return HarvestResult::None;
		const HarvestResult r = Classify(slot, readback);
		kinds_[slot] = SlotKind::Empty;
		expected_[slot] = 0u;
		Count(r);
		return r;
	}

	uint32_t PrepareStamp(uint32_t slot, bool hasCmdList2) noexcept
	{
		if (slot >= kRingSize)
			return 0u;

		++cursor_;
		if (!hasCmdList2)
		{
			kinds_[slot] = SlotKind::Unknown;
			expected_[slot] = 0u;
			return 0u;
		}

		uint32_t val = static_cast<uint32_t>(nextSeq_ & 0xFFFFFFFFull);
		if (val == 0u)
		{
			++nextSeq_;
			val = 1u;
		}
		++nextSeq_;
		kinds_[slot] = SlotKind::Stamped;
		expected_[slot] = val;
		return val;
	}

	// Release: classify what is left; stamps neither landed nor overtaken are "pending", never "incomplete"
	void FlushRemaining(const uint32_t* readback) noexcept
	{
		HarvestResult results[kRingSize]{};
		for (uint32_t i = 0u; i < kRingSize; ++i)
			results[i] = Classify(i, readback);
		for (uint32_t i = 0u; i < kRingSize; ++i)
		{
			if (results[i] == HarvestResult::Late)
				++pending_;
			else
				Count(results[i]);
			kinds_[i] = SlotKind::Empty;
			expected_[i] = 0u;
		}
	}

	void Reset(bool resetCounters = true) noexcept
	{
		for (uint32_t i = 0u; i < kRingSize; ++i)
		{
			kinds_[i] = SlotKind::Empty;
			expected_[i] = 0u;
		}
		cursor_ = 0u;
		if (resetCounters)
			ResetCounters();
	}

	void ResetCounters() noexcept
	{
		completed_ = 0u;
		incomplete_ = 0u;
		unknown_ = 0u;
		late_ = 0u;
		pending_ = 0u;
	}

	uint64_t CompletedCount() const noexcept { return completed_; }
	uint64_t IncompleteCount() const noexcept { return incomplete_; }
	uint64_t UnknownCount() const noexcept { return unknown_; }
	uint64_t LateCount() const noexcept { return late_; }
	uint64_t PendingCount() const noexcept { return pending_; }
	uint64_t TotalSampled() const noexcept { return completed_ + incomplete_ + unknown_ + late_ + pending_; }

	std::string FormatSummary(const char* backendTag = "D3D12", const char* eventTag = "periodic") const
	{
		char buf[224]{};
		std::snprintf(buf, sizeof(buf),
			"completion_stamp [%s/%s] completed=%llu incomplete=%llu late=%llu pending=%llu unknown=%llu",
			backendTag ? backendTag : "D3D12",
			eventTag ? eventTag : "periodic",
			static_cast<unsigned long long>(completed_),
			static_cast<unsigned long long>(incomplete_),
			static_cast<unsigned long long>(late_),
			static_cast<unsigned long long>(pending_),
			static_cast<unsigned long long>(unknown_));
		return buf;
	}

private:
	HarvestResult Classify(uint32_t slot, const uint32_t* readback) const noexcept
	{
		const SlotKind kind = kinds_[slot];
		if (kind == SlotKind::Empty)
			return HarvestResult::None;
		if (kind == SlotKind::Unknown)
			return HarvestResult::Unknown;
		const uint32_t expected = expected_[slot];
		if (readback && readback[slot] == expected)
			return HarvestResult::Completed;
		// Overtaken: a later stamp (wrapping uint32 sequence) has already landed
		for (uint32_t j = 0u; readback && j < kRingSize; ++j)
		{
			if (j == slot || kinds_[j] != SlotKind::Stamped)
				continue;
			const uint32_t later = expected_[j];
			if (static_cast<int32_t>(later - expected) > 0 && readback[j] == later)
				return HarvestResult::Incomplete;
		}
		return HarvestResult::Late;
	}

	void Count(HarvestResult r) noexcept
	{
		switch (r)
		{
		case HarvestResult::Completed: ++completed_; break;
		case HarvestResult::Incomplete: ++incomplete_; break;
		case HarvestResult::Unknown: ++unknown_; break;
		case HarvestResult::Late: ++late_; break;
		default: break;
		}
	}

	SlotKind kinds_[kRingSize]{};
	uint32_t expected_[kRingSize]{};
	uint64_t cursor_{ 0u };
	uint64_t nextSeq_{ 1u };
	uint64_t completed_{ 0u };
	uint64_t incomplete_{ 0u };
	uint64_t unknown_{ 0u };
	uint64_t late_{ 0u };
	uint64_t pending_{ 0u };
};

} // namespace EvalDiag
