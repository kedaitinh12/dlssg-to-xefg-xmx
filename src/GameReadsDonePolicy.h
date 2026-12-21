#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform policy for shared "game reads done after eval 1" invariant.
// Used by OptiScaler InputsCaptured reporting (Step 1) and future queue overlap (O1).
// Zero platform/graphics-API dependencies so Linux CI exercises it directly.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace game_reads_done
{

inline constexpr uint64_t kSummaryIntervalMs = 10'000ull;
inline constexpr uint32_t kFrameSlotCount = 3u;

inline constexpr uint32_t NextFrameSlot(uint32_t current) noexcept
{
	return (current + 1u) % kFrameSlotCount;
}

inline constexpr uint32_t PrevFrameSlot(uint32_t current) noexcept
{
	return (current + kFrameSlotCount - 1u) % kFrameSlotCount;
}

inline constexpr bool ShouldUseCaptureList(bool hasCaptureList, bool isCopyCmdList) noexcept
{
	return hasCaptureList && !isCopyCmdList;
}

struct Inputs
{
	bool hasContext = false;
	bool hasXefgHandle = false;
	bool interpEnabled = false;
	bool captureOk = false;
	bool hasAllInputs = false;
	bool fp16NoContext = false;
	bool copyMatchesOutput = false;
	bool strictSubrectMismatch = false;
	bool verifyOn = false;
	bool mfgDirectPair = false;
	bool intelBridge = false;
	bool vkWmmaBridge = false;
	bool vkd3d = false;
};

struct Decision
{
	bool done = false;
	const char* reason = "no_context";
};

inline constexpr const char* kKnownReasons[] = {
	"no_context",
	"interp_off",
	"missing_input",
	"capture_failed",
	"fp16_no_context",
	"copy_mismatch",
	"subrect_mismatch",
	"verify_on",
	"mfg_direct",
	"intel_bridge",
	"vk_wmma_bridge",
	"vkd3d",
	"ok"
};
inline constexpr size_t kKnownReasonCount = sizeof(kKnownReasons) / sizeof(kKnownReasons[0]);

// Fixed priority order so logs stay stable across builds:
// no_context, interp_off, missing_input, capture_failed, fp16_no_context,
// copy_mismatch, subrect_mismatch, verify_on, mfg_direct,
// intel_bridge, vk_wmma_bridge, vkd3d, ok.
inline Decision Decide(const Inputs& in) noexcept
{
	if (!in.hasContext || !in.hasXefgHandle)
		return { false, "no_context" };
	if (!in.interpEnabled)
		return { false, "interp_off" };
	if (!in.hasAllInputs)
		return { false, "missing_input" };
	if (!in.captureOk)
		return { false, "capture_failed" };
	if (in.fp16NoContext)
		return { false, "fp16_no_context" };
	if (!in.copyMatchesOutput)
		return { false, "copy_mismatch" };
	if (in.strictSubrectMismatch)
		return { false, "subrect_mismatch" };
	if (in.verifyOn)
		return { false, "verify_on" };
	if (in.mfgDirectPair)
		return { false, "mfg_direct" };
	if (in.intelBridge)
		return { false, "intel_bridge" };
	if (in.vkWmmaBridge)
		return { false, "vk_wmma_bridge" };
	if (in.vkd3d)
		return { false, "vkd3d" };
	return { true, "ok" };
}

enum class LaterEvalAction : uint8_t
{
	UseGameBackbuffer = 0,
	UseDllCopy = 1,
	DropLeaveOutput = 2
};

struct LaterEvalInput
{
	uint32_t frameIndex = 1u;
	bool pairDoneSet = false;
	uint64_t pairDoneGen = 0u;
	bool hasContext = false;
	uint64_t contextGen = 0u;
	bool pairValid = false;
	bool hasCapturedBackbuffer = false;
};

// Decides how eval 2..N should handle real-frame reads:
// - If eval 1 did not promise game-reads-done (or frameIndex == 1), read game backbuffer as usual.
// - If eval 1 promised done but context was reset/invalidated or captured copy vanished mid-pair,
//   leave output untouched (DropLeaveOutput) rather than reading the released game backbuffer.
// - Otherwise redirect R1/R2/R3 reads to the DLL's captured backbuffer copy.
inline LaterEvalAction ResolveLaterEval(const LaterEvalInput& in) noexcept
{
	if (in.frameIndex <= 1u || !in.pairDoneSet)
		return LaterEvalAction::UseGameBackbuffer;
	if (!in.hasContext || in.contextGen != in.pairDoneGen || !in.pairValid || !in.hasCapturedBackbuffer)
		return LaterEvalAction::DropLeaveOutput;
	return LaterEvalAction::UseDllCopy;
}

inline std::string FormatDecisionJson(const Decision& d)
{
	const char* reason = (d.reason && d.reason[0] != '\0') ? d.reason : "unknown";
	const bool overlapEligible = (std::strcmp(reason, "ok") == 0);
	char buf[256]{};
	const int n = std::snprintf(buf, sizeof(buf),
		"game_reads_done {\"inputs_captured\":%u,\"overlap_eligible\":%s,\"reason\":\"%s\"}",
		d.done ? 1u : 0u,
		overlapEligible ? "true" : "false",
		reason);
	return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string();
}

struct SummaryWindow
{
	uint64_t sets = 0u;
	uint64_t done = 0u;
	uint64_t redirectedReal = 0u;
	uint64_t redirectedSkip = 0u;
	uint64_t redirectedBorder = 0u;
	uint64_t setDropped = 0u;
	const char* topReason = "none";
};

inline std::string FormatSummaryJson(const SummaryWindow& w)
{
	const char* top = (w.topReason && w.topReason[0] != '\0') ? w.topReason : "none";
	char buf[320]{};
	const int n = std::snprintf(buf, sizeof(buf),
		"game_reads_done_summary {\"sets\":%llu,\"done\":%llu,\"redirected_real\":%llu,"
		"\"redirected_skip\":%llu,\"redirected_border\":%llu,\"set_dropped\":%llu,\"top_reason\":\"%s\"}",
		static_cast<unsigned long long>(w.sets),
		static_cast<unsigned long long>(w.done),
		static_cast<unsigned long long>(w.redirectedReal),
		static_cast<unsigned long long>(w.redirectedSkip),
		static_cast<unsigned long long>(w.redirectedBorder),
		static_cast<unsigned long long>(w.setDropped),
		top);
	return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string();
}

class SummaryTracker
{
public:
	void Reset() noexcept
	{
		window_ = {};
		for (size_t i = 0; i < kKnownReasonCount; ++i)
			reasonCounts_[i] = 0u;
		windowStartMs_ = 0u;
	}

	void RecordSet(const Decision& dec) noexcept
	{
		++window_.sets;
		if (dec.done)
			++window_.done;
		if (dec.reason)
		{
			for (size_t i = 0; i < kKnownReasonCount; ++i)
			{
				if (std::strcmp(kKnownReasons[i], dec.reason) == 0)
				{
					++reasonCounts_[i];
					break;
				}
			}
		}
	}

	void RecordRedirectedReal() noexcept { ++window_.redirectedReal; }
	void RecordRedirectedSkip() noexcept { ++window_.redirectedSkip; }
	void RecordRedirectedBorder() noexcept { ++window_.redirectedBorder; }
	void RecordSetDropped() noexcept { ++window_.setDropped; }

	bool MaybeFlush(uint64_t nowMs, SummaryWindow& out) noexcept
	{
		if (windowStartMs_ == 0u)
		{
			windowStartMs_ = nowMs;
			return false;
		}
		if (nowMs < windowStartMs_ || (nowMs - windowStartMs_) < kSummaryIntervalMs)
			return false;
		if (window_.sets == 0u && window_.setDropped == 0u)
		{
			windowStartMs_ = nowMs;
			return false;
		}

		out = window_;
		const char* bestReason = "none";
		uint64_t bestCount = 0u;
		for (size_t i = 0; i < kKnownReasonCount; ++i)
		{
			if (reasonCounts_[i] > bestCount)
			{
				bestCount = reasonCounts_[i];
				bestReason = kKnownReasons[i];
			}
		}
		out.topReason = bestReason;

		window_ = {};
		for (size_t i = 0; i < kKnownReasonCount; ++i)
			reasonCounts_[i] = 0u;
		windowStartMs_ = nowMs;
		return true;
	}

private:
	SummaryWindow window_{};
	uint64_t reasonCounts_[kKnownReasonCount]{};
	uint64_t windowStartMs_ = 0u;
};

} // namespace game_reads_done
