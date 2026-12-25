#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform policy for O1a D3D12 host queue overlap (release game after eval K).
// Derived from Delta-FG (build 37) overlap concept on top of dlssg-to-xefg (FakeMichau, GPLv3).
// Zero Win32/D3D12 dependencies so Linux check_syntax.sh and policy_test exercise it directly.

#include "QueueProbePolicy.h"
#include "MfgPort/CrashLatchPolicy.h"

#include <algorithm>
#include <cctype>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>

namespace OverlapPolicy
{
	inline constexpr uint32_t kMaxOverlappedGenFrames = 3u;
	inline constexpr uint64_t kStatsLogIntervalFrames = 600u;
	inline constexpr uint64_t kCrashLatchClearFrames = 600u;
	inline constexpr uint32_t kMirrorWaitTimeoutMs = 500u;
	inline constexpr uint32_t kMirrorJoinTimeoutMs = 1000u;

	// Parses XEFG_OVERLAP env string: returns 1 (explicit on), 0 (explicit off), -1 (unset/unrecognized).
	inline int ParseOverlapEnv(std::string_view raw) noexcept
	{
		size_t b = 0;
		size_t e = raw.size();
		while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
		while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
		if (b >= e)
			return -1;
		const std::string_view s = raw.substr(b, e - b);
		auto ieq = [&](const char* lit) noexcept {
			const size_t n = std::strlen(lit);
			if (s.size() != n)
				return false;
			for (size_t i = 0; i < n; ++i)
			{
				if (std::tolower(static_cast<unsigned char>(s[i])) != static_cast<unsigned char>(lit[i]))
					return false;
			}
			return true;
		};
		if (ieq("2") || ieq("all") || ieq("both") || ieq("dlssg"))
			return 2;
		if (ieq("1") || ieq("true") || ieq("on") || ieq("yes") || ieq("host"))
			return 1;
		if (ieq("0") || ieq("false") || ieq("off") || ieq("no"))
			return 0;
		return -1;
	}

	inline int ParseOverlapEnv(std::wstring_view raw) noexcept
	{
		char buf[32]{};
		size_t n = 0;
		for (wchar_t ch : raw)
		{
			if (ch < 0 || ch > 127)
				return -1;
			if (n + 1 >= sizeof(buf))
				break;
			buf[n++] = static_cast<char>(ch);
		}
		return ParseOverlapEnv(std::string_view(buf, n));
	}

	// Resolves whether O1a overlap is enabled for a route given:
	//   overlapMode: 0 = off, 1 = host only, 2 = host + DLSS-G
	//   dlssgEnvOverride: -1 = unset, 0 = XEFG_OVERLAP_DLSSG=0, 1 = XEFG_OVERLAP_DLSSG=1
	// Host route is controlled solely by overlapMode >= 1 (XEFG_OVERLAP=1 stays host-only).
	inline constexpr bool IsOverlapEnabledForRoute(
		int overlapMode, int dlssgEnvOverride, bool isHost, bool optiScalerCaptureListSeen = false) noexcept
	{
		if (isHost)
			return overlapMode >= 1;
		if (optiScalerCaptureListSeen)
			return false;
		if (dlssgEnvOverride >= 0)
			return dlssgEnvOverride != 0;
		return overlapMode >= 2;
	}

	// Returns K (1-based eval index after which gameQ may be released) for a given generated frame count per pair.
	// Returns 0 when early release is disabled (2x / frameCount <= 1).
	// Guarantees at most kMaxOverlappedGenFrames (3) generated frames overlap with the next game frame:
	//   2x (1) -> 0 (0 overlapped)
	//   3x (2) -> 1 (1 overlapped)
	//   4x (3) -> 1 (2 overlapped)
	//   5x (4) -> 1 (3 overlapped)
	//   6x (5) -> 2 (3 overlapped)
	inline constexpr uint32_t ReleaseAfterEval(uint32_t frameCount) noexcept
	{
		if (frameCount <= 1u)
			return 0u;
		if (frameCount <= 1u + kMaxOverlappedGenFrames)
			return 1u;
		return frameCount - kMaxOverlappedGenFrames;
	}

	// XEFG_OVERLAP_RELEASE, only for tests: release after a later eval than the default, and never after the last one, where nothing
	// would be left to overlap. An earlier one than the default isn't possible: that is what keeps it to kMaxOverlappedGenFrames.
	inline constexpr uint32_t ReleaseAfterEval(uint32_t frameCount, uint32_t later) noexcept
	{
		const uint32_t k = ReleaseAfterEval(frameCount);
		return (k == 0u || later <= k) ? k : std::min(later, frameCount - 1u);
	}

	struct ArmDecision
	{
		bool shouldArm = false;
		const char* reason = "pattern";
		uint32_t k = 0u;
	};

	// Evaluates all 7 O1a arm conditions from the O0 learning window summary + raw events:
	//  0. Not crash-latched ("latched")
	//  1. !sameQueue ("same_queue")
	//  2. fenceA != 0 && fenceB != 0 && gameWaitsB ("no_fences")
	//  3. pattern == ABSerial ("pattern")
	//  4. Average >= 2 evals per pair / 3x+ ("2x", or "one_submit" if they are 3x+ in one ExecuteCommandLists)
	//  5. Value match: every gameQ Wait(B, v) matches the immediately preceding gameQ Signal(A, v) ("value_mismatch")
	//  6. B is always GPU-signaled on fgQ (never CPU-signaled or from another queue) ("b_not_on_fgq")
	inline ArmDecision DecideArm(
		const QueueProbePolicy::Summary& summary,
		const QueueProbePolicy::ProbeEvent* events,
		size_t count,
		bool latchedOff = false,
		uint32_t releaseLater = 0u) noexcept
	{
		if (latchedOff)
			return { false, "latched", 0u };
		if (summary.sameQueue)
			return { false, "same_queue", 0u };
		// XeFG as OptiScaler hosts it: the frames are generated on the queue the game renders on, so its next frame waits behind them
		// whatever is signalled. What waits for B there is the queue that presents, and that one must not go early.
		if (summary.FgOnGameQueue())
			return { false, "fg_on_game_queue", 0u };
		if (summary.fenceA == 0u || summary.fenceB == 0u || !summary.gameWaitsB)
			return { false, "no_fences", 0u };
		if (summary.pattern != QueueProbePolicy::Pattern::ABSerial)
			return { false, "pattern", 0u };
		if (summary.frames == 0u || summary.fgEvalExecs < summary.frames * 2u)
		{
			// All of a pair's frames in one submit leaves no place to signal between them. It stays that way, unlike 2x, which ends
			// when the player asks for more frames
			for (size_t i = 0; events && i < count; ++i)
				if (events[i].kind == QueueProbePolicy::EventKind::EvalStart && events[i].evalCount >= 2u)
					return { false, "one_submit", 0u };
			return { false, "2x", 0u };
		}
		if (!events || count == 0u)
			return { false, "value_mismatch", 0u };

		// Condition 6: every gameQ Wait(B, v) must equal the immediately preceding gameQ Signal(A, v).
		bool hasLastSignalA = false;
		uint64_t lastSignalAVal = 0u;
		uint32_t matchedGameWaitsB = 0u;
		for (size_t i = 0; i < count; ++i)
		{
			const auto& e = events[i];
			if (e.kind == QueueProbePolicy::EventKind::Signal &&
				e.queue == summary.gameQ && e.fence == summary.fenceA)
			{
				hasLastSignalA = true;
				lastSignalAVal = e.value;
			}
			else if (e.kind == QueueProbePolicy::EventKind::Wait &&
				e.queue == summary.gameQ && e.fence == summary.fenceB)
			{
				if (!hasLastSignalA || e.value != lastSignalAVal)
					return { false, "value_mismatch", 0u };
				++matchedGameWaitsB;
			}
		}
		if (matchedGameWaitsB == 0u)
			return { false, "value_mismatch", 0u };

		// Condition 7: B must ALWAYS be signaled on fgQ (never CPU-signaled or on another queue).
		uint32_t fgBSignals = 0u;
		for (size_t i = 0; i < count; ++i)
		{
			const auto& e = events[i];
			if (e.fence != summary.fenceB)
				continue;
			if (e.kind == QueueProbePolicy::EventKind::CpuSignal)
				return { false, "b_not_on_fgq", 0u };
			if (e.kind == QueueProbePolicy::EventKind::Signal)
			{
				if (e.queue != summary.fgQ)
					return { false, "b_not_on_fgq", 0u };
				++fgBSignals;
			}
		}
		if (fgBSignals == 0u)
			return { false, "b_not_on_fgq", 0u };

		const uint32_t avgFrameCount = summary.fgEvalExecs / summary.frames;
		const uint32_t k = ReleaseAfterEval(avgFrameCount, releaseLater);
		if (k == 0u)
			return { false, "2x", 0u };

		return { true, "ok", k };
	}

	struct Stats
	{
		uint64_t releasedEarly = 0u;
		uint64_t releasedByB = 0u;
		uint64_t mirrorCpu = 0u;
		uint64_t skippedNoCapture = 0u;
		uint64_t disarms = 0u;
	};

	struct SubmitResult
	{
		bool shouldSignalF = false;
		uint64_t signalValue = 0u;
		bool disarmedNow = false;
		const char* disarmReason = nullptr;
		bool armCrashLatchNow = false;
		bool clearCrashLatchNow = false;
		bool shouldLogStats = false;
	};

	struct MirrorResult
	{
		bool shouldSignalF = false;
		uint64_t signalValue = 0u;
		bool disarmedNow = false;
		const char* disarmReason = nullptr;
	};

	// Pure state machine for O1a fence value tracking, monotonic signal guards, disarming, and lifetime B->F mirroring.
	struct StateMachine
	{
		bool armed = false;
		bool disarmed = false;
		bool mirrorActive = false;

		uint64_t lastSignaledF = 0u;
		bool hasPendingN = false;
		uint64_t pendingN = 0u;
		uint32_t pairFrameCount = 0u;
		bool pairReleasedEarly = false;

		bool crashLatchArmed = false;
		bool crashLatchCleared = false;
		uint64_t cleanEarlyReleases = 0u;
		uint64_t statsEventsSinceFlush = 0u;
		uint32_t releaseLater = 0u; // XEFG_OVERLAP_RELEASE, 0 = the default point

		Stats stats{};

		void ResetAll() noexcept
		{
			*this = StateMachine{};
		}

		void Arm(uint64_t initialFenceValue) noexcept
		{
			armed = true;
			disarmed = false;
			mirrorActive = true;
			lastSignaledF = initialFenceValue;
			hasPendingN = false;
			pendingN = 0u;
			pairFrameCount = 0u;
			pairReleasedEarly = false;
		}

		bool ShouldRewriteGameWaitB() const noexcept
		{
			return armed;
		}

		// History reset (camera cut, long pause, subrect change): the queue pattern is unchanged, so only the
		// current pair loses its early release; F is still released by the B mirror. Stays armed.
		bool SkipPair() noexcept
		{
			if (!armed)
				return false;
			hasPendingN = false;
			pairFrameCount = 0u;
			pairReleasedEarly = false;
			return true;
		}

		bool Disarm(const char* /*reason*/) noexcept
		{
			if (!armed)
				return false;
			armed = false;
			disarmed = true;
			// Mirror stays active for the entire fence lifetime so any Wait(F, v) already queued is guaranteed to complete.
			hasPendingN = false;
			pairFrameCount = 0u;
			pairReleasedEarly = false;
			++stats.disarms;
			return true;
		}

		// Called when fgQ executes Wait(A, value).
		void OnFgWaitA(uint64_t value) noexcept
		{
			if (!armed)
				return;
			hasPendingN = true;
			pendingN = value;
			pairFrameCount = 0u;
			pairReleasedEarly = false;
		}

		// Called on fgQ ExecuteCommandLists right after orig() returns when an FG eval list matched.
		// bCompletedValue is B->GetCompletedValue() sampled before deciding to signal F.
		SubmitResult OnEvalSubmit(
			uint32_t evalIndex,
			uint32_t frameCount,
			bool inputsCaptured,
			uint64_t bCompletedValue) noexcept
		{
			SubmitResult res{};
			if (!armed || !hasPendingN)
				return res;

			if (pairFrameCount != 0u && pairFrameCount != frameCount)
			{
				res.disarmedNow = Disarm("factor_change");
				res.disarmReason = "factor_change";
				return res;
			}
			pairFrameCount = frameCount;

			const uint32_t k = ReleaseAfterEval(frameCount, releaseLater);
			if (k == 0u || evalIndex != k || pairReleasedEarly)
				return res;

			if (!inputsCaptured)
			{
				++stats.skippedNoCapture;
				return res;
			}

			// Guard against late GPU Signal(F, N) pulling F backwards below either lastSignaledF or B->GetCompletedValue().
			const uint64_t floorVal = (bCompletedValue > lastSignaledF) ? bCompletedValue : lastSignaledF;
			if (pendingN <= floorVal)
				return res;

			lastSignaledF = pendingN;
			pairReleasedEarly = true;
			++stats.releasedEarly;
			++cleanEarlyReleases;
			++statsEventsSinceFlush;

			if (!crashLatchArmed && !crashLatchCleared)
			{
				crashLatchArmed = true;
				res.armCrashLatchNow = true;
			}
			else if (crashLatchArmed && !crashLatchCleared && cleanEarlyReleases >= kCrashLatchClearFrames)
			{
				crashLatchArmed = false;
				crashLatchCleared = true;
				res.clearCrashLatchNow = true;
			}

			if (statsEventsSinceFlush >= kStatsLogIntervalFrames)
			{
				statsEventsSinceFlush = 0u;
				res.shouldLogStats = true;
			}

			res.shouldSignalF = true;
			res.signalValue = pendingN;
			return res;
		}

		// Called when any Signal(B, bValue) or CpuSignal(B, bValue) is observed.
		// Runs even after disarm so queued Wait(F, v) calls always complete.
		MirrorResult OnBSignalObserved(
			uint64_t queuePtr,
			uint64_t expectedFgQ,
			bool isCpuSignal,
			uint64_t bValue) noexcept
		{
			MirrorResult res{};
			if (!mirrorActive)
				return res;

			if (armed)
			{
				if (isCpuSignal || queuePtr != expectedFgQ)
				{
					res.disarmedNow = Disarm("b_not_on_fgq");
					res.disarmReason = "b_not_on_fgq";
				}
				else if (hasPendingN && bValue != pendingN)
				{
					res.disarmedNow = Disarm("pending_mismatch");
					res.disarmReason = "pending_mismatch";
				}
				else if (hasPendingN && bValue == pendingN)
				{
					if (!pairReleasedEarly)
						++stats.releasedByB;
					hasPendingN = false;
					pairFrameCount = 0u;
					pairReleasedEarly = false;
				}
			}

			if (bValue > lastSignaledF)
			{
				lastSignaledF = bValue;
				res.shouldSignalF = true;
				res.signalValue = bValue;
			}
			return res;
		}

		// Called by the dedicated B->SetEventOnCompletion CPU mirror thread.
		// Runs even after disarm; never decreases F.
		MirrorResult OnMirrorCpuComplete(uint64_t bCompletedValue) noexcept
		{
			MirrorResult res{};
			if (!mirrorActive || bCompletedValue == UINT64_MAX)
				return res;
			if (bCompletedValue > lastSignaledF)
			{
				lastSignaledF = bCompletedValue;
				++stats.mirrorCpu;
				res.shouldSignalF = true;
				res.signalValue = bCompletedValue;
			}
			return res;
		}
	};

	inline std::string FormatOffJson(const char* reason, bool isHost = true)
	{
		const char* r = (reason && reason[0] != '\0') ? reason : "unknown";
		char buf[192]{};
		const int n = std::snprintf(buf, sizeof(buf),
			"overlap {\"state\":\"off\",\"host\":%s,\"reason\":\"%s\"}",
			isHost ? "true" : "false", r);
		return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string();
	}

	inline std::string FormatArmedJson(
		uint64_t gameQ, uint64_t fgQ, uint64_t fenceA, uint64_t fenceB, uint32_t k, bool isHost = true)
	{
		char buf[288]{};
		const int n = std::snprintf(buf, sizeof(buf),
			"overlap {\"state\":\"armed\",\"host\":%s,\"gameQ\":\"0x%" PRIx64 "\",\"fgQ\":\"0x%" PRIx64
			"\",\"fenceA\":\"0x%" PRIx64 "\",\"fenceB\":\"0x%" PRIx64 "\",\"k\":%u}",
			isHost ? "true" : "false", gameQ, fgQ, fenceA, fenceB, k);
		return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string();
	}

	inline std::string FormatDisarmJson(const char* reason, bool isHost = true)
	{
		const char* r = (reason && reason[0] != '\0') ? reason : "unknown";
		char buf[192]{};
		const int n = std::snprintf(buf, sizeof(buf),
			"overlap {\"state\":\"disarmed\",\"host\":%s,\"reason\":\"%s\"}",
			isHost ? "true" : "false", r);
		return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string();
	}

	inline std::string FormatStatsJson(const Stats& s, bool isHost = true)
	{
		char buf[288]{};
		const int n = std::snprintf(buf, sizeof(buf),
			"overlap_stats {\"host\":%s,\"released_early\":%" PRIu64 ",\"released_by_b\":%" PRIu64
			",\"mirror_cpu\":%" PRIu64 ",\"skipped_no_capture\":%" PRIu64 ",\"disarms\":%" PRIu64 "}",
			isHost ? "true" : "false", s.releasedEarly, s.releasedByB, s.mirrorCpu, s.skippedNoCapture, s.disarms);
		return (n > 0) ? std::string(buf, static_cast<size_t>(n)) : std::string();
	}
} // namespace OverlapPolicy
