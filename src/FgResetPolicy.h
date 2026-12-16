#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure diagnostic policy for fg_reset reason bitmask formatting and consecutive-frame coalescing (v17r62).

#include <cstdint>
#include <string>

namespace FgResetPolicy
{
	inline constexpr uint32_t kGameReset       = 1u << 0;
	inline constexpr uint32_t kLongPause       = 1u << 1;
	inline constexpr uint32_t kSubrect         = 1u << 2;
	inline constexpr uint32_t kCameraCut       = 1u << 3;
	inline constexpr uint32_t kGhostBuster     = 1u << 4;
	inline constexpr uint32_t kUiCooldown      = 1u << 5;
	inline constexpr uint32_t kHudlessMismatch = 1u << 6;
	inline constexpr uint32_t kInterpResume    = 1u << 7;

	inline std::string FormatReasons(uint32_t mask)
	{
		std::string out;
		const auto append = [&](uint32_t bit, const char* name) {
			if ((mask & bit) != 0u)
			{
				if (!out.empty())
					out.push_back(',');
				out.append(name);
			}
		};
		append(kGameReset, "game_reset");
		append(kLongPause, "long_pause");
		append(kSubrect, "subrect");
		append(kCameraCut, "camera_cut");
		append(kGhostBuster, "ghostbuster");
		append(kUiCooldown, "ui_cooldown");
		append(kHudlessMismatch, "hudless_mismatch");
		append(kInterpResume, "interp_resume");
		return out;
	}

	inline constexpr uint32_t kGameResetStormThreshold = 30u;

	// Detects games that hold DLSSG.Reset=1 continuously (> kGameResetStormThreshold real frames).
	// Once latched for the current storm, ignores DLSSG.Reset while letting internal safety detectors
	// (camera_cut, ghostbuster, long_pause, subrect, ui_cooldown, hudless_mismatch) continue running.
	struct GameResetStormResult
	{
		bool effectiveGameReset = false;
		bool stormActive = false;
		bool justEnteredStorm = false;
		uint32_t consecutiveFrames = 0u;
	};

	struct GameResetStormDetector
	{
		uint32_t consecutiveResetFrames = 0u;
		bool stormActive = false;
		bool stormLogged = false;

		GameResetStormResult Observe(bool rawGameReset, bool userIgnoreGameReset) noexcept
		{
			GameResetStormResult r{};
			if (userIgnoreGameReset || !rawGameReset)
			{
				consecutiveResetFrames = 0u;
				stormActive = false;
				return r;
			}
			if (consecutiveResetFrames < 0xFFFFFFFFu)
				++consecutiveResetFrames;
			r.consecutiveFrames = consecutiveResetFrames;
			if (consecutiveResetFrames > kGameResetStormThreshold)
			{
				r.effectiveGameReset = false;
				r.stormActive = true;
				stormActive = true;
				if (!stormLogged)
				{
					stormLogged = true;
					r.justEnteredStorm = true;
				}
				return r;
			}
			r.effectiveGameReset = true;
			return r;
		}

		void Reset() noexcept
		{
			consecutiveResetFrames = 0u;
			stormActive = false;
			stormLogged = false;
		}
	};

	// Coalesces consecutive reset frames with the exact same reason set into one log line,
	// emitting a new log line only when starting a new reset streak or when the active reason set changes.
	// v17r64: Also logs non-zero reasonMask even when pairValid stayed true (continuous non-dropping resets).
	struct Tracker
	{
		bool inResetStreak = false;
		uint32_t lastReasonMask = 0u;

		void Reset() noexcept
		{
			inResetStreak = false;
			lastReasonMask = 0u;
		}

		bool Observe(bool pairValid, uint32_t reasonMask) noexcept
		{
			if (reasonMask == 0u)
			{
				if (pairValid)
				{
					inResetStreak = false;
					lastReasonMask = 0u;
				}
				return false;
			}
			if (!inResetStreak || reasonMask != lastReasonMask)
			{
				inResetStreak = true;
				lastReasonMask = reasonMask;
				return true;
			}
			return false;
		}
	};

	// Pure state machine for D3D12 EnableInterp=0 -> 1 resume reset semantics (v17r103).
	// Mirrors FrameGenerator.cpp: disabling interpolation invalidates buffered frames and arms
	// resumeReset; the first captured frame after re-enabling sets resetHistory=1, keeps pairValid=0,
	// and clears resumeReset; the second captured frame pairs cleanly with prev.resetHistory=1.
	struct InterpResumeStepResult
	{
		bool pairValid = false;
		bool resetHistory = false;
		uint32_t resetMask = 0u;
		bool prevResetHistory = false;
	};

	struct InterpResumeSimulator
	{
		bool frameValid[2]{ false, false };
		bool frameResetHistory[2]{ false, false };
		uint32_t current = 0u;
		bool resumeReset = false;
		uint64_t shareFlowsGeneration = 1u;

		void OnInterpDisabled() noexcept
		{
			frameValid[0] = false;
			frameValid[1] = false;
			resumeReset = true;
			++shareFlowsGeneration;
		}

		InterpResumeStepResult OnCapturedFrame(bool captured, bool gameReset = false) noexcept
		{
			current ^= 1u;
			const uint32_t prevIdx = current ^ 1u;
			const bool prevValid = frameValid[prevIdx];
			const bool prevReset = frameResetHistory[prevIdx];

			bool reset = gameReset;
			uint32_t resetMask = gameReset ? kGameReset : 0u;
			if (resumeReset)
			{
				reset = true;
				resetMask |= kInterpResume;
				if (captured)
					resumeReset = false;
			}

			frameResetHistory[current] = reset;
			frameValid[current] = captured;

			InterpResumeStepResult out{};
			out.resetHistory = reset;
			out.resetMask = resetMask;
			out.pairValid = captured && prevValid && !reset;
			out.prevResetHistory = prevReset;
			return out;
		}
	};
} // namespace FgResetPolicy
