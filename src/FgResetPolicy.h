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
		return out;
	}

	// Coalesces consecutive reset frames with the exact same reason set into one log line,
	// emitting a new log line only when starting a new reset streak or when the active reason set changes.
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
			if (pairValid)
			{
				inResetStreak = false;
				lastReasonMask = 0u;
				return false;
			}
			if (reasonMask == 0u)
				return false;
			if (!inResetStreak || reasonMask != lastReasonMask)
			{
				inResetStreak = true;
				lastReasonMask = reasonMask;
				return true;
			}
			return false;
		}
	};
} // namespace FgResetPolicy
