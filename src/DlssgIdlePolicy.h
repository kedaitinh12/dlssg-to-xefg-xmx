#pragma once

#include <cstdint>
#include <cstdio>
#include <iterator>
#include <string>

namespace dlssg_idle
{
	inline constexpr uint64_t kCheckpointsS[] = { 60u, 180u };

	struct State
	{
		uint64_t initMs = 0u;
		bool initSeen = false;
		bool featureCreated = false;
		bool hostActive = false;
		uint8_t loggedMask = 0u;
		bool exitLogged = false;
	};

	// Returns the next due checkpoint (seconds) that has not yet been logged, or 0 if none.
	inline uint64_t DueCheckpoint(const State& s, uint64_t nowMs) noexcept
	{
		if (!s.initSeen || s.featureCreated || s.hostActive || nowMs < s.initMs)
			return 0u;
		const uint64_t elapsedS = (nowMs - s.initMs) / 1000u;
		for (size_t i = 0; i < std::size(kCheckpointsS); ++i)
		{
			const uint8_t bit = static_cast<uint8_t>(1u << i);
			if ((s.loggedMask & bit) == 0u && elapsedS >= kCheckpointsS[i])
				return kCheckpointsS[i];
		}
		return 0u;
	}

	inline void MarkCheckpointLogged(State& s, uint64_t checkpointS) noexcept
	{
		for (size_t i = 0; i < std::size(kCheckpointsS); ++i)
		{
			if (kCheckpointsS[i] == checkpointS)
			{
				s.loggedMask = static_cast<uint8_t>(s.loggedMask | static_cast<uint8_t>(1u << i));
				return;
			}
		}
	}

	inline uint64_t ClaimDueCheckpoint(State& s, uint64_t nowMs) noexcept
	{
		const uint64_t cp = DueCheckpoint(s, nowMs);
		if (cp != 0u)
			MarkCheckpointLogged(s, cp);
		return cp;
	}

	inline bool AllCheckpointsLogged(const State& s) noexcept
	{
		const uint8_t fullMask = static_cast<uint8_t>((1u << std::size(kCheckpointsS)) - 1u);
		return (s.loggedMask & fullMask) == fullMask;
	}

	inline uint64_t ElapsedSeconds(const State& s, uint64_t nowMs) noexcept
	{
		if (!s.initSeen || nowMs < s.initMs)
			return 0u;
		return (nowMs - s.initMs) / 1000u;
	}

	inline bool ShouldLogAtExit(const State& s) noexcept
	{
		return s.initSeen && !s.featureCreated && !s.hostActive && !s.exitLogged;
	}

	inline std::string FormatJson(uint64_t sinceInitS, const char* at)
	{
		const char* atVal = (at && *at) ? at : "timer";
		char buf[384]{};
		std::snprintf(buf, sizeof(buf),
			"{\"since_init_s\":%llu,\"at\":\"%s\",\"feature_created\":false,"
			"\"hint\":\"no DLSS-G feature created yet; if FG is on in game, "
			"Streamline never called the mod (check the NVIDIA DLSS override / SL_DLSS_OVERRIDE and sl.dlss_g hooks)\"}",
			static_cast<unsigned long long>(sinceInitS),
			atVal);
		return std::string(buf);
	}
} // namespace dlssg_idle
