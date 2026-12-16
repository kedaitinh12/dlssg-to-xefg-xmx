#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure Hardware-Accelerated GPU Scheduling (HAGS) state resolution policy (v17r103).
// Resolution table ported from larp-more-better crates/larp-gpu/src/hags.rs (GPL-3.0-or-later),
// extended with Unknown when all host/OS probes fail (e.g. Wine / vkd3d).

#include <cstdint>
#include <optional>

namespace HagsPolicy
{
	inline constexpr uint32_t kHwSchSupportedBit = 1u << 0;
	inline constexpr uint32_t kHwSchEnabledBit   = 1u << 1;
	inline constexpr uint32_t kModeOff           = 1u;
	inline constexpr uint32_t kModeOn            = 2u;
	inline constexpr uint32_t kFirstWin11Build   = 22000u;

	enum class State : uint8_t
	{
		Running = 0,
		AwaitingRestart,
		Off,
		SetOn,
		Win11Default,
		Unknown,
	};

	inline constexpr const char* StateName(State s) noexcept
	{
		switch (s)
		{
		case State::Running:         return "running";
		case State::AwaitingRestart: return "awaiting_restart";
		case State::Off:             return "off";
		case State::SetOn:           return "set_on";
		case State::Win11Default:    return "win11_default";
		case State::Unknown:         return "unknown";
		}
		return "unknown";
	}

	inline constexpr bool SupportedInCaps(uint32_t wddm27CapsValue) noexcept
	{
		return (wddm27CapsValue & kHwSchSupportedBit) != 0u;
	}

	inline constexpr bool EnabledInCaps(uint32_t wddm27CapsValue) noexcept
	{
		return (wddm27CapsValue & kHwSchEnabledBit) != 0u;
	}

	// Resolves effective HAGS state from:
	//   running: D3DKMTQueryAdapterInfo(KMTQAITYPE_WDDM_2_7_CAPS) bit 1 (nullopt if query failed)
	//   mode:    HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\HwSchMode (nullopt if absent)
	//   build:   Windows build number from RtlGetVersion (0 if unavailable)
	inline constexpr State Resolve(
		std::optional<bool> running,
		std::optional<uint32_t> mode,
		uint32_t build) noexcept
	{
		if (running.has_value())
		{
			if (*running)
				return State::Running;
			if (mode.has_value() && *mode == kModeOn)
				return State::AwaitingRestart;
			return State::Off;
		}
		if (mode.has_value())
		{
			if (*mode == kModeOn)
				return State::SetOn;
			if (*mode == 0u || *mode == kModeOff)
				return State::Off;
		}
		if (build == 0u)
			return State::Unknown;
		if (build >= kFirstWin11Build)
			return State::Win11Default;
		return State::Off;
	}
} // namespace HagsPolicy
