#pragma once

#include <cstdint>

namespace Pacing
{
enum class PacingRoute : uint8_t
{
	NvngxDx12 = 0,
	XeFgHostDx12 = 1,
	Vulkan = 2,
};

enum class GpuArch : uint8_t
{
	Unknown = 0,
	Rdna2 = 1,
	Rdna3 = 2,
	Rdna4 = 3,
	Nvidia = 4,
	Intel = 5,
};

enum class PacingMode : uint8_t
{
	Streamline = 0,
	XefgNative = 1,
	FlipQueue = 2,
	FlipQueueNvMetered = 3,
	AmdFlipMeter2x = 4,
	VkPresentMetering = 5,
	CpuPacer = 6,
};

enum class PacingUserMode : uint8_t
{
	Auto = 0,
	FlipQueue = 1,
	Xefg = 2,
};

struct DriverCaps
{
	bool nvFlipMetering = false;
	bool amdFlipMeter = false;
	bool vkPresentMetering = false;
};

struct UserSettings
{
	PacingUserMode mode = PacingUserMode::Auto;
	bool disableNvFlipMetering = false;
	bool disableVkPresentMetering = false;
	uint32_t xefgNativeLatency = 0u;
};

inline constexpr uint32_t kVendorNvidia = 0x10DEu;
inline constexpr uint32_t kVendorAmd = 0x1002u;
inline constexpr uint32_t kVendorIntel = 0x8086u;

inline constexpr const char* PacingModeName(PacingMode mode) noexcept
{
	switch (mode)
	{
	case PacingMode::Streamline: return "streamline";
	case PacingMode::XefgNative: return "xefg_native";
	case PacingMode::FlipQueue: return "flip_queue";
	case PacingMode::FlipQueueNvMetered: return "flip_queue_nv_metered";
	case PacingMode::AmdFlipMeter2x: return "amd_flip_meter_2x";
	case PacingMode::VkPresentMetering: return "vk_present_metering";
	case PacingMode::CpuPacer: return "cpu_pacer";
	default: return "unknown";
	}
}

inline constexpr bool UsesFlipQueue(PacingMode mode) noexcept
{
	return mode == PacingMode::FlipQueue || mode == PacingMode::FlipQueueNvMetered;
}

inline constexpr bool AllowXeFGNativeLatency(PacingMode mode, uint32_t requestedNativeLatency) noexcept
{
	return requestedNativeLatency > 0u && !UsesFlipQueue(mode);
}

inline constexpr PacingMode SelectPacingMode(
	PacingRoute route,
	uint32_t vendor,
	GpuArch gpuArch,
	uint32_t fgFactor,
	bool vsync,
	const DriverCaps& driverCaps,
	const UserSettings& userSettings) noexcept
{
	// VSync on: never run custom pacing; defer to Streamline (nvngx DX12) or XeFG native.
	if (vsync)
		return (route == PacingRoute::NvngxDx12) ? PacingMode::Streamline : PacingMode::XefgNative;

	if (userSettings.mode == PacingUserMode::Xefg)
		return (route == PacingRoute::NvngxDx12) ? PacingMode::Streamline : PacingMode::XefgNative;

	if (route == PacingRoute::Vulkan)
	{
		if (vendor == kVendorNvidia && driverCaps.vkPresentMetering && !userSettings.disableVkPresentMetering)
			return PacingMode::VkPresentMetering;
		return PacingMode::CpuPacer;
	}

	if (route == PacingRoute::XeFgHostDx12)
	{
		if (vendor == kVendorNvidia && driverCaps.nvFlipMetering && !userSettings.disableNvFlipMetering)
			return PacingMode::FlipQueueNvMetered;
		// Host path on AMD never calls IAmdExtFlipMeter directly; it uses FlipQueue.
		return PacingMode::FlipQueue;
	}

	// NvngxDx12 route
	if (vendor == kVendorAmd && gpuArch == GpuArch::Rdna4)
	{
		if (fgFactor <= 2u && driverCaps.amdFlipMeter)
			return PacingMode::AmdFlipMeter2x;
		if (fgFactor >= 3u)
			return PacingMode::FlipQueue;
	}

	if (userSettings.mode == PacingUserMode::FlipQueue)
	{
		if (vendor == kVendorNvidia && driverCaps.nvFlipMetering && !userSettings.disableNvFlipMetering)
			return PacingMode::FlipQueueNvMetered;
		return PacingMode::FlipQueue;
	}

	return PacingMode::Streamline;
}
} // namespace Pacing
