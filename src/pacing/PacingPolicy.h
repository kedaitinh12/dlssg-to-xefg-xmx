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
	HostPresentWait = 7,
};

enum class PacingUserMode : uint8_t
{
	Auto = 0,
	FlipQueue = 1,
	Xefg = 2,
	HostPresentWait = 3,
};

enum class FlipMeteringUserMode : uint8_t
{
	Auto = 0,
	On = 1,
	Off = 2,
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
	FlipMeteringUserMode flipMetering = FlipMeteringUserMode::Auto;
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
	case PacingMode::HostPresentWait: return "host_present_wait";
	default: return "unknown";
	}
}

inline constexpr bool UsesFlipQueue(PacingMode mode) noexcept
{
	return mode == PacingMode::FlipQueue || mode == PacingMode::FlipQueueNvMetered;
}

inline constexpr bool UsesHostPresentWait(PacingMode mode) noexcept
{
	return mode == PacingMode::HostPresentWait;
}

inline constexpr bool AllowXeFGNativeLatency(PacingMode mode, uint32_t requestedNativeLatency) noexcept
{
	return requestedNativeLatency > 0u && !UsesFlipQueue(mode);
}

inline constexpr bool ShouldUseNvFlipMetering(
	PacingMode mode,
	uint32_t vendor,
	bool vsync,
	const DriverCaps& driverCaps,
	const UserSettings& userSettings) noexcept
{
	if (vsync || vendor != kVendorNvidia || !driverCaps.nvFlipMetering)
		return false;
	if (userSettings.disableNvFlipMetering || userSettings.flipMetering == FlipMeteringUserMode::Off)
		return false;
	return mode == PacingMode::HostPresentWait || mode == PacingMode::FlipQueueNvMetered;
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
	(void)gpuArch;

	// NvngxDx12 always defers to Streamline; custom host pacing only runs on the DX12 host path.
	if (route == PacingRoute::NvngxDx12)
		return PacingMode::Streamline;

	// Vulkan has no XeFG native pacer; VSync or Xefg mode falls back to CpuPacer.
	if (route == PacingRoute::Vulkan)
	{
		if (!vsync && userSettings.mode != PacingUserMode::Xefg &&
			vendor == kVendorNvidia && driverCaps.vkPresentMetering && !userSettings.disableVkPresentMetering)
			return PacingMode::VkPresentMetering;
		return PacingMode::CpuPacer;
	}

	// XeFgHostDx12
	if (vsync || userSettings.mode == PacingUserMode::Xefg)
		return PacingMode::XefgNative;

	// At 2x (fgFactor <= 2), let XeFG pace natively unless FlipQueue is explicitly forced.
	if (fgFactor <= 2u && userSettings.mode != PacingUserMode::FlipQueue)
		return PacingMode::XefgNative;

	// Intel on DX12 host uses Intel's native XeFG pacing unless explicitly overridden.
	if (vendor == kVendorIntel && userSettings.mode == PacingUserMode::Auto)
		return PacingMode::XefgNative;

	if (userSettings.mode == PacingUserMode::FlipQueue)
	{
		if (vendor == kVendorNvidia && driverCaps.nvFlipMetering &&
			!userSettings.disableNvFlipMetering && userSettings.flipMetering != FlipMeteringUserMode::Off)
			return PacingMode::FlipQueueNvMetered;
		return PacingMode::FlipQueue;
	}

	// Default on DX12 host for NVIDIA and AMD (3x+): HostPresentWait.
	return PacingMode::HostPresentWait;
}
} // namespace Pacing
