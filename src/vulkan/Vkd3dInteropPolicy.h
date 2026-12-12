#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform policy for vkd3d-proton D3D12-to-Vulkan interop (v17r68a).
// Zero Win32/Vulkan dependencies so every enablement condition (including the RADV
// cooperative-matrix feature override), env disable switch, and frame-pair boundary
// side-switch decision is directly unit-testable under ASan/UBSan.

#include <cstdint>
#include <string>
#include <string_view>

namespace Vkd3dInteropPolicy
{

// Matches Plugin::Path integer values: 0=XmxPort, 1=Cuda, 2=Fallback, 3=XmxNative, 4=Wmma, 5=Dp4aPerformance.
inline constexpr int32_t kPathXmxPort = 0;
inline constexpr int32_t kPathCuda = 1;
inline constexpr int32_t kPathFallback = 2;
inline constexpr int32_t kPathXmxNative = 3;
inline constexpr int32_t kPathWmma = 4;
inline constexpr int32_t kPathDp4aPerformance = 5;

inline constexpr int32_t kMfgModel = 16;
inline constexpr int32_t kDp4aModel = 18;

inline bool IsDisabledEnvValueAscii(std::string_view raw) noexcept
{
	size_t b = 0u;
	size_t e = raw.size();
	while (b < e && (raw[b] == ' ' || raw[b] == '\t' || raw[b] == '\r' || raw[b] == '\n'))
		++b;
	while (e > b && (raw[e - 1u] == ' ' || raw[e - 1u] == '\t' || raw[e - 1u] == '\r' || raw[e - 1u] == '\n'))
		--e;
	const std::string_view sv = raw.substr(b, e - b);
	return sv == "0" || sv == "off" || sv == "OFF" || sv == "Off" ||
		sv == "false" || sv == "FALSE" || sv == "False" || sv == "no" || sv == "NO";
}

inline bool IsDisabledEnvValue(std::wstring_view raw) noexcept
{
	size_t b = 0u;
	size_t e = raw.size();
	while (b < e && (raw[b] == L' ' || raw[b] == L'\t' || raw[b] == L'\r' || raw[b] == L'\n'))
		++b;
	while (e > b && (raw[e - 1u] == L' ' || raw[e - 1u] == L'\t' || raw[e - 1u] == L'\r' || raw[e - 1u] == L'\n'))
		--e;
	const std::wstring_view sv = raw.substr(b, e - b);
	return sv == L"0" || sv == L"off" || sv == L"OFF" || sv == L"Off" ||
		sv == L"false" || sv == L"FALSE" || sv == L"False" || sv == L"no" || sv == L"NO";
}

inline constexpr bool ResolveEnvDisabled(bool xefgEnvDisabled, bool upstreamEnvDisabled) noexcept
{
	return xefgEnvDisabled || upstreamEnvDisabled;
}

enum class EnableReason : uint8_t
{
	Ok = 0,
	OkRadvOverride = 1,
	EnvDisabled = 2,
	NoInteropInterface = 3,
	NoVulkanEntryPoint = 4,
	NoVulkanHandles = 5,
	NonWmmaPath = 6,
	NonModel16 = 7,
	NoCoopMatHardware = 8,
	NoCoopMatDeviceFeatures = 9,
};

inline constexpr const char* EnableReasonName(EnableReason r) noexcept
{
	switch (r)
	{
	case EnableReason::Ok:                      return "enabled";
	case EnableReason::OkRadvOverride:          return "radv_feature_override";
	case EnableReason::EnvDisabled:             return "env_disabled";
	case EnableReason::NoInteropInterface:      return "no_interop_interface";
	case EnableReason::NoVulkanEntryPoint:      return "no_vulkan_entry_point";
	case EnableReason::NoVulkanHandles:         return "no_vulkan_handles";
	case EnableReason::NonWmmaPath:             return "non_wmma_path";
	case EnableReason::NonModel16:              return "non_model16";
	case EnableReason::NoCoopMatHardware:       return "no_coopmat_hardware";
	case EnableReason::NoCoopMatDeviceFeatures: return "no_coopmat_device_features";
	default:                                    return "unknown";
	}
}

struct EnableInput
{
	bool hasInteropInterface = false;
	bool hasVulkanEntryPoint = false;
	bool hasVulkanHandles = false;
	bool envDisabled = false;
	bool coopMatrixFeature = false;
	bool coopMatrixCoordsFeature = false;
	bool subgroupSizeControl = false;
	bool computeFullSubgroups = false;
	bool isMesaRadv = false;
	bool hardwareCoopMatSupported = false;
	int32_t effectivePath = kPathWmma;
	int32_t model = kMfgModel;
};

struct EnableDecision
{
	bool enabled = false;
	bool radvOverride = false;
	EnableReason reason = EnableReason::NoInteropInterface;
};

// Gate for running Model 16 WMMA/coopmat through vkd3d-proton's own VkDevice via xvk:
// - Strictly limited to Model 16 + WMMA path (DP4A Performance and Fallback always stay on D3D12).
// - Requires ID3D12DXVKInteropDevice1, Vulkan entry point, Vulkan handles, and hardware INT8 coopmat.
// - On Mesa RADV, coopmat executes even when vkd3d-proton did not enable the device feature bits
//   (adapted from upstream dlssg-to-xefg Exports.cpp:210-229). Non-RADV drivers require the device
//   feature bits to be enabled, otherwise fall back to the legacy D3D12VulkanWmma bridge.
inline constexpr EnableDecision EvaluateEnable(const EnableInput& in) noexcept
{
	if (in.envDisabled)
		return { false, false, EnableReason::EnvDisabled };
	if (!in.hasInteropInterface)
		return { false, false, EnableReason::NoInteropInterface };
	if (!in.hasVulkanEntryPoint)
		return { false, false, EnableReason::NoVulkanEntryPoint };
	if (!in.hasVulkanHandles)
		return { false, false, EnableReason::NoVulkanHandles };
	if (in.effectivePath != kPathWmma)
		return { false, false, EnableReason::NonWmmaPath };
	if (in.model != kMfgModel)
		return { false, false, EnableReason::NonModel16 };
	if (!in.hardwareCoopMatSupported)
		return { false, false, EnableReason::NoCoopMatHardware };

	const bool deviceFeaturesOk = in.coopMatrixFeature && in.subgroupSizeControl && in.computeFullSubgroups;
	if (deviceFeaturesOk)
		return { true, false, EnableReason::Ok };
	if (in.isMesaRadv)
		return { true, true, EnableReason::OkRadvOverride };
	return { false, false, EnableReason::NoCoopMatDeviceFeatures };
}

// Frame-pair boundary switching between D3D12 and vkd3d Vulkan (adapted from upstream Exports.cpp:368-374).
// Only switches when multiFrameIndex <= 1 (first frame of a new pair) so mid-batch state is never torn.
struct SideSwitchInput
{
	bool currentlyOnVulkan = false;
	bool wantVulkan = false;
	uint32_t multiFrameIndex = 1u;
};

struct SideSwitchDecision
{
	bool shouldSwitch = false;
	bool targetOnVulkan = false;
	const char* movedLabel = "";
};

inline constexpr SideSwitchDecision EvaluateSideSwitch(const SideSwitchInput& in) noexcept
{
	if (in.wantVulkan == in.currentlyOnVulkan)
		return { false, in.currentlyOnVulkan, "" };
	if (in.multiFrameIndex > 1u)
		return { false, in.currentlyOnVulkan, "" };
	return { true, in.wantVulkan, in.wantVulkan ? "vulkan" : "d3d12" };
}

inline std::string FormatMovedLog(bool toVulkan)
{
	return toVulkan ? "\"moved\":\"vulkan\"" : "\"moved\":\"d3d12\"";
}

inline std::string FormatGateLog(EnableReason reason, bool matrices, bool coords, bool subgroups, bool isRadv)
{
	std::string out;
	out.reserve(128u);
	out += "\"interop\":\"";
	out += EnableReasonName(reason);
	out += "\",\"matrices\":";
	out += matrices ? "true" : "false";
	out += ",\"coords\":";
	out += coords ? "true" : "false";
	out += ",\"subgroups\":";
	out += subgroups ? "true" : "false";
	out += ",\"radv\":";
	out += isRadv ? "true" : "false";
	return out;
}

} // namespace Vkd3dInteropPolicy
