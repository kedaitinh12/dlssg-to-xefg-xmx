#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform policy for vkd3d-proton D3D12-to-Vulkan interop (v17r68a/v17r68b).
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

inline std::string FormatGateLog(EnableReason reason, bool matrices, bool coords, bool subgroups, bool isRadv, bool descriptorHeap)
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
	out += ",\"descriptor_heap\":";
	out += descriptorHeap ? "true" : "false";
	return out;
}

// vkd3d-proton 3.2 binds the game's descriptor heaps by VK_EXT_descriptor_heap where the driver has it (VKD3D_CONFIG=no_descriptor_heap: not).
// names as ID3D12DXVKInteropDevice::GetDeviceExtensions gives them
inline bool UsesDescriptorHeap(const char* const* names, uint32_t count) noexcept
{
	for (uint32_t i = 0u; names && i < count; ++i)
	{
		if (names[i] && std::string_view(names[i]) == "VK_EXT_descriptor_heap")
			return true;
	}
	return false;
}

// What is recorded into the Vulkan command buffer behind one of vkd3d-proton's command lists, from Begin to End.
//
// Our push descriptors and push constants there undo the binding of the heaps of VK_EXT_descriptor_heap, by that extension's rules.
// BeginVkCommandBufferInterop makes vkd3d bind the pipeline and the root parameters again, but not the heaps (3.2, command.c:
// d3d12_command_list_invalidate_all_state), and when the game sets the same heaps as before, vkd3d takes them for bound and does nothing. What the
// game draws next would read descriptors from anywhere. So a heap of our own is set at the end: the game's are other ones then, and vkd3d binds them.
// As with any use of a command list by NGX, the game has to set its heaps again before it goes on.
template <class Interop, class List, class CommandBufferHandle, class Heap>
class CommandBufferScope
{
public:
	CommandBufferScope(Interop* interop, List* list) noexcept : m_interop(interop), m_list(list)
	{
		if (!m_interop || !m_list)
			return;
		CommandBufferHandle commandBuffer{};
		if (m_interop->BeginVkCommandBufferInterop(m_list, &commandBuffer) >= 0 && commandBuffer)
		{
			m_commandBuffer = commandBuffer;
			m_active = true;
		}
	}
	~CommandBufferScope() noexcept { End(); }

	CommandBufferScope(const CommandBufferScope&) = delete;
	CommandBufferScope& operator=(const CommandBufferScope&) = delete;

	// The heap that End sets. None where vkd3d doesn't use that extension
	void SetHeapAtEnd(Heap* heap) noexcept { m_heap = heap; }

	bool Active() const noexcept { return m_active; }
	CommandBufferHandle CommandBuffer() const noexcept { return m_commandBuffer; }

	void End() noexcept
	{
		if (m_active)
		{
			m_interop->EndVkCommandBufferInterop(m_list);
			if (m_heap)
				m_list->SetDescriptorHeaps(1u, &m_heap);
		}
		m_active = false;
		m_commandBuffer = {};
	}

private:
	Interop* m_interop = nullptr;
	List* m_list = nullptr;
	Heap* m_heap = nullptr;
	CommandBufferHandle m_commandBuffer{};
	bool m_active = false;
};

// Runtime fallback policy for vkd3d-proton D3D12-to-Vulkan interop (v17r68b).
// Falls back immediately on BeginVkCommandBufferInterop / ResourceMapper::Wrap / recording errors,
// or after kMaxConsecutiveExecuteErrors (3) consecutive Evaluate/Execute failures (matching DP4A Performance).
inline constexpr uint32_t kMaxConsecutiveExecuteErrors = 3u;

enum class FallbackReason : uint8_t
{
	None = 0,
	BeginInteropFailed = 1,
	WrapResourceFailed = 2,
	RecordingFailed = 3,
	ConsecutiveExecuteErrors = 4,
};

inline constexpr const char* FallbackReasonName(FallbackReason r) noexcept
{
	switch (r)
	{
	case FallbackReason::None:                     return "none";
	case FallbackReason::BeginInteropFailed:       return "begin_interop_failed";
	case FallbackReason::WrapResourceFailed:       return "wrap_resource_failed";
	case FallbackReason::RecordingFailed:          return "recording_failed";
	case FallbackReason::ConsecutiveExecuteErrors: return "consecutive_execute_errors";
	default:                                       return "unknown";
	}
}

struct RuntimeFallbackState
{
	bool fellBack = false;
	FallbackReason reason = FallbackReason::None;
	uint32_t consecutiveExecuteErrors = 0u;
};

struct RuntimeStepOutcome
{
	bool beginFailed = false;
	bool wrapFailed = false;
	bool recordingFailed = false;
	bool executeFailed = false;
};

struct RuntimeFallbackDecision
{
	bool fellBack = false;
	bool justFellBack = false;
	FallbackReason reason = FallbackReason::None;
	uint32_t consecutiveExecuteErrors = 0u;
};

inline constexpr RuntimeFallbackDecision EvaluateRuntimeFallback(
	RuntimeFallbackState& state, const RuntimeStepOutcome& outcome) noexcept
{
	if (state.fellBack)
		return { true, false, state.reason, state.consecutiveExecuteErrors };

	if (outcome.beginFailed)
	{
		state.fellBack = true;
		state.reason = FallbackReason::BeginInteropFailed;
		return { true, true, state.reason, state.consecutiveExecuteErrors };
	}
	if (outcome.wrapFailed)
	{
		state.fellBack = true;
		state.reason = FallbackReason::WrapResourceFailed;
		return { true, true, state.reason, state.consecutiveExecuteErrors };
	}
	if (outcome.recordingFailed)
	{
		state.fellBack = true;
		state.reason = FallbackReason::RecordingFailed;
		return { true, true, state.reason, state.consecutiveExecuteErrors };
	}
	if (outcome.executeFailed)
	{
		++state.consecutiveExecuteErrors;
		if (state.consecutiveExecuteErrors >= kMaxConsecutiveExecuteErrors)
		{
			state.fellBack = true;
			state.reason = FallbackReason::ConsecutiveExecuteErrors;
			return { true, true, state.reason, state.consecutiveExecuteErrors };
		}
		return { false, false, FallbackReason::None, state.consecutiveExecuteErrors };
	}

	state.consecutiveExecuteErrors = 0u;
	return { false, false, FallbackReason::None, 0u };
}

inline std::string FormatFallbackLog(FallbackReason reason, uint32_t consecutiveErrors)
{
	std::string out;
	out.reserve(96u);
	out += "\"state\":\"fell_back\",\"reason\":\"";
	out += FallbackReasonName(reason);
	out += "\"";
	if (reason == FallbackReason::ConsecutiveExecuteErrors)
	{
		out += ",\"consecutive_errors\":";
		out += std::to_string(consecutiveErrors);
	}
	return out;
}

// Windows TDR registry diagnostic helper (inspired by larp-dilih crates/larp-gpu/src/tdr.rs, GPL-3.0-or-later).
inline constexpr const char* DescribeTdrLevelWarning(int32_t level) noexcept
{
	if (level == 0)
		return "TdrLevel is 0: Windows never resets a hung GPU, so a GPU hang freezes the whole PC and DEVICE_REMOVED/DRED will never be logged";
	if (level == 1)
		return "TdrLevel is 1: a GPU timeout triggers a BSOD instead of device removal, so DEVICE_REMOVED/DRED will never be logged";
	return nullptr;
}

inline std::string FormatTdrLog(int32_t level, int32_t delay, int32_t ddiDelay)
{
	std::string out;
	out.reserve(64u);
	out += "tdr \"level\":";
	out += std::to_string(level);
	out += ",\"delay\":";
	out += std::to_string(delay);
	out += ",\"ddi_delay\":";
	out += std::to_string(ddiDelay);
	return out;
}


// v17r92: GPU timestamp profiler policy and 60-real-frame rolling accumulator for vkd3d interop.
inline constexpr bool ShouldEnableInteropGpuProfiler(
	bool envOn, bool uiOn, float timestampPeriod, uint32_t validBits) noexcept
{
	return (envOn || uiOn) && (timestampPeriod > 0.0f) && (validBits > 0u);
}

struct GpuProfilerSummary
{
	double avgRealMs = 0.0;
	double avgGenMs = 0.0;
	uint32_t realFrames = 0u;
	uint32_t genFrames = 0u;
	uint32_t notReady = 0u;
	uint32_t ringFull = 0u;
};

struct GpuProfilerWindow
{
	static constexpr uint32_t kWarmupSamples = 16u;
	static constexpr uint32_t kLogWindowRealFrames = 60u;

	uint32_t warmupRemaining = kWarmupSamples;
	uint32_t windowRealFrames = 0u;
	uint32_t windowGenFrames = 0u;
	double windowTotalMs = 0.0;
	uint32_t windowNotReady = 0u;
	uint32_t windowRingFull = 0u;

	void RecordNotReady() noexcept { ++windowNotReady; }

	void RecordRingFull() noexcept
	{
		++windowRingFull;
		++windowNotReady;
	}

	bool FeedSample(double ms, bool frameStart, uint32_t genFrames, GpuProfilerSummary& outSummary) noexcept
	{
		if (ms < 0.0 || genFrames == 0u)
			return false;
		if (warmupRemaining > 0u)
		{
			--warmupRemaining;
			return false;
		}
		bool emitted = false;
		if (frameStart && windowRealFrames >= kLogWindowRealFrames)
		{
			outSummary.realFrames = windowRealFrames;
			outSummary.genFrames = windowGenFrames;
			outSummary.avgRealMs = windowTotalMs / static_cast<double>(windowRealFrames);
			outSummary.avgGenMs = windowGenFrames > 0u
				? (windowTotalMs / static_cast<double>(windowGenFrames))
				: 0.0;
			outSummary.notReady = windowNotReady;
			outSummary.ringFull = windowRingFull;

			windowRealFrames = 0u;
			windowGenFrames = 0u;
			windowTotalMs = 0.0;
			windowNotReady = 0u;
			windowRingFull = 0u;
			emitted = true;
		}
		if (frameStart)
			++windowRealFrames;
		windowGenFrames += genFrames;
		windowTotalMs += ms;
		return emitted;
	}
};

} // namespace Vkd3dInteropPolicy
