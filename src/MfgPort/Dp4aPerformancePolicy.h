#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform policy for DP4A Performance (model 18 stock shaders, NO matrix cores).
// Zero Win32 dependencies so every hard matrix-off guard, auto-selection gate, feature-flag
// resolution, crash-latch lifecycle, Execute error fallback, and runtime log/hint formatter
// is directly unit-testable under ASan/UBSan.

#include "CrashLatchPolicy.h"

#include <cstdint>
#include <string>
#include <string_view>

namespace xefg_dp4a_perf
{

// Matches Plugin::Path integer values: 0=XmxPort, 1=Cuda, 2=Fallback, 3=XmxNative, 4=Wmma, 5=Dp4aPerformance.
inline constexpr int32_t kPathXmxPort = 0;
inline constexpr int32_t kPathCuda = 1;
inline constexpr int32_t kPathFallback = 2;
inline constexpr int32_t kPathXmxNative = 3;
inline constexpr int32_t kPathWmma = 4;
inline constexpr int32_t kPathDp4aPerformance = 5;
inline constexpr int32_t kDp4aModel = 18;
inline constexpr uint32_t kVendorAmd = 0x1002u;

enum class MatrixBackend : uint8_t
{
	None = 0,
	AmdDriverExt = 1,
	DirectXLinAlg = 2,
	VulkanCoopMat = 3,
	CudaTensor = 4,
};

inline constexpr const char* MatrixBackendName(MatrixBackend b) noexcept
{
	switch (b)
	{
	case MatrixBackend::AmdDriverExt:  return "amd_ext";
	case MatrixBackend::DirectXLinAlg: return "linalg";
	case MatrixBackend::VulkanCoopMat: return "coopmat";
	case MatrixBackend::CudaTensor:    return "cuda";
	case MatrixBackend::None:
	default:                           return "none";
	}
}

// Hard matrix-off guard: when effectivePath is Dp4aPerformance (or Fallback), NO matrix backend
// (amd_ext, linalg, coopmat, cuda) may ever be selected — even on RDNA 3/4 or RTX GPUs.
inline constexpr MatrixBackend GuardMatrixBackend(int32_t effectivePath, MatrixBackend candidate) noexcept
{
	if (effectivePath == kPathDp4aPerformance || effectivePath == kPathFallback)
		return MatrixBackend::None;
	return candidate;
}

struct RouteInput
{
	int32_t requestedPath = 0;
	uint32_t vendorId = 0;
	bool isRdna2 = false;
	bool isRdna3 = false;
	bool isRdna4 = false;
	bool hasAmdExt = false;
	bool hasLinAlg = false;
	bool hasCoopMat = false;
	bool hasCuda = false;
	bool envDisabled = false;
};

struct RouteDecision
{
	bool active = false;
	bool matrixAllowed = true;
	MatrixBackend matrixBackend = MatrixBackend::None;
	int32_t model = kDp4aModel;
	const char* reason = "inactive";
};

inline constexpr RouteDecision ResolveRoute(const RouteInput& in) noexcept
{
	if (in.requestedPath != kPathDp4aPerformance)
		return { false, true, MatrixBackend::None, 0, "other_path" };

	// Hard guard: DP4A Performance NEVER permits any matrix core backend on any architecture.
	if (in.envDisabled)
		return { false, false, MatrixBackend::None, kDp4aModel, "env_disabled" };

	return { true, false, MatrixBackend::None, kDp4aModel, "model18_stock_optimized" };
}

// Auto-selection gate: AMD RDNA 2 on D3D12 switches from default path to DP4A Performance (model 18)
// ONLY when the user has not explicitly saved a NetworkPath in INI.
inline constexpr bool ShouldAutoSelectDp4aPerformance(
	uint32_t vendorId, bool isRdna2, bool isD3D12, bool userExplicitPath) noexcept
{
	return vendorId == kVendorAmd && isRdna2 && isD3D12 && !userExplicitPath;
}

// Feature-flag resolution for Model-18 paths (Fallback vs DP4A Performance):
// - Fallback (DP4a): conservative safe mode (ShareFlows=OFF, FlowUp=OFF, PaddedSplat=OFF by default).
// - DP4A Performance: upstream non-matrix optimization stack (ShareFlows=ON, FlowUp=ON, PaddedSplat=Auto).
// - Explicit user INI / environment overrides (ShareFlows / XEFG_SHARE_FLOWS, XEFG_SPLAT_PAD) always win.
struct Dp4aFeatureInput
{
	int32_t effectivePath = kPathFallback;
	bool shareFlowsOption = true;
	bool shareFlowsExplicit = false;
	int8_t splatPadOverride = -1; // -1 = Auto, 0 = ForceOff, 1 = ForceOn
};

struct Dp4aFeatureDecision
{
	bool wantShareFlows = false;
	bool wantFlowUp = false;
	bool allowPaddedSplat = false;
	bool conservativeFallback = false;
};

inline constexpr Dp4aFeatureDecision ResolveDp4aFeatures(const Dp4aFeatureInput& in) noexcept
{
	Dp4aFeatureDecision out{};
	if (in.effectivePath == kPathFallback)
	{
		out.wantShareFlows = in.shareFlowsExplicit ? in.shareFlowsOption : false;
		out.wantFlowUp = out.wantShareFlows;
		out.allowPaddedSplat = (in.splatPadOverride == 1);
		out.conservativeFallback = !out.wantShareFlows && !out.wantFlowUp && !out.allowPaddedSplat;
		return out;
	}

	out.wantShareFlows = in.shareFlowsExplicit ? in.shareFlowsOption : true;
	out.wantFlowUp = true;
	out.allowPaddedSplat = (in.splatPadOverride != 0);
	out.conservativeFallback = false;
	return out;
}

// ---- v17r67: Execute-error fallback & crash-latch lifecycle ------------------------------------------

struct ExecuteFallbackDecision
{
	bool shouldFallBack = false;
	const char* reason = "";
};

// Whole-path fallback to conservative Fallback triggers ONLY when XeFG::Execute returns an error
// or ExecuteGuard catches an exception while DP4A Performance is active. Individual feature failures
// (FlowUp, Padded Splat, ShareFlows) already self-disable without tearing down the whole path.
inline constexpr ExecuteFallbackDecision EvaluateExecuteFallback(
	bool dp4aPerfActive, bool executeFailed, bool guardException) noexcept
{
	if (!dp4aPerfActive)
		return { false, "" };
	if (guardException)
		return { true, "execute_exception" };
	if (executeFailed)
		return { true, "execute_error" };
	return { false, "" };
}

enum class LatchAction : uint8_t
{
	None = 0,
	Arm = 1,
	Disarm = 2,
};

// Crash-latch lifecycle matching post-v17r64 CUDA rules:
// - Arms ONLY on the 1st Execute where at least one DP4A Performance feature is active.
// - Disarms after kStableLaunchesThreshold (120) active Executes, on clean exit, or on fallback.
// - Never arms if DP4A Performance was never executed with an active feature.
struct LatchTracker
{
	uint64_t activeExecutes = 0u;
	bool armed = false;
	bool disarmedPermanently = false;

	constexpr LatchAction OnExecute(bool anyFeatureActive, bool fellBack) noexcept
	{
		if (fellBack)
		{
			disarmedPermanently = true;
			if (armed)
			{
				armed = false;
				return LatchAction::Disarm;
			}
			return LatchAction::None;
		}
		if (disarmedPermanently || !anyFeatureActive)
			return LatchAction::None;

		++activeExecutes;
		if (activeExecutes == 1u && !armed)
		{
			armed = true;
			return LatchAction::Arm;
		}
		if (activeExecutes >= xefg_crash_latch::kStableLaunchesThreshold && armed)
		{
			armed = false;
			disarmedPermanently = true;
			return LatchAction::Disarm;
		}
		return LatchAction::None;
	}

	constexpr LatchAction OnCleanExit() noexcept
	{
		disarmedPermanently = true;
		if (armed)
		{
			armed = false;
			return LatchAction::Disarm;
		}
		return LatchAction::None;
	}
};

inline constexpr const char* FormatAutoPathWasName(int32_t priorPath) noexcept
{
	switch (priorPath)
	{
	case kPathXmxPort:         return "xmx_port";
	case kPathCuda:            return "cuda";
	case kPathFallback:        return "fallback";
	case kPathXmxNative:       return "xmx_native";
	case kPathWmma:            return "wmma";
	case kPathDp4aPerformance: return "dp4a_performance";
	default:                   return "unknown";
	}
}

inline std::string FormatAutoPathLog(int32_t priorPath)
{
	std::string out;
	out.reserve(64u);
	out += "\"rdna2\":\"dp4a_performance\",\"was\":\"";
	out += FormatAutoPathWasName(priorPath);
	out += "\"";
	return out;
}

inline std::string FormatDp4aPerfStateLog(std::string_view state, std::string_view reason)
{
	std::string out;
	out.reserve(80u);
	out += "\"state\":\"";
	out += state;
	out += "\",\"reason\":\"";
	out += reason;
	out += "\"";
	return out;
}

// ---- v17r72: D3D12 DotProduct NetworkPort gate & per-part failure isolation --------------------------

inline constexpr uint32_t kDotPortTotalParts = 3u;
inline constexpr uint32_t kDotPortPartCoarse = 0u;
inline constexpr uint32_t kDotPortPartRefine = 1u;
inline constexpr uint32_t kDotPortPartUNet = 2u;

inline constexpr const char* DotPortPartName(uint32_t part) noexcept
{
	switch (part)
	{
	case kDotPortPartCoarse: return "coarse";
	case kDotPortPartRefine: return "refine";
	case kDotPortPartUNet:   return "unet";
	default:                 return "unknown";
	}
}

struct DotPortGateInput
{
	int32_t effectivePath = kPathFallback;
	int32_t model = kDp4aModel;
	bool isD3D12 = false;
	bool dotProductsPreferred = false; // AMD RDNA 2 + SM 6.6 + WaveOps
	bool degradedToFallback = false;
	bool wholePathEnvDisabled = false; // XEFG_DP4A_PERF=0
	bool portEnvDisabled = false;      // XEFG_DP4A_PORT=0 or DLSSG_TO_XEFG_PORT=0
};

struct DotPortGateDecision
{
	bool active = false;
	const char* reason = "inactive";
};

inline constexpr DotPortGateDecision ResolveDotPortGate(const DotPortGateInput& in) noexcept
{
	if (in.effectivePath != kPathDp4aPerformance)
		return { false, "other_path" };
	if (in.model != kDp4aModel)
		return { false, "other_model" };
	if (!in.isD3D12)
		return { false, "non_d3d12" };
	if (in.wholePathEnvDisabled)
		return { false, "env_disabled" };
	if (in.portEnvDisabled)
		return { false, "port_env_disabled" };
	if (in.degradedToFallback)
		return { false, "degraded" };
	if (!in.dotProductsPreferred)
		return { false, "dot_not_preferred" };
	return { true, "rdna2_dot_preferred" };
}

// Marks only the part(s) in failedPartMask as failed (bits 0..2), returning newly failed bits.
inline constexpr uint8_t ApplyDotPortKernelFailure(uint8_t& partFailedMask, uint8_t failedPartMask) noexcept
{
	const uint8_t clamped = static_cast<uint8_t>(failedPartMask & 0x7u);
	const uint8_t newlyFailed = static_cast<uint8_t>(clamped & ~partFailedMask);
	partFailedMask = static_cast<uint8_t>(partFailedMask | clamped);
	return newlyFailed;
}

inline constexpr uint32_t CountActiveDotPortParts(uint8_t partFailedMask) noexcept
{
	uint32_t active = 0u;
	for (uint32_t i = 0u; i < kDotPortTotalParts; ++i)
	{
		if ((partFailedMask & (1u << i)) == 0u)
			++active;
	}
	return active;
}

inline std::string FormatDp4aDotPortFields(uint32_t portedParts)
{
	const uint32_t clamped = portedParts > kDotPortTotalParts ? kDotPortTotalParts : portedParts;
	std::string out;
	out.reserve(32u);
	out += "\"port\":\"dot\",\"parts\":\"";
	out += std::to_string(clamped);
	out += "/";
	out += std::to_string(kDotPortTotalParts);
	out += "\"";
	return out;
}

inline std::string FormatDp4aPerfLogFields(bool shareFlows, bool flowUp, bool paddedSplat,
	bool dotPortActive = false, uint32_t dotPortParts = 0u)
{
	std::string out;
	out.reserve(128u);
	out += "\"matrix\":\"off\",\"share_flows\":";
	out += shareFlows ? "true" : "false";
	out += ",\"flow_up\":";
	out += flowUp ? "true" : "false";
	out += ",\"padded_splat\":";
	out += paddedSplat ? "true" : "false";
	if (dotPortActive)
	{
		out += ",";
		out += FormatDp4aDotPortFields(dotPortParts);
	}
	return out;
}

inline std::string FormatFallbackLogFields(bool shareFlows, bool flowUp, bool paddedSplat, bool conservative)
{
	std::string out;
	out.reserve(112u);
	out += "\"share_flows\":";
	out += shareFlows ? "true" : "false";
	out += ",\"flow_up\":";
	out += flowUp ? "true" : "false";
	out += ",\"padded_splat\":";
	out += paddedSplat ? "true" : "false";
	out += ",\"reason\":\"";
	out += conservative ? "conservative" : "user_override";
	out += "\"";
	return out;
}

// Menu hint shown below the Network path combo when DP4A Performance is latched off or fell back.
inline std::string FormatDegradedMenuHint(bool latchedOff, bool fellBack, std::string_view fallbackReason)
{
	if (latchedOff)
		return "DP4A Performance paused after previous crash; running Fallback (DP4a) (XEFG_DP4A_PERFORMANCE_FORCE=1 to retry)";
	if (fellBack)
	{
		std::string out = "DP4A Performance fell back to Fallback (DP4a)";
		if (!fallbackReason.empty())
		{
			out += " (";
			out += fallbackReason;
			out += ")";
		}
		return out;
	}
	return {};
}

// Menu hint shown below the Network path combo ONLY when DP4A Performance is active and at least one
// runtime feature is unavailable or disabled. Returns empty string when all three are active.
inline std::string FormatDisabledFeaturesHint(bool shareFlows, bool flowUp, bool paddedSplat)
{
	std::string out;
	auto append = [&](const char* msg) {
		if (!out.empty())
			out += " \xC2\xB7 ";
		out += msg;
	};
	if (!flowUp)
		append("FlowUp unavailable on this GPU");
	if (!paddedSplat)
		append("Padded splat not ready");
	if (!shareFlows)
		append("Share flows disabled");
	return out;
}

} // namespace xefg_dp4a_perf
