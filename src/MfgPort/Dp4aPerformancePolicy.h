#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform policy for DP4A Performance (model 18 stock shaders, NO matrix cores).
// Zero Win32 dependencies so every hard matrix-off guard, auto-selection gate, feature-flag
// resolution, crash-latch lifecycle, Execute error fallback, and runtime log/hint formatter
// is directly unit-testable under ASan/UBSan.

#include "CrashLatchPolicy.h"

#include <cstdint>
#include <cstdio>
#include <optional>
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
// - Fallback (DP4a): conservative safe mode (ShareFlows=OFF, FlowUp=OFF by default). It pads the splat as every other path does: without, the edges of
//   what moves are a fifth farther from the real picture (tests/end_to_end). Not where DP4A Performance fell back to it after an error.
// - DP4A Performance: upstream non-matrix optimization stack (ShareFlows=ON, FlowUp=ON, PaddedSplat=Auto).
// - Explicit user INI / environment overrides (ShareFlows / XEFG_SHARE_FLOWS, XEFG_SPLAT_PAD) always win.
struct Dp4aFeatureInput
{
	int32_t effectivePath = kPathFallback;
	bool shareFlowsOption = true;
	bool shareFlowsExplicit = false;
	int8_t splatPadOverride = -1; // -1 = Auto, 0 = ForceOff, 1 = ForceOn
	bool degraded = false; // DP4A Performance was asked for and fell back
	bool columns = false;  // DirectX 12's Faster motion splat is on (off by default): it writes no padding, and is asked for to be quick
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
		out.allowPaddedSplat = in.degraded || in.columns ? in.splatPadOverride == 1 : in.splatPadOverride != 0;
		out.conservativeFallback = !out.wantShareFlows && !out.wantFlowUp;
		return out;
	}

	out.wantShareFlows = in.shareFlowsExplicit ? in.shareFlowsOption : true;
	out.wantFlowUp = true;
	out.allowPaddedSplat = in.columns ? in.splatPadOverride == 1 : in.splatPadOverride != 0;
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

// ---- v17r99: Upstream-aligned DotProduct DXIL support level & env policy -----------------------------

enum class DotSupportLevel : uint8_t
{
	None = 0,
	Usable = 1,
	Preferred = 2,
};

inline constexpr const char* DotSupportLevelName(DotSupportLevel level) noexcept
{
	switch (level)
	{
	case DotSupportLevel::Preferred: return "preferred";
	case DotSupportLevel::Usable:    return "usable";
	case DotSupportLevel::None:
	default:                         return "none";
	}
}

namespace detail
{
	inline constexpr char DotToLowerAscii(char c) noexcept
	{
		return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
	}

	inline constexpr std::string_view DotTrimAscii(std::string_view s) noexcept
	{
		while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
			s.remove_prefix(1);
		while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
			s.remove_suffix(1);
		return s;
	}

	inline constexpr bool DotEqualsIgnoreCaseAscii(std::string_view a, std::string_view b) noexcept
	{
		if (a.size() != b.size())
			return false;
		for (size_t i = 0; i < a.size(); ++i)
		{
			if (DotToLowerAscii(a[i]) != DotToLowerAscii(b[i]))
				return false;
		}
		return true;
	}

	inline constexpr std::optional<bool> ParseDotPrimaryBool(std::string_view raw, bool& invalid) noexcept
	{
		invalid = false;
		const std::string_view v = DotTrimAscii(raw);
		if (v.empty())
			return std::nullopt;
		if (v == "1" || DotEqualsIgnoreCaseAscii(v, "on") || DotEqualsIgnoreCaseAscii(v, "true") || DotEqualsIgnoreCaseAscii(v, "yes"))
			return true;
		if (v == "0" || DotEqualsIgnoreCaseAscii(v, "off") || DotEqualsIgnoreCaseAscii(v, "false") || DotEqualsIgnoreCaseAscii(v, "no"))
			return false;
		invalid = true;
		return std::nullopt;
	}

	inline constexpr std::optional<bool> ParseDotUpstreamBool(std::string_view raw) noexcept
	{
		const std::string_view v = DotTrimAscii(raw);
		if (v.empty())
			return std::nullopt;
		return v.front() != '0';
	}
} // namespace detail

struct DotSupportInput
{
	bool hasDevice = false;
	bool isRdna2 = false;          // AMD RDNA 2 (GFX10.3)
	const char* archName = "other"; // "rdna2" | "rdna3" | "rdna4" | "other"
	uint32_t deviceId = 0u;
	bool sm66 = false;             // D3D_SHADER_MODEL_6_6 or higher
	bool waveOps = false;          // D3D12_OPTIONS1.WaveOps
	uint32_t waveMin = 0u;
	uint32_t waveMax = 0u;
	std::optional<std::string_view> primaryEnv; // XEFG_DOT_PORT
	std::optional<std::string_view> aliasEnv;   // DLSSG_TO_XEFG_DOT
	std::optional<std::string_view> waveEnv;    // DLSSG_TO_XEFG_DOT_WAVE ("32" or "64")
};

struct DotSupportDecision
{
	DotSupportLevel level = DotSupportLevel::None;
	uint32_t waveSize = 0u;
	const char* reason = "none";
	const char* envSource = nullptr; // "XEFG_DOT_PORT" or "DLSSG_TO_XEFG_DOT" when env decided or invalid
	bool envInvalid = false;         // true when XEFG_DOT_PORT was non-empty and invalid (blocks alias)
	const char* archName = "other";  // "rdna2" | "rdna3" | "rdna4" | "other"
	uint32_t deviceId = 0u;
};

// Matches upstream D3D12OnVk::DotSettings + v17r98 env precedence rules:
// - SM 6.6 + WaveOps + wave 32/64 -> Usable on any vendor.
// - Preferred only on RDNA 2 or when opted in via XEFG_DOT_PORT=1 / DLSSG_TO_XEFG_DOT=1.
// - XEFG_DOT_PORT=0 / DLSSG_TO_XEFG_DOT=0 disables even on RDNA 2 (None).
// - XEFG_DOT_PORT > DLSSG_TO_XEFG_DOT; empty/whitespace = unset; invalid primary blocks alias.
inline constexpr DotSupportDecision ResolveDotSupport(const DotSupportInput& in) noexcept
{
	const char* arch = in.archName ? in.archName : (in.isRdna2 ? "rdna2" : "other");
	const uint32_t dev = in.deviceId;
	if (!in.hasDevice)
		return { DotSupportLevel::None, 0u, "no_device", nullptr, false, arch, dev };
	if (!in.sm66)
		return { DotSupportLevel::None, 0u, "no_sm66", nullptr, false, arch, dev };
	if (!in.waveOps)
		return { DotSupportLevel::None, 0u, "no_wave_ops", nullptr, false, arch, dev };

	const bool has32 = (in.waveMin <= 32u && in.waveMax >= 32u);
	const bool has64 = (in.waveMin <= 64u && in.waveMax >= 64u);
	if (!has32 && !has64)
		return { DotSupportLevel::None, 0u, "unsupported_wave_size", nullptr, false, arch, dev };

	uint32_t wave = has32 ? 32u : 64u;
	if (in.waveEnv.has_value())
	{
		const std::string_view w = detail::DotTrimAscii(*in.waveEnv);
		if (w == "64" && has64)
			wave = 64u;
		else if (w == "32" && has32)
			wave = 32u;
	}

	if (in.primaryEnv.has_value())
	{
		bool inv = false;
		if (const auto parsed = detail::ParseDotPrimaryBool(*in.primaryEnv, inv); parsed.has_value())
		{
			if (!*parsed)
				return { DotSupportLevel::None, wave, "env_disabled", "XEFG_DOT_PORT", false, arch, dev };
			return { DotSupportLevel::Preferred, wave, "env_forced", "XEFG_DOT_PORT", false, arch, dev };
		}
		if (inv)
		{
			if (in.isRdna2)
				return { DotSupportLevel::Preferred, wave, "rdna2_default_invalid_env", "XEFG_DOT_PORT", true, arch, dev };
			return { DotSupportLevel::Usable, wave, "usable_invalid_env", "XEFG_DOT_PORT", true, arch, dev };
		}
	}

	if (in.aliasEnv.has_value())
	{
		if (const auto parsed = detail::ParseDotUpstreamBool(*in.aliasEnv); parsed.has_value())
		{
			if (!*parsed)
				return { DotSupportLevel::None, wave, "env_disabled", "DLSSG_TO_XEFG_DOT", false, arch, dev };
			return { DotSupportLevel::Preferred, wave, "env_forced", "DLSSG_TO_XEFG_DOT", false, arch, dev };
		}
	}

	if (in.isRdna2)
		return { DotSupportLevel::Preferred, wave, "rdna2_default", nullptr, false, arch, dev };
	return { DotSupportLevel::Usable, wave, "sm66_usable", nullptr, false, arch, dev };
}

inline std::string FormatDotPortSupportLog(const DotSupportDecision& d)
{
	std::string out;
	out.reserve(128u);
	out += "\"level\":\"";
	out += DotSupportLevelName(d.level);
	out += "\",\"arch\":\"";
	out += d.archName ? d.archName : "other";
	out += "\",\"device_hex\":\"";
	char hexBuf[16]{};
	std::snprintf(hexBuf, sizeof(hexBuf), "0x%04X", d.deviceId & 0xFFFFu);
	out += hexBuf;
	out += "\",\"wave\":";
	out += std::to_string(d.waveSize);
	out += ",\"reason\":\"";
	out += d.reason ? d.reason : "none";
	out += "\"";
	if (d.envSource)
	{
		out += ",\"src\":\"";
		out += d.envSource;
		out += "\"";
	}
	if (d.envInvalid)
		out += ",\"invalid\":true";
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

// Full video memory is a matter of moments. What the port has no memory for, a kernel or a buffer, is tried again after a while, and XeFG's own
// shaders run until then. A driver may give that reason for a kernel that it never makes, so one isn't tried for the rest of the session (after
// FakeMichau/dlssg-to-xefg Build 30, src/NetworkPort.cpp, GPL-3.0, see NOTICE.md)
class MemoryRetry
{
public:
	static constexpr uint64_t kWaitMs = 2000u;
	static constexpr uint32_t kMostTries = 30u; // of one kernel

	constexpr bool Waits(uint64_t nowMs) const noexcept { return nowMs < at_; }
	// Whether it's the first time since there was memory
	constexpr bool Lacked(uint64_t nowMs) noexcept
	{
		const bool first = at_ == 0u;
		at_ = nowMs + kWaitMs;
		return first;
	}
	// Whether there wasn't any before
	constexpr bool Worked() noexcept
	{
		const bool lacked = at_ != 0u;
		at_ = 0u;
		return lacked;
	}

private:
	uint64_t at_ = 0u; // 0: nothing has failed
};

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

// Returns true when dot-port readiness increased above the last logged part count (1/3 -> 2/3 -> 3/3).
inline constexpr bool ShouldLogDp4aDotPortProgress(uint32_t prevLoggedParts, bool dotPortActive,
	uint32_t clampedParts) noexcept
{
	return dotPortActive && clampedParts > prevLoggedParts;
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

// Log-line network path formatter: makes latched/fallen-back degradation explicit in
// "Network path: ..., model 18" instead of printing plain "DP4A Performance" while running Fallback.
inline std::string FormatNetworkPathLogName(
	std::string_view basePathName, int32_t effectivePath, bool latchedOff, bool fellBack)
{
	std::string out(basePathName);
	if (effectivePath != kPathDp4aPerformance)
		return out;
	if (latchedOff)
		out += " (latched -> Fallback (DP4a))";
	else if (fellBack)
		out += " (fell back -> Fallback (DP4a))";
	return out;
}

// Show the in-menu Retry button whenever DP4A Performance is selected but degraded to Fallback.
inline constexpr bool ShouldShowRetryButton(int32_t selectedPath, bool latchedOff, bool fellBack) noexcept
{
	return selectedPath == kPathDp4aPerformance && (latchedOff || fellBack);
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

// Menu warning shown in yellow below the Network path combo when DP4A Performance is active and a
// core runtime feature (FlowUp or ShareFlows) is unavailable or disabled. Padded splat unavailability
// is informational (non-yellow) via FormatPaddedSplatUnavailableInfo().
inline std::string FormatDisabledFeaturesHint(bool shareFlows, bool flowUp, bool /*paddedSplat*/)
{
	std::string out;
	auto append = [&](const char* msg) {
		if (!out.empty())
			out += " \xC2\xB7 ";
		out += msg;
	};
	if (!flowUp)
		append("FlowUp unavailable on this GPU");
	if (!shareFlows)
		append("Share flows disabled");
	return out;
}

inline std::string FormatPaddedSplatUnavailableInfo(std::string_view xefgVersion)
{
	if (!xefgVersion.empty())
	{
		std::string out = "Padded splat: not available with XeFG ";
		out += xefgVersion;
		return out;
	}
	return "Padded splat: not available with this XeFG version";
}

} // namespace xefg_dp4a_perf
