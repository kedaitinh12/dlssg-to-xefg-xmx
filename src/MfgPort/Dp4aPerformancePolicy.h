#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Pure cross-platform policy for DP4A Performance (model 18 stock shaders, NO matrix cores).
// Zero Win32 dependencies so every hard matrix-off guard, auto-selection gate, feature-flag
// resolution, and runtime log/hint formatter is directly unit-testable under ASan/UBSan.

#include <cstdint>
#include <string>

namespace xefg_dp4a_perf
{

// Matches Plugin::Path integer values: 0=XmxPort, 1=Cuda, 2=Fallback, 3=XmxNative, 4=Wmma, 5=Dp4aPerformance.
inline constexpr int32_t kPathFallback = 2;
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

// Auto-selection gate: AMD RDNA 2 on D3D12 switches from WMMA (model 16) to DP4A Performance (model 18)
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

inline std::string FormatDp4aPerfLogFields(bool shareFlows, bool flowUp, bool paddedSplat)
{
	std::string out;
	out.reserve(96u);
	out += "\"matrix\":\"off\",\"share_flows\":";
	out += shareFlows ? "true" : "false";
	out += ",\"flow_up\":";
	out += flowUp ? "true" : "false";
	out += ",\"padded_splat\":";
	out += paddedSplat ? "true" : "false";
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
		append("Padded splat unavailable on this GPU");
	if (!shareFlows)
		append("Share flows disabled");
	return out;
}

} // namespace xefg_dp4a_perf
