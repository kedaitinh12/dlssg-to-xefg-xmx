// SPDX-License-Identifier: GPL-3.0-or-later
//
// M1: Per-feature in-game A/B measurement coordinator.
// All suspend(true) calls live in a single helper (ApplyToggleSuspendLocked) in this file.

#include "FeatureMeasure.h"

#include "CardSensors.h"
#include "MfgOutputsPolicy.h"

#include "../CurvedFrames.h"
#include "../StillShadows.h"
#include "../FineFlow.h"
#include "../Log.h"
#include "../Plugin.h"
#include "../QueueHooks.h"
#include "../Util.h"
#include "../VulkanRuntime.h"
#include "../MfgPort/CrashLatchPolicy.h"
#include "../MfgPort/Cuda/cuda_route.h"
#include "../MfgPort/Wmma/BarrierCount.h"
#include "../MfgPort/Wmma/wmma_route.h"
#include "../MfgPort/Dp4aNetworkPort.h"
#include "../MfgPort/OpticalD3d12.h"

#include <Windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace xefg_measure
{
namespace
{

std::atomic<bool> gOverlapSuspended{ false };
std::atomic<bool> gOverlapPacingSuspended{ false };
std::atomic<bool> gRouteAbActive{ false };
std::atomic<uint8_t> gActiveRoute{ 0u };
std::atomic<bool> gSessionRunning{ false };
std::atomic<bool> gWantsRealFrames{ true }; // until the config file has been looked for

const char* RouteToken(Route r) noexcept
{
	switch (r)
	{
	case Route::DlssgD3D12: return "dlssg_d3d12";
	case Route::Vulkan:     return "vulkan";
	case Route::Host:       return "host";
	default:                return "unknown";
	}
}

uint64_t QueryQpcNs() noexcept
{
	static const double sTicksToNs = []() noexcept {
		LARGE_INTEGER freq{};
		if (!QueryPerformanceFrequency(&freq) || freq.QuadPart <= 0)
			return 1.0;
		return 1e9 / static_cast<double>(freq.QuadPart);
	}();
	LARGE_INTEGER now{};
	QueryPerformanceCounter(&now);
	if (now.QuadPart <= 0)
		return 0u;
	return static_cast<uint64_t>(static_cast<double>(now.QuadPart) * sTicksToNs);
}

// ---- Concrete FeatureToggle implementations ----

bool OverlapAvailable(Route route, std::string& reason)
{
	if (route == Route::Vulkan)
	{
		reason = "not_applicable_route";
		return false;
	}
	const bool isHost = (route == Route::Host);
	return QueueHooks::IsOverlapRuntimeAvailable(isHost, reason);
}

bool OverlapAvailableDlssg(std::string& reason) { return OverlapAvailable(Route::DlssgD3D12, reason); }
bool OverlapAvailableHost(std::string& reason) { return OverlapAvailable(Route::Host, reason); }
bool OverlapAvailableVulkan(std::string& reason) { return OverlapAvailable(Route::Vulkan, reason); }

void OverlapSuspend(bool off)
{
	gOverlapSuspended.store(off, std::memory_order_release);
}

// Asked in the off blocks too: there only the wait is off, the signals go on and the pacing stays on
bool OverlapPacingAvailable(Route route, std::string& reason)
{
	if (!OverlapAvailable(route, reason))
		return false;
	if (!QueueHooks::IsOverlapPacingEnabled())
	{
		reason = "overlap_pacing_off";
		return false;
	}
	const auto st = QueueHooks::GetOverlapPacingStatus();
	if (st.active)
		return true;
	reason = st.reason.empty() ? "unavailable" : st.reason;
	return false;
}

bool OverlapPacingAvailableDlssg(std::string& reason) { return OverlapPacingAvailable(Route::DlssgD3D12, reason); }
bool OverlapPacingAvailableHost(std::string& reason) { return OverlapPacingAvailable(Route::Host, reason); }

void OverlapPacingSuspend(bool off)
{
	gOverlapPacingSuspended.store(off, std::memory_order_release);
}

bool OpticalComposeAvailable(std::string& reason)
{
	const auto st = VulkanRuntime::GetOpticalComposeStatus();
	if (st.active)
		return true;
	reason = st.reason.empty() ? "unavailable" : st.reason;
	return false;
}

void OpticalComposeSuspend(bool off)
{
	VulkanRuntime::SetOpticalComposeMeasureSuspended(off);
}

bool OpticalComposeD3d12Available(std::string& reason)
{
	const auto st = xefg_optical_d3d12::GetStatus();
	if (st.heldBack)
	{
		reason = "only_for_cleaner_ui";
		return false;
	}
	if (st.active && st.committed > 0)
		return true;
	reason = !st.stockWarpReason.empty() ? st.stockWarpReason : st.reason.empty() ? "unavailable" : st.reason;
	return false;
}

void OpticalComposeD3d12Suspend(bool off)
{
	xefg_optical_d3d12::SetMeasureSuspended(off);
}

bool RewrittenWarpAvailable(std::string& reason)
{
	const auto st = VulkanRuntime::GetDeltaWarpStatus();
	if (!st.active)
	{
		reason = st.reason.empty() ? "warp_off" : st.reason;
		return false;
	}
	if (!VulkanRuntime::HasStockWarpFallback())
	{
		reason = "requires_config_file";
		return false;
	}
	return true;
}

void RewrittenWarpSuspend(bool off)
{
	VulkanRuntime::SetDeltaWarpMeasureSuspended(off);
}

bool SkipWaitsAvailable(std::string& reason)
{
	const auto st = VulkanRuntime::GetSkipWaitsStatus();
	if (st.active || xefg_barriers::gAsked.load(std::memory_order_relaxed) != 0u)
		return true;
	reason = "skip_waits_off";
	return false;
}

void SkipWaitsSuspend(bool off)
{
	VulkanRuntime::SetSkipWaitsMeasureSuspended(off);
	xefg_barriers::gSuspended.store(off, std::memory_order_relaxed);
}

bool FastNetworksAvailable(std::string& reason)
{
	const auto st = VulkanRuntime::GetFastNetworksStatus();
	if (!st.active)
	{
		reason = st.reason.empty() ? "fast_networks_off" : st.reason;
		return false;
	}
	if (!VulkanRuntime::AreFastNetworksReadyForMeasure())
	{
		reason = "not_ready";
		return false;
	}
	return true;
}

void FastNetworksSuspend(bool off)
{
	VulkanRuntime::SetFastNetworksMeasureSuspended(off);
}

bool ColumnSplatAvailable(std::string& reason)
{
	const auto opt = VulkanRuntime::GetOpticalComposeStatus();
	if (!opt.active || opt.mapCommitted == 0u)
	{
		reason = "no_optical";
		return false;
	}
	// Asked during the off blocks too: being held back by M1 itself must not end the measurement
	const auto st = VulkanRuntime::GetColumnSplatStatus();
	if (st.usable)
		return true;
	reason = st.reason.empty() ? "column_splat_off" : st.reason;
	return false;
}

void ColumnSplatSuspend(bool off)
{
	VulkanRuntime::SetColumnSplatMeasureSuspended(off);
}

bool ColumnSplatD3d12Available(std::string& reason)
{
	const auto st = xefg_optical_d3d12::GetStatus();
	if (!st.active || st.committed == 0u)
	{
		reason = "no_optical";
		return false;
	}
	if (st.sharpMotionEnabled)
	{
		reason = "sharp_motion_on";
		return false;
	}
	if (st.columnSplatUsable)
		return true;
	reason = st.columnSplatReason.empty() ? "column_splat_off" : st.columnSplatReason;
	return false;
}

void ColumnSplatD3d12Suspend(bool off)
{
	xefg_optical_d3d12::SetColumnSplatMeasureSuspended(off);
}

bool SharpMotionAvailable(std::string& reason)
{
	const auto st = xefg_optical_d3d12::GetStatus();
	if (!st.active || st.committed == 0u)
	{
		reason = "no_optical";
		return false;
	}
	if (st.sharpMotionUsable)
		return true;
	reason = st.sharpMotionReason.empty() ? "sharp_motion_off" : st.sharpMotionReason;
	return false;
}

void SharpMotionSuspend(bool off)
{
	xefg_optical_d3d12::SetSharpMotionMeasureSuspended(off);
}

bool CleanerUiAvailable(std::string& reason)
{
	const auto st = xefg_optical_d3d12::GetStatus();
	if (!st.active || st.committed == 0u)
	{
		reason = "no_optical";
		return false;
	}
	if (st.heldBack)
	{
		reason = "not_needed";
		return false;
	}
	if (st.cleanerUiUsable && st.cleanerUiFrames > 0u)
		return true;
	reason = st.cleanerUiReason.empty() ? "cleaner_ui_off" : st.cleanerUiReason;
	return false;
}

void CleanerUiSuspend(bool off)
{
	xefg_optical_d3d12::SetCleanerUiMeasureSuspended(off);
}

// The same two on the Vulkan route, which has to have shown a frame with the one that is measured
bool SharpMotionAvailableVulkan(std::string& reason)
{
	const auto st = VulkanRuntime::GetSharpUiStatus();
	if (st.sharpUsable && st.sharpFrames > 0u)
		return true;
	reason = st.sharpReason.empty() ? "sharp_motion_off" : st.sharpReason;
	return false;
}

void SharpMotionSuspendVulkan(bool off)
{
	VulkanRuntime::SetSharpMotionMeasureSuspended(off);
}

bool CleanerUiAvailableVulkan(std::string& reason)
{
	const auto st = VulkanRuntime::GetSharpUiStatus();
	if (st.cleanerUiUsable && st.cleanerUiFrames > 0u)
		return true;
	reason = st.cleanerUiReason.empty() ? "cleaner_ui_off" : st.cleanerUiReason;
	return false;
}

void CleanerUiSuspendVulkan(bool off)
{
	VulkanRuntime::SetCleanerUiMeasureSuspended(off);
}

// The composition has to be one that has a pipeline in waves of 32, whether or not M1 is holding it back at the moment
bool ComposeWave32Available(std::string& reason)
{
	const auto st = xefg_optical_d3d12::GetStatus();
	if (st.composeWave32Usable)
		return true;
	reason = st.composeWave32Reason.empty() ? "unavailable" : st.composeWave32Reason;
	return false;
}

void ComposeWave32Suspend(bool off)
{
	xefg_optical_d3d12::SetComposeWave32MeasureSuspended(off);
}

bool FastNetworksD3d12Available(std::string& reason)
{
	const auto st = xefg_dp4a_port::GetFastNetworksStatus();
	reason = st.reason;
	return st.usable;
}

void FastNetworksD3d12Suspend(bool off)
{
	xefg_dp4a_port::SetFastNetworksMeasureSuspended(off);
}

bool FineFlowAvailable(std::string& reason)
{
	if (!Plugin::options.fineFlow.load(std::memory_order_relaxed))
	{
		reason = "off_in_menu";
		return false;
	}
	const int32_t model = FineFlow::gModel.load(std::memory_order_relaxed);
	reason = model != 0 && model != FineFlow::kModel ? "other_model" : "not_seen";
	return model == FineFlow::kModel && FineFlow::gPairs.load(std::memory_order_relaxed) != 0u;
}

void FineFlowSuspend(bool off)
{
	FineFlow::gSuspended.store(off, std::memory_order_relaxed);
}

bool StillShadowsAvailable(std::string& reason)
{
	const bool on = StillShadows::gOn.load(std::memory_order_relaxed), sharp = Plugin::options.sharpMotion.load(std::memory_order_relaxed);
	reason = !on ? "off_in_menu" : "no_sharp_motion";
	return on && sharp;
}

void StillShadowsSuspend(bool off)
{
	StillShadows::gSuspended.store(off, std::memory_order_relaxed);
}

bool CurvedFramesAvailable(std::string& reason)
{
	const auto camera = CurvedFrames::gCamera.load(std::memory_order_relaxed);
	reason = !CurvedFrames::gOn.load(std::memory_order_relaxed) ? "off_in_menu" : camera == CurvedFrames::Camera::None ? "no_camera" : "not_seen";
	return CurvedFrames::gOn.load(std::memory_order_relaxed) && camera == CurvedFrames::Camera::Known && CurvedFrames::gFrames.load(std::memory_order_relaxed) != 0u;
}

void CurvedFramesSuspend(bool off)
{
	CurvedFrames::gSuspended.store(off, std::memory_order_relaxed);
}

bool CudaChainAvailable(std::string& reason)
{
	const std::string st = xefg_cuda::ChainStatus();
	if (st.starts_with("on"))
		return true;
	reason = st;
	return false;
}

void CudaChainSuspend(bool off)
{
	xefg_cuda::SetChainMeasureSuspended(off);
}

bool AcoUNetAvailable(std::string& reason)
{
	const std::string st = xefg_wmma::AcoUNetStatus();
	if (st.starts_with("on"))
		return true;
	reason = st;
	return false;
}

void AcoUNetSuspend(bool off)
{
	xefg_wmma::SetAcoUNetMeasureSuspended(off);
}

bool AcoComposeAvailable(std::string& reason)
{
	const std::string st = xefg_wmma::AcoComposeStatus();
	if (st.starts_with("on"))
		return true;
	reason = st;
	return false;
}

void AcoComposeSuspend(bool off)
{
	xefg_wmma::SetAcoComposeMeasureSuspended(off);
}

bool Model16UNetAvailable(std::string& reason)
{
	const bool on = Plugin::options.model16UNet.load(std::memory_order_relaxed);
	reason = on ? "not_run" : "off_in_menu";
	return on && xefg_dp4a_port::GetUNetModel() == xefg_network_port::kPortedXmxModel;
}

void Model16UNetSuspend(bool off)
{
	xefg_dp4a_port::SetModel16MeasureSuspended(off);
}

bool UNetScaleAvailable(std::string& reason)
{
	const bool on = Plugin::options.unetScale.load(std::memory_order_relaxed) != 0;
	reason = on ? "not_run" : "off_in_menu";
	return on && (xefg_dp4a_port::GetUNetModel() != 0 || xefg_dp4a_port::GetUNetSizes().width != 0u); // the port's, or AMD's chain
}

void UNetScaleSuspend(bool off)
{
	xefg_dp4a_port::SetUNetScaleMeasureSuspended(off);
}

bool ComposeIntoOutputAvailable(std::string& reason)
{
	const char* const now = xefg_mfg_outputs::gReason.load(std::memory_order_relaxed);
	const bool ran = xefg_optical_d3d12::GetStatus().composedIntoOutput != 0u;
	reason = std::string_view(now) != "ok" ? now : "not_run"; // the composition isn't the mod's
	return ran && std::string_view(now) == "ok";
}

void ComposeIntoOutputSuspend(bool off)
{
	xefg_optical_d3d12::SetIntoOutputMeasureSuspended(off);
}

const FeatureToggle* FindToggle(Route route, std::string_view name) noexcept
{
	static const FeatureToggle kOverlapDlssg{ "overlap", &OverlapAvailableDlssg, &OverlapSuspend };
	static const FeatureToggle kOverlapHost{ "overlap", &OverlapAvailableHost, &OverlapSuspend };
	static const FeatureToggle kOverlapVulkan{ "overlap", &OverlapAvailableVulkan, &OverlapSuspend };
	static const FeatureToggle kPacingDlssg{ "overlap_pacing", &OverlapPacingAvailableDlssg, &OverlapPacingSuspend };
	static const FeatureToggle kPacingHost{ "overlap_pacing", &OverlapPacingAvailableHost, &OverlapPacingSuspend };
	static const FeatureToggle kPacingVulkan{ "overlap_pacing", &OverlapAvailableVulkan, &OverlapPacingSuspend };
	static const FeatureToggle kOptical{ "optical_compose", &OpticalComposeAvailable, &OpticalComposeSuspend };
	static const FeatureToggle kOpticalD3d12{ "optical_compose", &OpticalComposeD3d12Available, &OpticalComposeD3d12Suspend };
	static const FeatureToggle kWarp{ "rewritten_warp", &RewrittenWarpAvailable, &RewrittenWarpSuspend };
	static const FeatureToggle kSkipWaits{ "skip_waits", &SkipWaitsAvailable, &SkipWaitsSuspend };
	static const FeatureToggle kFastNetworks{ "fast_networks", &FastNetworksAvailable, &FastNetworksSuspend };
	static const FeatureToggle kColumnSplat{ "column_splat", &ColumnSplatAvailable, &ColumnSplatSuspend };
	static const FeatureToggle kColumnSplatD3d12{ "column_splat_d3d12", &ColumnSplatD3d12Available, &ColumnSplatD3d12Suspend };
	static const FeatureToggle kSharpMotion{ "sharp_motion", &SharpMotionAvailable, &SharpMotionSuspend };
	static const FeatureToggle kSharpMotionVulkan{ "sharp_motion", &SharpMotionAvailableVulkan, &SharpMotionSuspendVulkan };
	static const FeatureToggle kCleanerUi{ "cleaner_ui", &CleanerUiAvailable, &CleanerUiSuspend };
	static const FeatureToggle kCleanerUiVulkan{ "cleaner_ui", &CleanerUiAvailableVulkan, &CleanerUiSuspendVulkan };
	static const FeatureToggle kComposeWave32{ "compose_wave32", &ComposeWave32Available, &ComposeWave32Suspend };
	static const FeatureToggle kFastNetworksD3d12{ "fast_networks_d3d12", &FastNetworksD3d12Available, &FastNetworksD3d12Suspend };
	static const FeatureToggle kFineFlow{ "fine_flow", &FineFlowAvailable, &FineFlowSuspend };
	static const FeatureToggle kStillShadows{ "still_shadows", &StillShadowsAvailable, &StillShadowsSuspend };
	static const FeatureToggle kCurvedFrames{ "curved_frames", &CurvedFramesAvailable, &CurvedFramesSuspend };
	static const FeatureToggle kCudaChain{ "cuda_chain", &CudaChainAvailable, &CudaChainSuspend };
	static const FeatureToggle kAcoUNet{ "aco_unet", &AcoUNetAvailable, &AcoUNetSuspend };
	static const FeatureToggle kAcoCompose{ "aco_compose", &AcoComposeAvailable, &AcoComposeSuspend };
	static const FeatureToggle kModel16UNet{ "model16_unet", &Model16UNetAvailable, &Model16UNetSuspend };
	static const FeatureToggle kUNetScale{ "unet_scale", &UNetScaleAvailable, &UNetScaleSuspend };
	static const FeatureToggle kComposeIntoOutput{ "compose_into_output", &ComposeIntoOutputAvailable, &ComposeIntoOutputSuspend };

	if (name == "overlap")
	{
		if (route == Route::Host) return &kOverlapHost;
		if (route == Route::DlssgD3D12) return &kOverlapDlssg;
		return &kOverlapVulkan;
	}
	if (name == "overlap_pacing")
	{
		if (route == Route::Host) return &kPacingHost;
		if (route == Route::DlssgD3D12) return &kPacingDlssg;
		return &kPacingVulkan;
	}
	if (name == "optical_compose") return (route == Route::DlssgD3D12 || route == Route::Host) ? &kOpticalD3d12 : &kOptical;
	if (name == "rewritten_warp") return &kWarp;
	if (name == "skip_waits") return &kSkipWaits;
	if (name == "fast_networks") return &kFastNetworks;
	if (name == "column_splat") return &kColumnSplat;
	if (name == "column_splat_d3d12") return &kColumnSplatD3d12;
	if (name == "sharp_motion") return route == Route::Vulkan ? &kSharpMotionVulkan : &kSharpMotion;
	if (name == "cleaner_ui") return route == Route::Vulkan ? &kCleanerUiVulkan : &kCleanerUi;
	if (name == "compose_wave32") return &kComposeWave32;
	if (name == "fast_networks_d3d12") return &kFastNetworksD3d12;
	if (name == "fine_flow") return &kFineFlow;
	if (name == "curved_frames") return &kCurvedFrames;
	if (name == "still_shadows") return &kStillShadows;
	if (name == "cuda_chain") return &kCudaChain;
	if (name == "aco_unet") return &kAcoUNet;
	if (name == "aco_compose") return &kAcoCompose;
	if (name == "model16_unet") return &kModel16UNet;
	if (name == "unet_scale") return &kUNetScale;
	if (name == "compose_into_output") return &kComposeIntoOutput;
	return nullptr;
}

struct CoordinatorState
{
	std::mutex mutex;
	bool configLoaded{ false };
	bool configArmed{ false };
	xefg_ab::FeatureMeasureConfig fileCfg{};

	// Waiting to start: which features are available is only asked after the delay (the overlap arms a while into the game)
	bool pendingStart{ false };
	bool pendingFromMenu{ false };
	uint64_t pendingSinceNs{ 0u };
	double pendingRemainingSec{ 0.0 };
	Route activeRoute{ Route::None };
	SessionMeta headerMeta{};
	const char* measuredRoute{ "" }; // activeRoute is None again once it's over
	std::string headerLine;
	size_t loggedResultCount{ 0u };
	std::string suspendedFeature;
	const FeatureToggle* suspendedToggle{ nullptr };
	xefg_card::Sensors card; // asked for as long as something is measured
	uint64_t cardAnswers{ 0u };

	xefg_ab::FeatureMeasure engine;
	xefg_ab::FeatureMeasureStep lastStep{};
};

CoordinatorState& State()
{
	static CoordinatorState s;
	return s;
}

constexpr double kMenuDelaySec = 5.0;

// Single place in the entire codebase that calls toggle->suspend(true).
void ApplyToggleSuspendLocked(CoordinatorState& st, const FeatureToggle* toggle, bool off) noexcept
{
	try
	{
		if (st.suspendedToggle && st.suspendedToggle != toggle)
		{
			st.suspendedToggle->suspend(false);
			st.suspendedToggle = nullptr;
			st.suspendedFeature.clear();
		}
		if (!toggle)
			return;
		if (off)
		{
			toggle->suspend(true);
			st.suspendedToggle = toggle;
			st.suspendedFeature = toggle->name;
		}
		else
		{
			toggle->suspend(false);
			if (st.suspendedToggle == toggle)
			{
				st.suspendedToggle = nullptr;
				st.suspendedFeature.clear();
			}
		}
	}
	catch (...)
	{
		gOverlapSuspended.store(false, std::memory_order_release);
		gOverlapPacingSuspended.store(false, std::memory_order_release);
		VulkanRuntime::SetOpticalComposeMeasureSuspended(false);
		xefg_optical_d3d12::SetMeasureSuspended(false);
		xefg_optical_d3d12::SetColumnSplatMeasureSuspended(false);
		xefg_optical_d3d12::SetSharpMotionMeasureSuspended(false);
		xefg_optical_d3d12::SetForceDisableSharpForMeasure(false);
		xefg_optical_d3d12::SetCleanerUiMeasureSuspended(false);
		xefg_optical_d3d12::SetForceDisableCleanerUiForMeasure(false);
		xefg_optical_d3d12::SetComposeWave32MeasureSuspended(false);
		xefg_optical_d3d12::SetIntoOutputMeasureSuspended(false);
		xefg_dp4a_port::SetFastNetworksMeasureSuspended(false);
		xefg_cuda::SetChainMeasureSuspended(false);
		xefg_wmma::SetAcoUNetMeasureSuspended(false);
		xefg_wmma::SetAcoComposeMeasureSuspended(false);
		xefg_dp4a_port::SetModel16MeasureSuspended(false);
		xefg_dp4a_port::SetUNetScaleMeasureSuspended(false);
		VulkanRuntime::SetDeltaWarpMeasureSuspended(false);
		VulkanRuntime::SetSkipWaitsMeasureSuspended(false);
		xefg_barriers::gSuspended.store(false, std::memory_order_relaxed);
		VulkanRuntime::SetFastNetworksMeasureSuspended(false);
		VulkanRuntime::SetSharpMotionMeasureSuspended(false);
		VulkanRuntime::SetCleanerUiMeasureSuspended(false);
		VulkanRuntime::SetSharpUiForcedOffForMeasure(false);
		st.suspendedToggle = nullptr;
		st.suspendedFeature.clear();
	}
}

void RestoreAllTogglesLocked(CoordinatorState& st) noexcept
{
	ApplyToggleSuspendLocked(st, st.suspendedToggle, false);
	OverlapSuspend(false);
	OverlapPacingSuspend(false);
	OpticalComposeSuspend(false);
	OpticalComposeD3d12Suspend(false);
	ColumnSplatD3d12Suspend(false);
	SharpMotionSuspend(false);
	xefg_optical_d3d12::SetForceDisableSharpForMeasure(false);
	CleanerUiSuspend(false);
	xefg_optical_d3d12::SetForceDisableCleanerUiForMeasure(false);
	ComposeWave32Suspend(false);
	ComposeIntoOutputSuspend(false);
	FastNetworksD3d12Suspend(false);
	FineFlowSuspend(false);
	CurvedFramesSuspend(false);
	StillShadowsSuspend(false);
	CudaChainSuspend(false);
	AcoUNetSuspend(false);
	AcoComposeSuspend(false);
	Model16UNetSuspend(false);
	UNetScaleSuspend(false);
	RewrittenWarpSuspend(false);
	SharpMotionSuspendVulkan(false);
	CleanerUiSuspendVulkan(false);
	VulkanRuntime::SetSharpUiForcedOffForMeasure(false);
	st.suspendedToggle = nullptr;
	st.suspendedFeature.clear();
}

void EnsureConfigLoadedLocked(CoordinatorState& st) noexcept
{
	if (st.configLoaded)
		return;
	st.configLoaded = true;
	try
	{
		const auto cfgPath = ThisModulePath().parent_path() / L"dlssg_to_xefg_measure.txt";
		std::error_code ec;
		if (!std::filesystem::exists(cfgPath, ec))
			return;
		std::ifstream f(cfgPath, std::ios::binary);
		if (!f.is_open())
			return;
		std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
		st.fileCfg = xefg_ab::ParseFeatureMeasureConfig(txt);
		if (st.fileCfg.valid)
		{
			st.configArmed = true;
			Log::Info("M1 feature measure armed from dlssg_to_xefg_measure.txt: {} feature(s), delay={}s",
				st.fileCfg.features.size(), st.fileCfg.delaySec);
		}
		else
		{
			Log::Warn("M1 feature measure ignored dlssg_to_xefg_measure.txt: no valid features");
		}
	}
	catch (...)
	{
	}
}

void FlushResultsLocked(CoordinatorState& st) noexcept
{
	try
	{
		const auto& results = st.engine.Results();
		if (st.headerLine.empty())
		{
			st.measuredRoute = RouteToken(st.activeRoute);
			st.headerLine = xefg_ab::FormatFeatureMeasureHeader(
				__DATE__ "_" __TIME__,
				st.headerMeta.gpu.empty() ? "unknown" : st.headerMeta.gpu,
				st.headerMeta.driver.empty() ? "unknown" : st.headerMeta.driver,
				RouteToken(st.activeRoute),
				st.headerMeta.mult,
				st.headerMeta.width,
				st.headerMeta.height);
			Log::Info("M1 measure: {}", xefg_ab::TrimAscii(st.headerLine));
		}

		std::string content = st.headerLine;
		for (size_t i = 0; i < results.size(); ++i)
		{
			for (const std::string& line : { xefg_ab::FormatFeatureResultLine(results[i]), xefg_ab::FormatFeatureCardLine(results[i]) })
			{
				content += line;
				if (i >= st.loggedResultCount && !line.empty())
					Log::Info("M1 measure: {}", xefg_ab::TrimAscii(line));
			}
		}
		st.loggedResultCount = results.size();

		const auto dst = ThisModulePath().parent_path() / L"dlssg_to_xefg_measure_result.txt";
		auto tmp = dst;
		tmp += L".tmp";
		std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
		if (out.is_open())
		{
			out.write(content.data(), static_cast<std::streamsize>(content.size()));
			out.flush();
			out.close();
			MoveFileExW(tmp.wstring().c_str(), dst.wstring().c_str(), MOVEFILE_REPLACE_EXISTING);
		}
	}
	catch (...)
	{
	}
}

void StartSessionLocked(CoordinatorState& st, Route route, const std::vector<std::string>& features,
	const SessionMeta& meta)
{
	RestoreAllTogglesLocked(st);
	st.activeRoute = route;
	st.headerMeta = meta;
	st.headerLine.clear();
	st.loggedResultCount = 0u;

	std::vector<xefg_ab::FeatureMeasure::FeatureQueueItem> queue;
	queue.reserve(features.size());
	for (const auto& name : features)
	{
		xefg_ab::FeatureMeasure::FeatureQueueItem item{};
		item.name = name;
		const FeatureToggle* toggle = FindToggle(route, name);
		if (!toggle)
		{
			item.skipped = true;
			item.skipReason = "unknown_feature";
		}
		else
		{
			std::string reason;
			if (!toggle->available(reason))
			{
				item.skipped = true;
				item.skipReason = reason.empty() ? "unavailable" : reason;
			}
			else if (name == "rewritten_warp")
			{
				const auto optSt = VulkanRuntime::GetOpticalComposeStatus();
				if (optSt.active)
					item.note = "also_disables_optical_compose";
			}
		}
		queue.push_back(std::move(item));
	}

	const bool expectGpuDrain = (route != Route::Host);
	st.engine.Start(std::move(queue), 0u, expectGpuDrain);
	const bool running = st.engine.IsRunning();
	if (running && meta.card != 0u)
	{
		LUID luid{};
		std::memcpy(&luid, &meta.card, sizeof(luid));
		st.cardAnswers = 0u;
		st.card.Start(luid, 0u);
	}
	gActiveRoute.store(running ? static_cast<uint8_t>(route) : 0u, std::memory_order_release);
	gSessionRunning.store(running, std::memory_order_release);
	if (!running)
	{
		// All features were skipped; write results immediately.
		FlushResultsLocked(st);
		st.activeRoute = Route::None;
	}
}

} // namespace

bool WantsRewrittenWarpDualPipeline() noexcept
{
	auto& st = State();
	std::lock_guard lock(st.mutex);
	EnsureConfigLoadedLocked(st);
	return st.fileCfg.valid && st.fileCfg.HasFeature("rewritten_warp");
}

void SetRouteAbActive(bool active) noexcept
{
	gRouteAbActive.store(active, std::memory_order_release);
}

bool IsRouteAbActive() noexcept
{
	return gRouteAbActive.load(std::memory_order_acquire);
}

void StartFromMenu() noexcept
{
	if (gRouteAbActive.load(std::memory_order_acquire))
		return;
	auto& st = State();
	std::lock_guard lock(st.mutex);
	if (st.engine.IsRunning())
		return;
	st.configArmed = false;
	st.pendingStart = st.pendingFromMenu = true;
	st.pendingSinceNs = 0u;
	st.pendingRemainingSec = kMenuDelaySec;
	gWantsRealFrames.store(true, std::memory_order_release);
}

void StopFromMenu() noexcept
{
	auto& st = State();
	std::lock_guard lock(st.mutex);
	st.pendingStart = false;
	st.configArmed = false;
	if (st.engine.IsRunning())
	{
		st.engine.Abort("user_stopped");
		RestoreAllTogglesLocked(st);
		FlushResultsLocked(st);
		st.activeRoute = Route::None;
		gActiveRoute.store(0u, std::memory_order_release);
		gSessionRunning.store(false, std::memory_order_release);
		st.card.Stop();
	}
}

UiStatus GetUiStatus()
{
	UiStatus out{};
	out.routeAbBlocking = gRouteAbActive.load(std::memory_order_acquire);
	auto& st = State();
	std::lock_guard lock(st.mutex);
	out.running = st.engine.IsRunning() || st.pendingStart;
	out.activeRoute = RouteToken(st.activeRoute);
	out.results = st.engine.Results();
	if (st.pendingStart && !st.engine.IsRunning())
	{
		out.inDelay = true;
		out.delayRemainingSec = st.pendingRemainingSec;
	}
	else if (st.engine.IsRunning())
	{
		out.inDelay = st.lastStep.inDelay;
		out.delayRemainingSec = st.lastStep.delayRemainingSec;
		out.progress01 = st.lastStep.progress01;
		out.activeFeature = st.lastStep.activeFeature;
	}
	if (!out.running)
		out.shareLine = xefg_ab::FormatFeatureShareLine(__DATE__, st.headerMeta.gpu, st.headerMeta.driver, st.measuredRoute,
			st.headerMeta.mult, st.headerMeta.width, st.headerMeta.height, out.results);
	return out;
}

bool WantsRealFrames() noexcept
{
	return gWantsRealFrames.load(std::memory_order_acquire);
}

std::string DriverVersion(ID3D12Device* device)
{
	static std::mutex sMutex;
	static std::string sVersion;
	std::lock_guard lock(sMutex);
	if (!sVersion.empty() || !device)
		return sVersion;
	sVersion = "unknown";
	const LUID luid = device->GetAdapterLuid();
	Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
	Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
	LARGE_INTEGER umd{};
	if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) && factory &&
		SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) && adapter &&
		SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd)))
		sVersion = xefg_crash_latch::FormatDriverVersion(static_cast<uint64_t>(umd.QuadPart));
	return sVersion;
}

uint64_t CardOf(ID3D12Device* device) noexcept
{
	const LUID luid = device ? device->GetAdapterLuid() : LUID{};
	uint64_t card = 0u;
	std::memcpy(&card, &luid, sizeof(card));
	return card;
}

bool IsMeasuringOnRoute(Route route) noexcept
{
	return gSessionRunning.load(std::memory_order_acquire) &&
		gActiveRoute.load(std::memory_order_acquire) == static_cast<uint8_t>(route);
}

bool IsOverlapSuspended() noexcept
{
	return gOverlapSuspended.load(std::memory_order_acquire);
}

bool IsOverlapPacingSuspended() noexcept
{
	return gOverlapPacingSuspended.load(std::memory_order_acquire);
}

bool WantsPresents(Route route) noexcept
{
	return IsMeasuringOnRoute(route);
}

void OnPresent(Route route, const xefg_cadence::Present& present) noexcept
{
	if (!IsMeasuringOnRoute(route))
		return;
	auto& st = State();
	std::lock_guard lock(st.mutex);
	try
	{
		if (st.activeRoute == route)
			st.engine.OnPresent(present);
	}
	catch (...)
	{
	}
}

void OnRealFrame(Route route, const xefg_ab::FeatureFrameInfo& info, const SessionMeta& meta) noexcept
{
	if (route == Route::None)
		return;

	auto& st = State();
	std::lock_guard lock(st.mutex);
	try
	{
		EnsureConfigLoadedLocked(st);

		if (gRouteAbActive.load(std::memory_order_acquire))
		{
			if (st.engine.IsRunning())
			{
				st.engine.Abort("route_ab_active");
				RestoreAllTogglesLocked(st);
				FlushResultsLocked(st);
				st.activeRoute = Route::None;
				gActiveRoute.store(0u, std::memory_order_release);
				gSessionRunning.store(false, std::memory_order_release);
				st.card.Stop();
			}
			return;
		}

		if (!st.engine.IsRunning())
		{
			if (st.configArmed)
			{
				st.configArmed = false;
				st.pendingStart = true;
				st.pendingFromMenu = false;
				st.pendingSinceNs = 0u;
			}
			if (!st.pendingStart)
			{
				gWantsRealFrames.store(false, std::memory_order_release);
				return;
			}
			const uint64_t nowNs = QueryQpcNs();
			if (st.pendingSinceNs == 0u)
				st.pendingSinceNs = nowNs;
			const double delaySec = st.pendingFromMenu ? kMenuDelaySec : static_cast<double>(st.fileCfg.delaySec);
			st.pendingRemainingSec = delaySec - static_cast<double>(nowNs - st.pendingSinceNs) / 1e9;
			if (st.pendingRemainingSec > 0.0)
				return;
			st.pendingStart = false;
			// The menu's button measures every feature that runs. The others are listed with the reason
			const auto& known = xefg_ab::kKnownMeasureFeatures;
			StartSessionLocked(st, route, st.pendingFromMenu ? std::vector<std::string>(known.begin(), known.end()) : st.fileCfg.features, meta);
			if (!st.engine.IsRunning())
				return;
		}

		// Only one route measures at a time.
		if (st.activeRoute != route)
			return;

		// Keep metadata updated with latest valid resolution/multiplier.
		if (meta.mult > 0u) st.headerMeta.mult = meta.mult;
		if (meta.width > 0u) st.headerMeta.width = meta.width;
		if (meta.height > 0u) st.headerMeta.height = meta.height;
		if (!meta.gpu.empty()) st.headerMeta.gpu = meta.gpu;
		if (!meta.driver.empty()) st.headerMeta.driver = meta.driver;

		if (xefg_card::Reading now; const uint64_t answers = st.card.Latest(now))
			if (answers != st.cardAnswers)
			{
				st.cardAnswers = answers;
				st.engine.OnCard(now);
			}

		// Verify active feature is still genuinely running before stepping.
		xefg_ab::FeatureFrameInfo checked = info;
		const uint64_t qpcNs = QueryQpcNs();
		// Check availability of currently tracked feature if any.
		if (st.suspendedToggle)
		{
			std::string unavailReason;
			if (!st.suspendedToggle->available(unavailReason))
			{
				checked.featureStillAvailable = false;
				checked.unavailableReason = unavailReason;
			}
		}

		const auto step = st.engine.OnRealFrame(qpcNs, checked);
		st.lastStep = step;

		if (step.featureCompleted || step.allCompleted || !step.running)
		{
			RestoreAllTogglesLocked(st);
			FlushResultsLocked(st);
		}

		if (!step.running)
		{
			st.activeRoute = Route::None;
			gActiveRoute.store(0u, std::memory_order_release);
			gSessionRunning.store(false, std::memory_order_release);
			st.card.Stop();
			return;
		}

		if (step.inDelay || step.activeFeature.empty())
		{
			RestoreAllTogglesLocked(st);
			return;
		}

		// Spec §7.1: when measuring optical_compose or rewritten_warp, force-disable SharpMotion on both blocks.
		const bool forceDisableSharp = (step.activeFeature == "optical_compose" || step.activeFeature == "rewritten_warp");
		xefg_optical_d3d12::SetForceDisableSharpForMeasure(forceDisableSharp);
		xefg_optical_d3d12::SetForceDisableCleanerUiForMeasure(forceDisableSharp);
		VulkanRuntime::SetSharpUiForcedOffForMeasure(forceDisableSharp);
		const FeatureToggle* activeToggle = FindToggle(route, step.activeFeature);
		if (activeToggle)
		{
			// If not yet checked (e.g. during ON block), verify it didn't disable mid-run.
			if (activeToggle != st.suspendedToggle)
			{
				std::string unavailReason;
				if (!activeToggle->available(unavailReason))
				{
					xefg_ab::FeatureFrameInfo unavailInfo = info;
					unavailInfo.featureStillAvailable = false;
					unavailInfo.unavailableReason = unavailReason;
					(void)st.engine.OnRealFrame(qpcNs, unavailInfo);
					RestoreAllTogglesLocked(st);
					FlushResultsLocked(st);
					if (!st.engine.IsRunning())
					{
						st.activeRoute = Route::None;
						gActiveRoute.store(0u, std::memory_order_release);
						gSessionRunning.store(false, std::memory_order_release);
						st.card.Stop();
					}
					return;
				}
			}
			ApplyToggleSuspendLocked(st, activeToggle, step.suspendActiveFeature);
		}
		else
		{
			RestoreAllTogglesLocked(st);
		}
	}
	catch (...)
	{
		RestoreAllTogglesLocked(st);
		st.engine.Abort("exception");
		FlushResultsLocked(st);
		st.activeRoute = Route::None;
		gActiveRoute.store(0u, std::memory_order_release);
		gSessionRunning.store(false, std::memory_order_release);
		st.card.Stop();
	}
}

void OnGpuSample(Route route, uint64_t realFrameId, double ms) noexcept
{
	if (!IsMeasuringOnRoute(route))
		return;
	auto& st = State();
	std::lock_guard lock(st.mutex);
	if (st.activeRoute == route && st.engine.IsRunning())
		st.engine.OnGpuSample(realFrameId, ms);
}

void OnContextRecreated(Route route) noexcept
{
	auto& st = State();
	std::lock_guard lock(st.mutex);
	if (st.activeRoute == route && st.engine.IsRunning())
	{
		st.engine.Abort("context_recreated");
		RestoreAllTogglesLocked(st);
		FlushResultsLocked(st);
		st.activeRoute = Route::None;
		gActiveRoute.store(0u, std::memory_order_release);
		gSessionRunning.store(false, std::memory_order_release);
		st.card.Stop();
	}
}

void OnShutdown() noexcept
{
	auto& st = State();
	std::lock_guard lock(st.mutex);
	if (st.engine.IsRunning())
	{
		st.engine.Abort("shutdown");
		FlushResultsLocked(st);
	}
	RestoreAllTogglesLocked(st);
	st.activeRoute = Route::None;
	gActiveRoute.store(0u, std::memory_order_release);
	gSessionRunning.store(false, std::memory_order_release);
	st.card.Stop();
}

} // namespace xefg_measure
