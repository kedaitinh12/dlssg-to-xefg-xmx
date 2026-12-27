#pragma once
// SPDX-License-Identifier: GPL-3.0-or-later
//
// M1: Per-feature in-game A/B measurement coordinator across DLSS-G D3D12, Vulkan native, and Host routes.
// Applies FeatureToggle::suspend strictly on real-frame boundaries before command recording.

#include "AbPolicy.h"

#include <cstdint>
#include <string>
#include <vector>

struct ID3D12Device;

namespace xefg_measure
{

enum class Route : uint8_t
{
	None = 0,
	DlssgD3D12 = 1,
	Vulkan = 2,
	Host = 3,
};

struct FeatureToggle
{
	const char* name;
	bool (*available)(std::string& reason);
	void (*suspend)(bool off);
};

struct SessionMeta
{
	std::string gpu;
	std::string driver;
	uint32_t mult{ 0u };
	uint32_t width{ 0u };
	uint32_t height{ 0u };
	uint64_t card{ 0u }; // the graphics card's LUID, 0: not known
};

struct UiStatus
{
	bool running{ false };
	bool inDelay{ false };
	bool routeAbBlocking{ false };
	double delayRemainingSec{ 0.0 };
	double progress01{ 0.0 };
	std::string activeFeature;
	std::string activeRoute;
	std::vector<xefg_ab::FeatureResult> results;
	std::string shareLine; // the results in one line to paste, once it's over
};

// Reads dlssg_to_xefg_measure.txt once per session (if present next to the DLL).
// Returns true iff the config file requested measuring "rewritten_warp" so xvk creates the dual 7423 pipeline.
bool WantsRewrittenWarpDualPipeline() noexcept;

// Called by FrameGenerator when route A/B (dlssg_to_xefg_ab.txt) is active; blocks M1 while true.
void SetRouteAbActive(bool active) noexcept;
bool IsRouteAbActive() noexcept;

// Menu triggers (Debug tab). StartFromMenu uses a 5-second countdown so the user can close the menu.
void StartFromMenu() noexcept;
void StopFromMenu() noexcept;
UiStatus GetUiStatus();

// True when M1 is currently active on `route` (used to enable GPU timestamps with passes=false during measurement).
bool IsMeasuringOnRoute(Route route) noexcept;

// Overlap feature suspend flag read at the exact two NotifyOverlapSkipPair() sites (FrameGenerator & XeFgHost).
bool IsOverlapSuspended() noexcept;

// The O1b wait is switched off by its own measurement (QueueHooks.cpp, at each mark).
bool IsOverlapPacingSuspended() noexcept;

// M1-C: the Presents of a route that sees them, real and generated, in order (only the XeFG host route: on the DLSS-G route
// Streamline presents on its own, and hooking DXGI for it would get in the way of OptiScaler and ReShade).
bool WantsPresents(Route route) noexcept;
void OnPresent(Route route, const xefg_cadence::Present& present) noexcept;

// False once there is nothing to measure or to wait for: the routes then skip building OnRealFrame's arguments.
bool WantsRealFrames() noexcept;

// The user-mode driver version of a D3D12 device's adapter ("a.b.c.d"), looked up once. "unknown" if DXGI doesn't say.
std::string DriverVersion(ID3D12Device* device);
uint64_t CardOf(ID3D12Device* device) noexcept; // SessionMeta::card

// Real-frame boundary hook (frameIndex == 1 / first evaluate of a real frame), before recording any commands.
void OnRealFrame(Route route, const xefg_ab::FeatureFrameInfo& info, const SessionMeta& meta) noexcept;

// Optional asynchronous GPU duration sample (total XeFG GPU ms for `realFrameId`).
void OnGpuSample(Route route, uint64_t realFrameId, double ms) noexcept;

// Called when a route recreates its XeFG context: aborts active measurement on that route and restores all toggles.
void OnContextRecreated(Route route) noexcept;

// Called on shutdown: unconditionally restores suspend(false) for all toggles.
void OnShutdown() noexcept;

} // namespace xefg_measure
