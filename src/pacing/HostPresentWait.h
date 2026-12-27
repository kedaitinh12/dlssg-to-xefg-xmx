#pragma once

#include "PacingPolicy.h"

#include <Windows.h>
#include <cstdint>
#include <string>

struct ID3D12CommandQueue;

namespace Pacing::HostPresentWait
{
struct StatusSnapshot
{
	bool installed = false;
	bool active = false;
	bool poisoned = false;
	bool nvMetered = false;
	PacingMode mode = PacingMode::XefgNative;
	uint32_t fgFactor = 2u;
	uint64_t lateFrames = 0u;
	double stepShare = 1.0; // HoldBack: of the even step
	double rateMs = 0.0;
	double p50Ms = 0.0;
	double p95Ms = 0.0;
	double p99Ms = 0.0;
	std::string state = "inactive";
};

// Attaches HostPresentWait to the loaded libxess_fg.dll and records the host swapchain's command queue.
// Safe to call repeatedly when OptiScaler re-initializes; only installs the 3x16-byte thunks once.
bool Attach(
	HMODULE fgModule,
	ID3D12CommandQueue* presentQueue,
	uint32_t vendorId,
	uint32_t fgFactor,
	bool vsync) noexcept;

// The game shows a picture, on its own thread and before XeFG makes the frames that lead to it. For HoldBack: tells when the graphics card is
// through with it.
void OnGamePicture() noexcept;

// Updates active FG multiplier (numInterpolatedFrames + 1) without resetting cadence history (N2 rule).
void SetFgFactor(uint32_t fgFactor) noexcept;

// Enables or pauses pacing when XeFG is toggled on/off; resets NVIDIA SetFlipConfig to 0 when off.
void SetFgEnabled(bool enabled) noexcept;

// Re-evaluates active mode from Plugin::options / env vars (e.g. if user toggles settings).
void RefreshPolicy() noexcept;

// Detaches and restores the 3x16-byte thunks ONLY when workersStopped is true and activeCallbacks == 0.
bool Detach(bool workersStopped) noexcept;

StatusSnapshot GetStatusSnapshot() noexcept;

// Whether the frames are spaced from here
bool Paces() noexcept;
} // namespace Pacing::HostPresentWait
